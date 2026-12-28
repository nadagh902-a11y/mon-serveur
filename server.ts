import 'dotenv/config';
import express from 'express';
import path from 'node:path';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);
const IS_PROD = process.env.NODE_ENV === 'production';

const ALLOWED_MIME_TYPES = new Set(['image/jpeg', 'image/png', 'image/webp']);
const MAX_BASE64_LENGTH = 10_000_000; // ~7.5 MB binary image max
const MAX_BUILDINGS = 220;
const MAX_ROADS = 80;
const MAX_POINTS_PER_FEATURE = 64;

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
});

const ALLOWED_ORIGINS = new Set<string>([
  'https://localhost',
  'http://localhost',
  'capacitor://localhost',
  'http://localhost:3000',
  'http://127.0.0.1:3000',
]);

if (process.env.APP_URL) {
  try {
    ALLOWED_ORIGINS.add(new URL(process.env.APP_URL).origin);
  } catch {
    // ignore malformed APP_URL
  }
}

interface DetectRequestBody {
  imageBase64?: unknown;
  mimeType?: unknown;
  polygonNorm?: unknown;
  imageWidth?: unknown;
  imageHeight?: unknown;
}

interface DetectedBuildingRaw {
  points?: unknown;
  label?: unknown;
}

interface DetectedRoadRaw {
  points?: unknown;
  kind?: unknown;
  subType?: unknown;
}

interface NormalizedFeatureResponse {
  buildings: Array<{ points: Array<[number, number]>; label?: string }>;
  roads: Array<{ points: Array<[number, number]>; kind: 'road' | 'access'; subType: string }>;
}

const DETECTION_SCHEMA = {
  type: 'object',
  properties: {
    buildings: {
      type: 'array',
      description:
        'Every visible building, house, shed, or enclosed rooftop structure inside the dashed magenta polygon.',
      items: {
        type: 'object',
        properties: {
          points: {
            type: 'array',
            description:
              'Ordered polygon vertices forming the closed roof outline in normalized [y, x] coordinates from 0 to 1000 (0,0 = top-left; 1000,1000 = bottom-right). Use clean sharp corners (4 vertices for rectangles, more for L/U-shapes). Do NOT repeat the first point at the end.',
            items: {
              type: 'array',
              items: { type: 'number' },
              minItems: 2,
              maxItems: 2,
            },
          },
          label: {
            type: 'string',
            description: 'Short French building type if obvious (e.g. maison, batiment, hangar).',
          },
        },
        required: ['points'],
      },
    },
    roads: {
      type: 'array',
      description:
        'Visible streets, paved roads, dirt tracks, and access alleys inside the dashed magenta polygon.',
      items: {
        type: 'object',
        properties: {
          points: {
            type: 'array',
            description:
              'Ordered centerline points along the road/path in normalized [y, x] coordinates from 0 to 1000 (0,0 = top-left; 1000,1000 = bottom-right).',
            items: {
              type: 'array',
              items: { type: 'number' },
              minItems: 2,
              maxItems: 2,
            },
          },
          kind: {
            type: 'string',
            enum: ['road', 'access'],
            description: 'Use "road" for main/residential streets and "access" for narrow alleys, paths, or driveways.',
          },
          subType: {
            type: 'string',
            enum: ['residential', 'secondary', 'unclassified', 'service', 'track', 'path'],
          },
        },
        required: ['points', 'kind'],
      },
    },
  },
  required: ['buildings', 'roads'],
};

function sanitizeCoordPair(raw: unknown): [number, number] | null {
  if (!Array.isArray(raw) || raw.length < 2) return null;
  const y = Number(raw[0]);
  const x = Number(raw[1]);
  if (!Number.isFinite(y) || !Number.isFinite(x)) return null;
  return [
    Math.max(0, Math.min(1000, y)),
    Math.max(0, Math.min(1000, x)),
  ];
}

function sanitizeDetectionPayload(raw: unknown): NormalizedFeatureResponse {
  const obj = raw && typeof raw === 'object' ? (raw as Record<string, unknown>) : {};
  const rawBuildings = Array.isArray(obj.buildings) ? obj.buildings : [];
  const rawRoads = Array.isArray(obj.roads) ? obj.roads : [];

  const buildings: NormalizedFeatureResponse['buildings'] = [];
  for (const item of rawBuildings) {
    if (buildings.length >= MAX_BUILDINGS) break;
    if (!item || typeof item !== 'object') continue;
    const b = item as DetectedBuildingRaw;
    if (!Array.isArray(b.points)) continue;
    const pts: Array<[number, number]> = [];
    for (const p of b.points) {
      if (pts.length >= MAX_POINTS_PER_FEATURE) break;
      const pair = sanitizeCoordPair(p);
      if (pair) pts.push(pair);
    }
    if (pts.length < 3) continue;
    const label = typeof b.label === 'string' ? b.label.trim().slice(0, 40) : undefined;
    buildings.push(label ? { points: pts, label } : { points: pts });
  }

  const roads: NormalizedFeatureResponse['roads'] = [];
  const validSubTypes = new Set([
    'residential',
    'secondary',
    'unclassified',
    'service',
    'track',
    'path',
  ]);
  for (const item of rawRoads) {
    if (roads.length >= MAX_ROADS) break;
    if (!item || typeof item !== 'object') continue;
    const r = item as DetectedRoadRaw;
    if (!Array.isArray(r.points)) continue;
    const pts: Array<[number, number]> = [];
    for (const p of r.points) {
      if (pts.length >= MAX_POINTS_PER_FEATURE) break;
      const pair = sanitizeCoordPair(p);
      if (pair) pts.push(pair);
    }
    if (pts.length < 2) continue;
    const kind: 'road' | 'access' = r.kind === 'access' ? 'access' : 'road';
    const subType =
      typeof r.subType === 'string' && validSubTypes.has(r.subType)
        ? r.subType
        : kind === 'access'
        ? 'service'
        : 'residential';
    roads.push({ points: pts, kind, subType });
  }

  return { buildings, roads };
}

function getHttpStatusFromError(err: unknown): number {
  if (err && typeof err === 'object') {
    const e = err as { status?: unknown; statusCode?: unknown; message?: unknown };
    const code = Number(e.status ?? e.statusCode);
    if (Number.isInteger(code) && code >= 400 && code <= 599) return code;
    const msg = typeof e.message === 'string' ? e.message : '';
    if (/429|RESOURCE_EXHAUSTED/i.test(msg)) return 429;
    if (/403|PERMISSION_DENIED/i.test(msg)) return 403;
    if (/400|API_KEY_INVALID|INVALID_ARGUMENT/i.test(msg)) return 400;
  }
  return 502;
}

function isRetryableError(status: number): boolean {
  return status === 429 || status === 500 || status === 502 || status === 503 || status === 504;
}

async function runGeminiDetection(
  imageBase64: string,
  mimeType: string,
  polygonNorm: Array<[number, number]>,
  width: number,
  height: number
): Promise<NormalizedFeatureResponse> {
  const polySummary = polygonNorm
    .map(([y, x]) => `[${Math.round(y)},${Math.round(x)}]`)
    .join(', ');

  const systemInstruction =
    'You are an expert aerial photogrammetry and GIS vectorization assistant. ' +
    'Given a satellite image containing a dashed magenta polygon, trace ALL visible buildings/houses and ALL visible roads/streets/alleys located inside that polygon. ' +
    'Accuracy rules:\n' +
    '1. Every coordinate MUST be normalized [y, x] in the 0..1000 range where [0, 0] is top-left and [1000, 1000] is bottom-right.\n' +
    '2. Trace tightly around visible roof edges (excluding cast shadows, trees, parked vehicles, bare yards, gardens, or empty lots).\n' +
    '3. Keep each distinct house/building separate (do NOT merge whole city blocks into one polygon when individual roofs or courtyards are visible). Use clean sharp corners.\n' +
    '4. Trace the full centerline of every visible road, street, and access alley inside the polygon.\n' +
    '5. Ignore everything completely outside the dashed magenta polygon.\n' +
    '6. Return ONLY valid JSON matching the requested schema.';

  const userPrompt =
    `Satellite image size: ${width}x${height} px. ` +
    `The dashed magenta polygon vertices in normalized [y, x] (0..1000) coordinates are: ${polySummary}. ` +
    'Detect and vectorize every visible building roof/house (including small buildings, flat roofs, concrete roofs, terracotta roofs, tin roofs, and courtyard houses) and every road/street/access track inside this polygon. ' +
    'Be thorough so no house or building visible inside the magenta boundary is missed.';

  let lastErr: unknown = null;
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      const interaction = await ai.interactions.create({
        model: 'gemini-helium',
        system_instruction: systemInstruction,
        generation_config: {
          thinking_level: 'medium',
        },
        input: [
          {
            type: 'image',
            mime_type: mimeType,
            data: imageBase64,
          },
          {
            type: 'text',
            text: userPrompt,
          },
        ],
        response_format: {
          type: 'text',
          mime_type: 'application/json',
          schema: DETECTION_SCHEMA,
        },
        store: false,
      });

      const rawText = interaction.output_text?.trim();
      if (!rawText) {
        throw new Error('Réponse vide du service de détection satellite.');
      }
      const parsed = JSON.parse(rawText) as unknown;
      return sanitizeDetectionPayload(parsed);
    } catch (err) {
      lastErr = err;
      const status = getHttpStatusFromError(err);
      if (attempt === 0 && isRetryableError(status)) {
        await new Promise((r) => setTimeout(r, 900));
        continue;
      }
      throw err;
    }
  }
  throw lastErr ?? new Error('Échec de la détection satellite.');
}

async function startServer() {
  const app = express();
  app.disable('x-powered-by');

  app.use((req, res, next) => {
    const origin = req.headers.origin;
    if (origin && ALLOWED_ORIGINS.has(origin)) {
      res.setHeader('Access-Control-Allow-Origin', origin);
      res.setHeader('Vary', 'Origin');
      res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
      res.setHeader('Access-Control-Allow-Headers', 'Content-Type');
    }
    if (req.method === 'OPTIONS') {
      res.sendStatus(204);
      return;
    }
    next();
  });

  app.use(express.json({ limit: '12mb' }));

  app.get('/api/health', (_req, res) => {
    res.json({
      ok: true,
      aiConfigured: Boolean(process.env.GEMINI_API_KEY && process.env.GEMINI_API_KEY !== 'MY_GEMINI_API_KEY'),
    });
  });

  app.post('/api/detect-satellite', async (req, res) => {
    const apiKey = process.env.GEMINI_API_KEY;
    if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
      res.status(503).json({
        error:
          'Service de détection IA non configuré sur ce serveur (clé Gemini manquante). Utilisez le bouton Calquer (OSM/Overture) en attendant.',
      });
      return;
    }

    const body = (req.body ?? {}) as DetectRequestBody;
    const rawMime = typeof body.mimeType === 'string' ? body.mimeType.trim().toLowerCase() : '';
    if (!ALLOWED_MIME_TYPES.has(rawMime)) {
      res.status(400).json({ error: 'Format image invalide (JPEG, PNG ou WebP attendu).' });
      return;
    }

    const rawBase64 =
      typeof body.imageBase64 === 'string'
        ? body.imageBase64.replace(/^data:image\/[a-z+]+;base64,/i, '').trim()
        : '';
    if (!rawBase64 || rawBase64.length > MAX_BASE64_LENGTH || !/^[A-Za-z0-9+/=\s]+$/.test(rawBase64)) {
      res.status(400).json({ error: 'Image satellite absente, corrompue ou trop volumineuse.' });
      return;
    }

    if (!Array.isArray(body.polygonNorm) || body.polygonNorm.length < 3 || body.polygonNorm.length > 100) {
      res.status(400).json({ error: 'Polygone de zone invalide (3 à 100 sommets requis).' });
      return;
    }

    const polygonNorm: Array<[number, number]> = [];
    for (const pt of body.polygonNorm) {
      const pair = sanitizeCoordPair(pt);
      if (!pair) {
        res.status(400).json({ error: 'Coordonnées de zone invalides.' });
        return;
      }
      polygonNorm.push(pair);
    }

    const imageWidth = Math.max(256, Math.min(2048, Number(body.imageWidth) || 1024));
    const imageHeight = Math.max(256, Math.min(2048, Number(body.imageHeight) || 1024));

    try {
      const result = await runGeminiDetection(
        rawBase64,
        rawMime,
        polygonNorm,
        imageWidth,
        imageHeight
      );
      res.json(result);
    } catch (err) {
      const status = getHttpStatusFromError(err);
      const rawMsg = err instanceof Error ? err.message : 'Erreur inconnue';
      console.error('[detect-satellite]', status, rawMsg);

      let userMessage = 'Échec de la détection sur la photo satellite. Réessayez dans un instant.';
      if (status === 429) {
        userMessage =
          'Limite temporaire de requêtes atteinte pour la détection IA. Réessayez dans quelques instants.';
      } else if (status === 403 || status === 400) {
        userMessage =
          'Accès refusé par le service de détection satellite. Vérifiez la configuration de la clé API.';
      }
      res.status(status).json({ error: userMessage });
    }
  });

  if (!IS_PROD) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    if (fs.existsSync(distDir)) {
      app.use(express.static(distDir));
      app.get('*', (req, res) => {
        if (req.path.startsWith('/api/')) {
          res.status(404).json({ error: 'Endpoint introuvable.' });
          return;
        }
        res.sendFile(path.join(distDir, 'index.html'));
      });
    }
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`[LigneTopo] Serveur démarré sur http://localhost:${PORT} (${IS_PROD ? 'prod' : 'dev'})`);
  });
}

startServer().catch((err) => {
  console.error('[LigneTopo] Erreur fatale serveur:', err);
  process.exit(1);
});
