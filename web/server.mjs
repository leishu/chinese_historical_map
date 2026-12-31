import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const WEB_DIR = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(WEB_DIR, '..');
const OUT_DIR = path.join(ROOT_DIR, 'vectorizer', 'out');
const PUBLIC_DIR = path.join(WEB_DIR, 'public');
const VENDOR_DIR = path.join(WEB_DIR, 'vendor');

const PORT = Number(process.env.PORT || 4173);
const HOST = process.env.HOST || '127.0.0.1';

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.geojson': 'application/geo+json; charset=utf-8',
  '.svg': 'image/svg+xml; charset=utf-8',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.png': 'image/png',
  '.ico': 'image/x-icon',
};

const DATA_EXT = new Set(['.geojson', '.json', '.svg', '.jpg', '.jpeg', '.png']);

function send(res, status, body, type = 'application/json; charset=utf-8') {
  res.writeHead(status, {
    'Content-Type': type,
    'Cache-Control': 'no-cache',
  });
  res.end(body);
}

function safeJoin(base, rel) {
  const target = path.resolve(base, rel);
  if (target !== base && !target.startsWith(base + path.sep)) return null;
  return target;
}

function listMaps() {
  if (!fs.existsSync(OUT_DIR)) return [];
  const maps = [];
  for (const entry of fs.readdirSync(OUT_DIR, { withFileTypes: true })) {
    if (!entry.isDirectory()) continue;
    const metaPath = path.join(OUT_DIR, entry.name, 'meta.json');
    if (!fs.existsSync(metaPath)) continue;
    let meta;
    try {
      meta = JSON.parse(fs.readFileSync(metaPath, 'utf8'));
    } catch {
      continue;
    }
    // 只展示配准通过的图幅（与 README 一致）；配准失败/未完成的目录不暴露给前端
    if (meta.georefOk !== true) continue;
    const dir = path.join(OUT_DIR, entry.name);
    const files = fs.readdirSync(dir);
    // 需要主图地理矢量存在，否则前端会拉 404
    if (!files.includes('labels.geojson') || !files.includes('lines.geojson') || !files.includes('polygons.geojson')) continue;
    maps.push({
      slug: entry.name,
      title: meta.title || entry.name,
      pipelineVersion: meta.pipelineVersion || null,
      builtAt: meta.builtAt || null,
      sourceImage: meta.sourceImage || '',
      pixelSize: meta.pixelSize,
      georefOk: Boolean(meta.georefOk),
      georefQuality: meta.georefQuality || null,
      georefQualityLabel: meta.georefQualityLabel || null,
      profile: meta.profile || null,
      boundsWgs84: meta.boundsWgs84,
      cornersWgs84: meta.cornersWgs84,
      georef: meta.georef || {},
      counts: meta.counts || {},
      boxes: meta.boxes || [],
      files: {
        labels: files.includes('labels.geojson'),
        lines: files.includes('lines.geojson'),
        polygons: files.includes('polygons.geojson'),
        graticule: files.includes('graticule.geojson'),
        svg: files.includes('vector_pixel.svg'),
        originalPreview: files.includes('original_preview.jpg'),
        georefCheck: files.includes('georef_check.jpg'),
        vectorOnly: files.includes('vector_only.jpg'),
      },
    });
  }
  return maps.sort((a, b) => a.slug.localeCompare(b.slug));
}

function serveFile(res, filePath) {
  const ext = path.extname(filePath).toLowerCase();
  const type = MIME[ext] || 'application/octet-stream';
  try {
    const data = fs.readFileSync(filePath);
    send(res, 200, data, type);
  } catch {
    send(res, 404, JSON.stringify({ error: 'not found' }));
  }
}

const server = http.createServer((req, res) => {
  let urlPath;
  try {
    urlPath = decodeURIComponent(new URL(req.url, `http://${HOST}`).pathname);
  } catch {
    return send(res, 400, JSON.stringify({ error: 'bad url' }));
  }

  if (urlPath === '/api/maps') {
    return send(res, 200, JSON.stringify(listMaps()));
  }

  if (urlPath === '/' || urlPath === '/index.html') {
    return serveFile(res, path.join(PUBLIC_DIR, 'index.html'));
  }

  if (urlPath.startsWith('/static/')) {
    const target = safeJoin(PUBLIC_DIR, urlPath.slice('/static/'.length));
    if (!target) return send(res, 403, JSON.stringify({ error: 'forbidden' }));
    return serveFile(res, target);
  }

  if (urlPath.startsWith('/vendor/')) {
    const target = safeJoin(VENDOR_DIR, urlPath.slice('/vendor/'.length));
    if (!target) return send(res, 403, JSON.stringify({ error: 'forbidden' }));
    return serveFile(res, target);
  }

  if (urlPath.startsWith('/data/')) {
    const rest = urlPath.slice('/data/'.length);
    const parts = rest.split('/');
    if (parts.length !== 2 || !/^[a-z0-9_-]+$/i.test(parts[0]) || !/^[a-z0-9_.-]+$/i.test(parts[1])) {
      return send(res, 400, JSON.stringify({ error: 'bad data path' }));
    }
    if (!DATA_EXT.has(path.extname(parts[1]).toLowerCase())) {
      return send(res, 403, JSON.stringify({ error: 'forbidden extension' }));
    }
    const target = safeJoin(OUT_DIR, path.join(parts[0], parts[1]));
    if (!target) return send(res, 403, JSON.stringify({ error: 'forbidden' }));
    return serveFile(res, target);
  }

  return send(res, 404, JSON.stringify({ error: 'not found' }));
});

server.listen(PORT, HOST, () => {
  console.log(`中国历史地图集矢量服务已启动: http://${HOST}:${PORT}/`);
  console.log(`数据目录: ${OUT_DIR}`);
  console.log(`可用图幅: ${listMaps().map((m) => m.slug).join(', ') || '无'}`);
});
