// Post view counter for janosmeny.com (replaces GoatCounter's public counter).
//   POST /hit?path=/blog/<post>/  -> counts one view, returns {"count": n}
//   GET  /count?path=/blog/<post>/ -> returns {"count": n} without counting
// Counts live in D1 (binding DB): table views(path TEXT PRIMARY KEY, count INTEGER NOT NULL).
const ORIGINS = new Set(['https://janosmeny.com', 'https://www.janosmeny.com', 'https://janos95.github.io']);
const PATH_RE = /^\/blog\/[a-z0-9-]{1,80}\/$/;

function normalize(p) {
  if (!p) return null;
  p = p.replace(/index\.html$/, '');
  if (!p.endsWith('/')) p += '/';
  return PATH_RE.test(p) ? p : null;
}

export default {
  async fetch(req, env) {
    const url = new URL(req.url), origin = req.headers.get('Origin') || '';
    const cors = {
      'Access-Control-Allow-Origin': ORIGINS.has(origin) ? origin : 'https://janosmeny.com',
      'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
      'Vary': 'Origin',
    };
    if (req.method === 'OPTIONS') return new Response(null, { status: 204, headers: cors });
    const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { ...cors, 'Content-Type': 'application/json', 'Cache-Control': 'no-store' } });
    const path = normalize(url.searchParams.get('path'));
    if (!path) return json({ error: 'bad path' }, 400);
    if (url.pathname === '/hit' && req.method === 'POST') {
      if (!ORIGINS.has(origin)) return json({ error: 'origin' }, 403);
      const row = await env.DB.prepare('INSERT INTO views (path, count) VALUES (?, 1) ON CONFLICT(path) DO UPDATE SET count = count + 1 RETURNING count').bind(path).first();
      return json({ count: row.count });
    }
    if (url.pathname === '/count' && req.method === 'GET') {
      const row = await env.DB.prepare('SELECT count FROM views WHERE path = ?').bind(path).first();
      return json({ count: row ? row.count : 0 });
    }
    return json({ error: 'not found' }, 404);
  },
};
