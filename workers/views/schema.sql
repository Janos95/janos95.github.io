CREATE TABLE IF NOT EXISTS views (path TEXT PRIMARY KEY, count INTEGER NOT NULL);
-- starting totals carried over from GoatCounter (2026-12-08)
INSERT OR IGNORE INTO views (path, count) VALUES
  ('/blog/fractal-compression/', 486),
  ('/blog/can-frontier-ai-labs-make-money/', 47),
  ('/blog/alpha-carving-on-gpu/', 40),
  ('/blog/prospero-challenge/', 22);
