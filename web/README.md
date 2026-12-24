# Web frontend (Next.js)

Landing page, Try it, Dataset atlas and For researchers. Next.js 14 App Router, TypeScript, framer-motion, plain CSS.

Run (two terminals, from the project root):

    app/.venv/bin/uvicorn app.api:app --port 8000     # API: results, photo check, analysis
    cd web && npm run dev                              # site on http://localhost:3000

`/api/*` is proxied to port 8000 (`next.config.mjs`; override with `API_URL`). The Dataset page is static and does not need the API.

## Demo preview (team walkthroughs only)

Real training is separate and no checkpoint is wired in yet, so with no `runs/tiled_mil/best.pth` the API runs in demo mode.
Photos in `demo_photos/` (40 MMRDR test photos, 8 per stage, with `manifest.json`; gitignored) return a scripted result:

- The API recognises a photo by the SHA-256 of its bytes (renaming does not matter), falling back to a filename starting `stage<digit>_`.
  Anything else keeps the generic "Sample output" behaviour.
- The photo check, border crop and 16-tile geometry are real. The grade probabilities (peaked on the known stage), lesion probabilities
  (high for the manifest labels) and tile attention are scripted, deterministic per photo, in `app/lib/demo.py`.
- The tile steps ("Cut into tiles", "Look at each tile") are stretched with a "Looking at tile k of 16" counter and progress bar so a run
  takes about 30 s from Run to result (28 to 32 s). `DEMO_DELAY_SECONDS=<n>` sets the tile-step budget in seconds
  (default random 23 to 26.8, `0` disables the delay). Set it before starting uvicorn.
- Every demo result carries the badge "Demo preview, scripted result" on the image, in the step player and on the result card.
  It is not a model prediction and must not be presented as one.
- Try it has a collapsible "Demo photos" strip (5 thumbnails per stage, served by `/api/demo-photos`) that loads a photo as if uploaded.
  The placeholder-score dropdown lives under "Advanced" and is ignored for demo photos.
- When a real checkpoint exists, demo handling is off and the model runs instead.
