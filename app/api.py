"""JSON API for the Next.js frontend in web/.

Run from the project root:
    app/.venv/bin/uvicorn app.api:app --port 8000
It reuses the same helpers as the Streamlit app (photo check, crop, tile geometry, demo samples,
optional checkpoint inference) and serves the real numbers from results/.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import logging

logging.getLogger("streamlit").setLevel(logging.ERROR)

from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, Response  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

from lib import data, demo, player, samples, theme  # noqa: E402

app = FastAPI(title="Early-stage DR research prototype API")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
                   allow_methods=["*"], allow_headers=["*"])
MAX_BYTES = 25 * 1024 * 1024


@app.get("/api/health")
def health():
    is_demo = not data.checkpoint_available()
    return {"ok": True, "demo": is_demo, "demoPhotos": len(demo.entries()) if is_demo else 0, "scenarios": [
        {"key": s["key"], "title": s["title"].split(": ", 1)[1]} for s in samples.SAMPLES]}


@app.get("/api/results")
def results():
    out = {"models": {}, "lesions": theme.LESION_LABELS, "gradeShort": theme.GRADE_SHORT, "gradeColors": theme.GRADE_COLORS}
    for key in ("mil", "base"):
        m = data.test_metrics(key)
        h = data.history(key)
        out["models"][key] = {
            "label": data.MODELS[key]["long"],
            "headline": data.headline(key),
            "perGrade": {g: v for g, v in m["grade"]["per_grade"].items()},
            "confusion": data.confusion(key).tolist(),
            "lesionAuc": {k: v["auc"] for k, v in m["lesion"]["per_lesion"].items()},
            "selectedEpoch": data.selected_epoch(key),
            "history": h[["epoch", "train_loss", "val_loss", "val_accuracy", "val_macro_f1", "val_qwk", "val_g1_recall", "minutes"]].to_dict("records"),
        }
    out["ddrBaseline"] = data.ddr_baseline()
    return out


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...), scenario: str = Form("B")):
    raw = await file.read()
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "File is larger than 25 MB.")
    if scenario not in {s["key"] for s in samples.SAMPLES}:
        raise HTTPException(400, "Unknown scenario.")
    try:
        return player.build(raw, scenario, False, file.filename)
    except Exception as e:  # unreadable image or model failure
        raise HTTPException(422, "%s: %s" % (type(e).__name__, e))


@app.post("/api/sample")
def sample(scenario: str = Form("B")):
    if scenario not in {s["key"] for s in samples.SAMPLES}:
        raise HTTPException(400, "Unknown scenario.")
    return player.build(player.synthetic_bytes(scenario), scenario, True)


@app.get("/api/demo-photos")
def demo_photos():
    """Known demo photos (a few per stage) for the Try it page. Empty when a real checkpoint is loaded."""
    if data.checkpoint_available():
        return []
    return [{**e, "thumb": "/api/demo-photos/%s?thumb=1" % e["file"], "url": "/api/demo-photos/%s" % e["file"]} for e in demo.listing(5)]


@app.get("/api/demo-photos/{file}")
def demo_photo(file: str, thumb: int = 0):
    p = demo.path_for(file)
    if p is None:
        raise HTTPException(404, "Unknown demo photo.")
    if thumb:
        return Response(demo.thumb_bytes(file), media_type="image/jpeg", headers={"Cache-Control": "public, max-age=3600"})
    return FileResponse(p, media_type="image/jpeg")
