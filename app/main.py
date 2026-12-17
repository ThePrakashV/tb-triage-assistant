import html
import io
import secrets
from functools import lru_cache
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from PIL import Image
from pydantic import BaseModel, Field

from app import config, db
from app.preprocess import load_gray

app = FastAPI(title="TB Triage Assistant v2")
MAX_BYTES = 20 * 1024 * 1024


def model_ready() -> bool:
    return config.ENSEMBLE.exists() and config.OOD_FILE.exists()


@lru_cache(maxsize=1)
def get_predictor():
    from app.inference import Predictor
    return Predictor()


def read_xray(data: bytes):
    """Quality gate: size, format, color photo, contrast."""
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File romba perusu (max 20 MB)")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception:
        raise HTTPException(400, "Idhu valid image illa")
    if min(img.size) < 256:
        raise HTTPException(400, "Image romba chinnadhu (min 256 px)")
    if img.mode in ("RGB", "RGBA", "P", "CMYK"):
        rgb = np.asarray(img.convert("RGB").resize((64, 64)), dtype="int16")
        if np.mean(rgb.max(axis=2) - rgb.min(axis=2)) > 25:
            raise HTTPException(422, "Color photo maadhiri irukku. Chest X-ray upload pannunga")
    gray = load_gray(img)
    notes = []
    if gray.std() < 20:
        notes.append("Image contrast romba kammi (poor quality)")
    return gray, notes


def analyse(upload: UploadFile, source: str) -> dict:
    gray, notes = read_xray(upload.file.read(MAX_BYTES + 1))
    if not model_ready():
        raise HTTPException(503, "Model ready illa: train -> calibrate run pannunga")
    from app.inference import NotChestXray
    try:
        out = get_predictor().predict(gray)
    except NotChestXray:
        raise HTTPException(422, "Idhu chest X-ray maadhiri theriyala (out-of-distribution)")
    if notes:
        out["reasons"] += notes
        if out["result"] == "Low TB likelihood":
            out["result"] = "Needs doctor review"

    scan_id = db.save(upload.filename or "upload", source, out)
    config.SCANS_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(config.SCANS_DIR / f"{scan_id}_orig.png"), gray)
    (config.SCANS_DIR / f"{scan_id}_heat.png").write_bytes(out.pop("heatmap_png"))
    out.update(
        id=scan_id,
        xray_url=f"/scans/{scan_id}/orig",
        heatmap_url=f"/scans/{scan_id}/heat",
        report_url=f"/report/{scan_id}",
    )
    return out


@app.get("/")
def home():
    return FileResponse(config.ROOT / "app" / "static" / "index.html")


@app.get("/api/health")
def health():
    if not model_ready():
        return {"model_ready": False}
    import json
    meta = json.loads(config.ENSEMBLE.read_text())
    return {
        "model_ready": True,
        "models": [m["backbone"] for m in meta["models"]],
        "low": meta["low"],
        "high": meta["high"],
        "val_auc_ensemble": meta["val_auc_ensemble"],
    }


@app.post("/api/analyze")
def analyze(image: UploadFile = File(...)):
    return analyse(image, "web")


@app.post("/upload")
def upload(image: UploadFile = File(...), x_api_key: Optional[str] = Header(None)):
    """ESP32 / Pi camera device. TB_API_KEY set panna header venum."""
    if config.API_KEY and not secrets.compare_digest(x_api_key or "", config.API_KEY):
        raise HTTPException(401, "Invalid API key")
    out = analyse(image, "device")
    return {"id": out["id"], "result": out["result"], "confidence": f"{out['tb_score']:.0%} TB score"}


@app.get("/api/history")
def history():
    return db.recent()


class Review(BaseModel):
    label: int = Field(..., ge=0, le=1)   # 1 = TB, 0 = Normal
    note: str = Field("", max_length=500)


@app.post("/api/scans/{scan_id}/review")
def review(scan_id: int, body: Review):
    if not db.review(scan_id, body.label, body.note):
        raise HTTPException(404, "Scan illa")
    return {"ok": True}


@app.get("/scans/{scan_id}/{kind}")
def scan_image(scan_id: int, kind: str):
    path = config.SCANS_DIR / f"{scan_id}_{kind}.png"
    if kind not in ("orig", "heat") or not path.exists():
        raise HTTPException(404)
    return FileResponse(path, media_type="image/png")


@app.get("/report/{scan_id}", response_class=HTMLResponse)
def report(scan_id: int):
    s = db.get(scan_id)
    if not s:
        raise HTTPException(404)
    e = html.escape
    models = "".join(f"<li>{e(k)}: {v:.1%}</li>" for k, v in s["per_model"].items())
    reasons = "".join(f"<li>{e(r)}</li>" for r in s["reasons"]) or "<li>None</li>"
    reviewed = (
        f"{'TB' if s['review_label'] else 'Normal'} ({e(s['review_note'] or '')})"
        if s["review_label"] is not None else "Not reviewed yet"
    )
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Scan {scan_id}</title>
<style>body{{font-family:Arial;max-width:800px;margin:auto;padding:20px}}
img{{width:48%;margin:1%}}td{{padding:4px 12px}}</style></head><body>
<h2>TB Triage Report: Scan #{scan_id}</h2>
<p><b>NOT A DIAGNOSIS.</b> AI screening output for doctor review only.</p>
<table>
<tr><td>Date (UTC)</td><td>{e(s['created'])}</td></tr>
<tr><td>File</td><td>{e(s['filename'] or '')}</td></tr>
<tr><td>Result</td><td><b>{e(s['result'])}</b></td></tr>
<tr><td>TB score</td><td>{s['tb_score']:.1%}</td></tr>
<tr><td>Uncertainty</td><td>{s['uncertainty']:.3f}</td></tr>
<tr><td>Doctor review</td><td>{reviewed}</td></tr>
</table>
<h3>Per-model scores</h3><ul>{models}</ul>
<h3>Flags</h3><ul>{reasons}</ul>
<img src="/scans/{scan_id}/orig"><img src="/scans/{scan_id}/heat">
<p><small>Heatmap = model attention, not lesion boundary.</small></p>
<button onclick="print()">Print / Save PDF</button></body></html>"""