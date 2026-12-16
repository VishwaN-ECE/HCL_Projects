from __future__ import annotations
import json, os, shutil, subprocess, sys, threading, time, uuid
from pathlib import Path
from typing import Dict, Any
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from engine.colmap_locator import find_colmap

ROOT = Path(__file__).resolve().parent
# Store large videos, databases, frames and COLMAP workspaces in a stable
# Windows data directory. This also avoids problematic characters such as
# parentheses in a downloaded project folder name (e.g. "Project (3)").
if os.name == "nt":
    DATA_ROOT = Path(os.getenv("LOCALAPPDATA", str(Path.home()))) / "ReconstructAI"
else:
    DATA_ROOT = Path(os.getenv("XDG_DATA_HOME", str(Path.home() / ".local" / "share"))) / "ReconstructAI"
UPLOADS = DATA_ROOT / "uploads"
JOBS = DATA_ROOT / "jobs"
ENGINE = ROOT / "engine" / "reconstruct_colmap.py"
for p in (UPLOADS, JOBS): p.mkdir(parents=True, exist_ok=True)

COLMAP_EXE = find_colmap(ROOT) or os.getenv("COLMAP_EXE", "colmap")
GPU_INDEX = os.getenv("GPU_INDEX", "0")
MAX_UPLOAD_GB = float(os.getenv("MAX_UPLOAD_GB", "4"))
ALLOWED = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}

app = FastAPI(title="ReconstructAI", version="0.1.0", description="Video-to-3D reconstruction platform")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
LOCK = threading.Lock()
STATE: Dict[str, Dict[str, Any]] = {}

class JobRequest(BaseModel):
    mode: str = "fast"
    frame_step: int | None = None
    max_width: int | None = None
    max_features: int | None = None
    iterations: int | None = None
    dense: bool = True


def update(job_id: str, **kwargs):
    with LOCK:
        if job_id in STATE:
            STATE[job_id].update(kwargs)
            STATE[job_id]["updated_at"] = time.time()
            job_dir = JOBS / job_id
            job_dir.mkdir(parents=True, exist_ok=True)
            (job_dir / "status.json").write_text(json.dumps(STATE[job_id], indent=2), encoding="utf-8")


def _run_engine_pass(cmd, log, job_id, stage_map, preview=False):
    """Run one COLMAP pass, stream logs, and surface a preview marker if emitted."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, errors="replace", bufsize=1)
    assert proc.stdout is not None
    with log.open("a", encoding="utf-8", errors="replace") as lf:
        lf.write("\n\n===== PREVIEW PASS =====\n" if preview else "\n\n===== QUALITY PASS =====\n")
        lf.flush()
        for line in proc.stdout:
            lf.write(line); lf.flush()
            for marker, (pct, stage) in stage_map.items():
                if marker in line:
                    update(job_id, progress=pct, stage=stage, message=line.strip()[:240])
            if "PREVIEW_READY:" in line:
                update(job_id, stage="Sparse preview exported",
                       message="An early sparse 3D point-cloud preview is available; full-quality reconstruction will continue.")
    return proc.wait()


def run_reconstruction(job_id: str, video_path: Path, settings: dict):
    job_dir = JOBS / job_id
    preview_dir = job_dir / "preview_workspace"
    work_dir = job_dir / "workspace"
    log_path = job_dir / "worker.log"
    common = [sys.executable, str(ENGINE), "--video", str(video_path), "--colmap", COLMAP_EXE]
    try:
        # Pass 1: deliberately small sparse reconstruction. This is an early visual
        # preview, not a claim that a complete surface mesh is ready within 120 sec.
        preview_cmd = common + ["--workspace", str(preview_dir), "--max-width", "640",
            "--max-features", "3000", "--max-frames", "50", "--overlap", "5",
            "--iterations", "1", "--gpu-index", GPU_INDEX, "--skip-dense"]
        update(job_id, status="processing", stage="Building rapid 3D preview", progress=2,
               message="Analysing the video and building a lightweight sparse preview first.")
        preview_map = {
            "[1/7]": (5, "Analysing video and selecting preview frames"),
            "[2/7]": (10, "Extracting preview SIFT features"),
            "[3/7]": (15, "Matching preview viewpoints"),
            "[4/7]": (22, "Estimating preview camera poses and 3D points"),
        }
        with log_path.open("w", encoding="utf-8", errors="replace") as f:
            f.write("RECONSTRUCTAI TWO-PASS PROGRESSIVE PIPELINE\n")
        code = _run_engine_pass(preview_cmd, log_path, job_id, preview_map, preview=True)
        preview_file = preview_dir / "sparse_preview.ply"
        if code == 0 and preview_file.is_file() and preview_file.stat().st_size > 256:
            update(job_id, progress=27, stage="Early 3D preview ready",
                   message="Sparse point-cloud preview is available. Higher-detail reconstruction is now running.",
                   preview_file="preview_workspace/sparse_preview.ply", preview_kind="sparse_point_cloud")
        else:
            # Continue to the quality pass even if the lightweight preview could not
            # be exported; report the issue rather than silently pretending it exists.
            update(job_id, progress=25, stage="Starting quality reconstruction",
                   message="The early sparse preview was unavailable; continuing with the full reconstruction pass.")

        # Pass 2: higher-detail reconstruction. This is intentionally not constrained
        # to the preview time budget: image coverage and surface quality take priority.
        quality_cmd = common + ["--workspace", str(work_dir),
            "--max-width", str(settings["max_width"]),
            "--max-features", str(settings["max_features"]),
            "--max-frames", str(settings["max_frames"]),
            "--overlap", str(settings["overlap"]),
            "--iterations", str(settings["iterations"]), "--gpu-index", GPU_INDEX]
        if not settings["dense"]:
            quality_cmd.append("--skip-dense")
        quality_map = {
            "[1/7]": (30, "Selecting quality frames across the video"),
            "[2/7]": (40, "Extracting quality SIFT features"),
            "[3/7]": (50, "Matching overlapping views"),
            "[4/7]": (60, "Estimating camera poses and sparse geometry"),
            "[5/7]": (68, "Preparing images for dense reconstruction"),
            "[6/7]": (78, "Computing dense depth maps"),
            "[7/7]": (88, "Fusing 3D points and generating the surface mesh"),
        }
        code = _run_engine_pass(quality_cmd, log_path, job_id, quality_map, preview=False)
        if code != 0:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3500:]
            raise RuntimeError(f"Quality reconstruction engine exited with code {code}. {tail}")
        summary_path = work_dir / "reconstruction_summary.json"
        summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
        dense_dir = work_dir / "dense"
        candidates = [dense_dir / "reconstructed_mesh_poisson.ply", dense_dir / "reconstructed_mesh.ply",
                      dense_dir / "reconstructed_mesh_delaunay.ply", dense_dir / "fused.ply"]
        outputs = [str(p.relative_to(job_dir)).replace("\\", "/") for p in candidates if p.is_file()]
        if not outputs:
            sparse = work_dir / "sparse"
            outputs = [str(p.relative_to(job_dir)).replace("\\", "/") for p in sparse.rglob("points3D.ply") if p.is_file()]
        if not outputs:
            raise RuntimeError("COLMAP finished but no viewable PLY output was found.")
        quality_status = summary.get("quality_status", "not_assessed")
        quality_message = "Higher-detail reconstruction finished."
        if quality_status != "surface_mesh":
            quality_message = "Dense point cloud completed, but no surface mesh was generated. Showing the point cloud honestly."
        update(job_id, status="completed", progress=100, stage="Completed", message=quality_message,
               outputs=outputs, summary=summary, quality_status=quality_status,
               preview_file="preview_workspace/sparse_preview.ply" if preview_file.is_file() else None)
    except Exception as exc:
        update(job_id, status="failed", stage="Failed", message=str(exc)[-3500:])


@app.get("/", response_class=HTMLResponse)
def home():
    return FileResponse(ROOT / "static" / "index.html")

@app.get("/api/health")
def health():
    available = bool(shutil.which(COLMAP_EXE) or Path(COLMAP_EXE).is_file())
    return {"status": "ok" if available else "degraded", "service": "ReconstructAI",
            "colmap_available": available, "colmap_executable": COLMAP_EXE}

@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)):
    suffix = Path(file.filename or "video.mp4").suffix.lower()
    if suffix not in ALLOWED: raise HTTPException(400, f"Unsupported video extension: {suffix}")
    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS / job_id; job_dir.mkdir(parents=True, exist_ok=True)
    target = UPLOADS / f"{job_id}{suffix}"
    total = 0
    try:
        with target.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                total += len(chunk)
                if total > MAX_UPLOAD_GB * 1024**3:
                    out.close(); target.unlink(missing_ok=True)
                    raise HTTPException(413, f"Video exceeds the {MAX_UPLOAD_GB:g} GB upload limit.")
                out.write(chunk)
    finally:
        await file.close()
    STATE[job_id] = {"job_id": job_id, "filename": file.filename, "size_bytes": total, "status": "uploaded", "progress": 0, "stage": "Video uploaded", "message": "Automatic reconstruction settings will be applied.", "created_at": time.time(), "updated_at": time.time(), "outputs": []}
    return STATE[job_id]

@app.post("/api/jobs/{job_id}/start")
def start_job(job_id: str, req: JobRequest, background: BackgroundTasks):
    detected = find_colmap(ROOT)
    if not detected:
        raise HTTPException(503, "COLMAP is not installed or could not be detected. Install a Windows COLMAP build in the project tools/COLMAP folder, then restart ReconstructAI. No path entry is required.")
    global COLMAP_EXE
    COLMAP_EXE = detected
    if job_id not in STATE: raise HTTPException(404, "Unknown job")
    if STATE[job_id]["status"] not in ("uploaded", "failed"): raise HTTPException(409, "Job has already started")
    mode = req.mode.lower()
    if mode not in ("fast", "quality"): raise HTTPException(400, "mode must be fast or quality")
    # Automatic mode uses a balanced quality/speed profile. Frame selection analyses the whole clip cheaply,
    # then keeps the strongest viewpoints for SfM and dense reconstruction.
    defaults = {"fast": {"max_frames": 160, "max_width": 960, "max_features": 6000, "iterations": 2, "overlap": 8},
                "quality": {"max_frames": 220, "max_width": 1280, "max_features": 8000, "iterations": 3, "overlap": 10}}
    chosen = defaults[mode]
    for key in chosen:
        value = getattr(req, key, None)
        if value is not None: chosen[key] = value
    if chosen["max_frames"] < 20 or chosen["max_width"] < 320 or chosen["max_features"] < 500 or chosen["iterations"] < 1:
        raise HTTPException(400, "Invalid reconstruction settings")
    settings = {**chosen, "iterations": chosen["iterations"], "dense": req.dense}
    video_path = UPLOADS / f"{job_id}{Path(STATE[job_id]['filename']).suffix.lower()}"
    if not video_path.is_file(): raise HTTPException(404, "Uploaded video is missing")
    update(job_id, status="queued", mode=mode, settings=settings, message="Waiting for reconstruction worker.")
    background.add_task(run_reconstruction, job_id, video_path, settings)
    return STATE[job_id]

@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    if job_id not in STATE:
        status_file = JOBS / job_id / "status.json"
        if status_file.exists(): return json.loads(status_file.read_text())
        raise HTTPException(404, "Unknown job")
    return STATE[job_id]

@app.get("/api/jobs/{job_id}/files/{file_path:path}")
def get_job_file(job_id: str, file_path: str):
    base = (JOBS / job_id).resolve()
    target = (base / file_path).resolve()
    if base not in target.parents or not target.is_file(): raise HTTPException(404, "File not found")
    return FileResponse(target, filename=target.name)

@app.get("/api/jobs/{job_id}/log")
def get_log(job_id: str):
    p = JOBS / job_id / "worker.log"
    if not p.exists(): return {"log": "No worker log yet."}
    return {"log": p.read_text(encoding="utf-8", errors="replace")[-12000:]}
