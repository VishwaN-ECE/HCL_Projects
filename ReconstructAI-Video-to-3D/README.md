# ReconstructAI — Video-to-3D platform

A single-folder web application that wraps the existing COLMAP/SIFT reconstruction pipeline with a browser upload interface, job status API and in-browser PLY viewer.

## What this prototype does

- Accepts MP4, MOV, MKV, AVI, WEBM and M4V uploads.
- Applies an automatic quality-aware fast profile; no technical configuration questions are shown.
- Runs the existing COLMAP pipeline as a background task.
- Reports stage progress to the browser.
- Serves generated PLY point-cloud/mesh files and loads them in a Three.js viewer.
- Keeps all source code, static frontend assets, uploads and job workspaces under this project directory.

## Important reconstruction limitations

This is a working platform scaffold around the existing COLMAP engine, not a guarantee of faithful object-only reconstruction for arbitrary videos. COLMAP reconstructs the visible scene; it does not automatically segment the target object from its background. For reliable object reproduction, capture the object with a full orbit, stable lighting, sharp frames, sufficient overlap and visible surface texture. Smooth, reflective, transparent or textureless surfaces may remain incomplete. Monocular scale is arbitrary unless calibrated.

The automatic profile is a balanced quality/speed preset, not a fixed-time guarantee. The status percentage marks pipeline-stage milestones; for example, the 74% milestone means dense PatchMatch has started, not that 74% of the total compute time has elapsed. Dense reconstruction time depends on video duration, selected-frame count, resolution, GPU, scene complexity and COLMAP performance. The engine exports a sparse preview after SfM and publishes it while dense reconstruction continues. This is a preview, not the final object surface.

## Windows setup

1. Install Python 3.10+ and a Windows COLMAP build. A CUDA-enabled COLMAP build is recommended for a supported NVIDIA GPU.
2. If COLMAP is already installed, the launcher searches the project folder, common Windows locations and system PATH automatically. A portable COLMAP folder can also be placed at `tools/COLMAP/` inside this project.
3. Run `run_local_windows.bat`. The launcher creates the virtual environment, installs dependencies, detects COLMAP and starts the website without asking for an executable path.
4. Open `http://127.0.0.1:8000` and upload a video. The platform applies its automatic reconstruction defaults.

The batch file creates `.venv` and installs Python dependencies. Keep the terminal open while the server runs.

## Linux / cloud container

Build and run on a host with NVIDIA Container Toolkit and a compatible NVIDIA GPU:

```bash
docker build -t reconstructai .
docker run --gpus all -p 8000:8000 -v "$PWD/uploads:/app/uploads" -v "$PWD/jobs:/app/jobs" reconstructai
```

The Docker image installs the distribution COLMAP package. Verify that the installed COLMAP build has CUDA support on the target host. A CPU-only or incompatible build may run slowly or fail to use the GPU.

## API

- `GET /api/health` — health check
- `POST /api/upload` — multipart field `file`
- `POST /api/jobs/{job_id}/start` — JSON: `{"mode":"fast","dense":true}` or `{"mode":"quality","dense":true}`
- `GET /api/jobs/{job_id}` — status and output list
- `GET /api/jobs/{job_id}/log` — recent worker log
- `GET /api/jobs/{job_id}/files/{path}` — download output

## Folder structure

```text
ReconstructAI/
├── app.py
├── engine/
│   └── reconstruct_colmap.py
├── static/
│   └── index.html
├── uploads/
├── jobs/
├── requirements.txt
├── Dockerfile
├── .env.example
├── run_local_windows.bat
└── README.md
```

## Production work still required

Before public multi-user deployment, add durable database-backed job state, a dedicated queue/worker service, object storage, authentication, upload quotas, cleanup policies, job cancellation, GPU scheduling, per-user isolation, rate limiting and observability. The current in-process background task and local filesystem are suitable for a single-worker prototype, not a public multi-tenant production service.


## Automatic operation (no configuration questions)

The browser interface has a single video upload and reconstruction action. It automatically selects the fast-preview processing profile (`mode=fast`) and starts the job. Automatic mode scans the complete clip at low analysis resolution, evaluates up to roughly three candidates per output time bin using sharpness, ORB feature count and spatial feature coverage, then retains up to 180 temporally distributed keyframes. It resizes reconstruction images to at most 960 px wide, limits SIFT to 6,000 features, uses sequential matching overlap 8 and runs two PatchMatch iterations. This restores more viewpoint coverage than the previous 50–96-frame preview profile while avoiding full-resolution SIFT and dense stereo on every decoded frame. Users are not asked to choose frame sampling, image resolution, feature limits, GPU settings, or reconstruction mode. The selected profile is a practical default, not a guarantee of identical runtime or complete geometry for every video.

The Windows launcher automatically detects COLMAP and never prompts for its path. If COLMAP is absent, it stops with a clear installation instruction rather than asking the user to type a path. The current COLMAP pipeline reconstructs the visible scene. Automatic dominant-object segmentation and object-only mesh extraction are not yet implemented; background geometry may therefore appear in results.

## Windows troubleshooting

- Start with `run_local_windows.bat`. The command window intentionally remains open while Uvicorn runs; do not close it while using the site.
- If startup exits, the launcher prints the error and keeps the window open. Full output is saved to `logs/startup.log`.
- Run `diagnose_windows.bat` to check Python, dependencies, COLMAP detection, app import and port 8000. Its report is saved to `logs/diagnostics.txt`.
- If port 8000 is already in use, stop the previous server window before starting another instance.
- The website can start even when COLMAP is missing; the health check and reconstruction request will report that COLMAP must be installed.

## Progressive preview and viewer improvements

The current automatic profile selects up to 180 temporally distributed keyframes using sharpness, ORB feature count and spatial feature coverage, at 960 px maximum width, 6,000 SIFT features, sequential matching overlap 8, and two PatchMatch iterations. This is a speed/quality trade-off; it does not guarantee a fixed completion time or a complete object surface.

After COLMAP sparse mapping, the engine attempts to export the sparse model as `workspace/sparse_preview.ply` using `model_converter`. When available, the web app publishes this preview immediately while dense stereo and meshing continue. The final mesh replaces the preview in the viewer when processing completes.

The browser viewer now recenters and normalizes the geometry itself before display, fits the camera to the model's bounding sphere, adjusts the ground grid to the model, and trims only extreme point-cloud coordinate outliers, normalizes the model scale, centres the geometry, fits the camera to the model bounds, and provides Fit model / Reset view controls. Use drag to rotate, scroll to zoom, and right-drag to pan.

The frame selector samples the full video timeline and keeps the sharpest candidate in each temporal bin. The pipeline records stage timings and PLY vertex/face counts. A PLY with zero faces is reported as point-cloud-only rather than represented as a completed surface mesh. This platform still does not perform semantic object segmentation; it reconstructs the visible scene. A genuine object-only model requires a reliable segmentation/masking stage and suitable object coverage. Real-time final dense reconstruction cannot be guaranteed for arbitrary videos on a 6 GB laptop GPU.


## Recovery: mesh an already-fused point cloud

If COLMAP fusion completed and wrote `dense/fused.ply` but the installed COLMAP build has no `poisson_mesher` or `delaunay_mesher`, do not rerun video reconstruction. Run `MESH_EXISTING_FUSED_PLY.bat`, paste the full path to the existing `fused.ply`, and wait for Open3D Poisson meshing. The tool writes `reconstructed_mesh_poisson.ply` beside the input point cloud. The original fused point cloud is never modified. The engine also uses Open3D directly for future jobs.

Open3D Poisson meshing estimates and orients normals, downsamples only the meshing copy to at most about 300,000 points to control laptop memory, runs octree depth 9, trims low-density vertices and clips extrapolated geometry to the source point-cloud bounds. The full-resolution fused point cloud remains available. Surface quality depends on point coverage and normal quality; Poisson may close holes or smooth thin structures and is not a guarantee of an accurate/watertight object.


## Two-pass progressive reconstruction (new)

Every job now runs two independent COLMAP passes. Pass 1 is a lightweight sparse-preview pass (up to 50 selected frames, 640 px, 3,000 SIFT features, overlap 5, dense stages disabled). If COLMAP successfully exports `preview_workspace/sparse_preview.ply`, the browser displays it while the job continues. Pass 2 is the higher-detail pass (fast profile: up to 160 frames, 960 px, 6,000 SIFT features, overlap 8, two PatchMatch iterations; quality profile: up to 220 frames, 1,280 px, 8,000 SIFT features, overlap 10, three iterations). The final mesh replaces the sparse preview when ready.

The preview is a sparse point cloud, not a finished object surface. It may be incomplete or visually noisy. The two-minute goal is a best-effort first-preview target for suitable videos and hardware, not a hard guarantee: video decoding, SIFT, matching and camera mapping can exceed 120 seconds, especially for long, blurred, low-texture or high-resolution videos. The full dense pass is intentionally allowed to continue after the preview so that quality is not sacrificed merely to satisfy a timer.

This version still does not include semantic object segmentation or a learned object-specific reconstruction model. It reconstructs the visible scene. For better results, capture a complete orbit with sharp overlapping views, stable exposure, minimal motion blur and a textured/non-reflective object surface.
