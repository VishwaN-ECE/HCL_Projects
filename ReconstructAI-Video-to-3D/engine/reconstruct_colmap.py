#!/usr/bin/env python3
"""ReconstructAI: quality-aware, progressive video-to-3D pipeline using COLMAP/SIFT."""
from __future__ import annotations
import argparse, json, math, shutil, subprocess, sys, time
from pathlib import Path
import cv2


def is_batch(exe: str) -> bool:
    return str(exe).lower().endswith((".bat", ".cmd"))


def command_for(exe: str, args: list) -> list[str] | str:
    exe = str(exe)
    args = [str(x) for x in args]
    if is_batch(exe) and sys.platform == "win32":
        # cmd /s /c needs one quoted command string. list2cmdline quotes paths
        # containing spaces; workspace paths are also moved outside project folders.
        inner = subprocess.list2cmdline([exe, *args])
        return f'cmd.exe /d /s /c "{inner}"'
    if is_batch(exe):
        return ["cmd.exe", "/d", "/c", exe, *args]
    return [exe, *args]


def invoke(exe, args, **kwargs):
    cmd = command_for(exe, args)
    return subprocess.run(cmd, shell=False, **kwargs) if isinstance(cmd, str) else subprocess.run(cmd, **kwargs)


def help_text(exe, command, log: Path) -> str:
    p = invoke(exe, [command, "-h"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
               text=True, errors="replace", timeout=60)
    out = p.stdout or ""
    with log.open("a", encoding="utf-8", errors="replace") as f:
        f.write(f"\n\n===== HELP {command} (exit {p.returncode}) =====\n{out}\n")
    if p.returncode != 0 and not out:
        raise RuntimeError(f"Unable to query COLMAP command: {command}")
    return out


def addopt(args: list, helpstr: str, option: str, value, required=False):
    if option in helpstr:
        args.extend([option, str(value)])
    elif required:
        raise RuntimeError(f"Installed COLMAP does not support required option {option}.")


def run_colmap(exe, args, log: Path, stage_name: str):
    cmd = command_for(exe, args)
    printable = cmd if isinstance(cmd, str) else subprocess.list2cmdline(cmd)
    print(f"\n> {printable}", flush=True)
    with log.open("a", encoding="utf-8", errors="replace") as f:
        f.write(f"\n\n===== {stage_name} =====\n> {printable}\n"); f.flush()
        p = subprocess.Popen(cmd, shell=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, errors="replace", bufsize=1) if isinstance(cmd, str) else \
            subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, errors="replace", bufsize=1)
        assert p.stdout is not None
        for line in p.stdout:
            print(line, end="", flush=True); f.write(line); f.flush()
        code = p.wait()
    if code:
        raise RuntimeError(f"COLMAP {stage_name} failed with exit code {code}. See {log}")


def reset_dir(path: Path):
    if path.exists(): shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _frame_quality(frame, orb):
    """Cheap full-frame quality score: sharpness, feature count and spatial coverage."""
    small = cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    sharp = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    keypoints = orb.detect(gray, None)
    count = len(keypoints)
    # Count occupied cells so features concentrated in one corner do not score highly.
    occupied = set()
    for kp in keypoints:
        x, y = kp.pt
        occupied.add((min(7, int(x / 60)), min(5, int(y / 45))))
    coverage = len(occupied) / 48.0
    # Normalize components to avoid sharpness dominating the score.
    score = 0.42 * min(1.0, sharp / 180.0) + 0.38 * min(1.0, count / 650.0) + 0.20 * coverage
    return score, sharp, count, coverage


def extract_keyframes(video: Path, outdir: Path, max_frames: int, max_width: int, quality: int):
    """Scan the entire clip cheaply, then retain sharp, feature-rich, spatially distributed views.

    Each temporal bin contributes its best candidate. This avoids a fixed every-Nth-frame
    strategy while preserving chronological order for COLMAP's sequential matcher.
    """
    reset_dir(outdir)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if reported < 1:
        reported = 1
    bins = min(max_frames, max(20, reported))
    # Examine up to three candidates per output bin; decode still proceeds through the whole video.
    sample_step = max(1, int(reported / max(1, bins * 3)))
    orb = cv2.ORB_create(nfeatures=900, scaleFactor=1.2, nlevels=8, edgeThreshold=15, fastThreshold=10)
    best = {}
    index = 0
    candidates = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if index % sample_step == 0:
            candidates += 1
            h, w = frame.shape[:2]
            if w > max_width:
                nh = max(1, round(h * max_width / w))
                frame = cv2.resize(frame, (max_width, nh), interpolation=cv2.INTER_AREA)
            b = min(bins - 1, int(index * bins / reported))
            score, sharp, feature_count, coverage = _frame_quality(frame, orb)
            old = best.get(b)
            if old is None or score > old[0]:
                best[b] = (score, index, frame.copy(), sharp, feature_count, coverage)
        index += 1
    cap.release()
    chosen = sorted(best.values(), key=lambda x: x[1])
    if len(chosen) < 20:
        raise RuntimeError(f"Only {len(chosen)} usable keyframes found; video needs more clear viewpoints.")
    for n, item in enumerate(chosen):
        score, source_index, frame, sharp, feature_count, coverage = item
        name = outdir / f"frame_{n:05d}.jpg"
        if not cv2.imwrite(str(name), frame, [cv2.IMWRITE_JPEG_QUALITY, quality]):
            raise RuntimeError(f"Could not write extracted frame: {name}")
    meta = {
        "fps": fps, "source_frames_reported": reported, "frames_read": index,
        "frames_extracted": len(chosen), "max_frames": max_frames,
        "candidate_frames_analysed": candidates, "sample_step": sample_step,
        "max_image_width": max_width, "jpeg_quality": quality,
        "selection": "whole-video scan; best sharpness + ORB feature count + spatial coverage per temporal bin",
        "mean_quality_score": round(sum(x[0] for x in chosen) / len(chosen), 4),
        "mean_sharpness": round(sum(x[3] for x in chosen) / len(chosen), 3),
        "mean_orb_features": round(sum(x[4] for x in chosen) / len(chosen), 1),
        "mean_feature_coverage": round(sum(x[5] for x in chosen) / len(chosen), 4),
        "selected_source_frame_indices": [int(x[1]) for x in chosen]
    }
    return meta


def find_model(sparse: Path) -> Path:
    models = []
    for folder in sparse.iterdir():
        if not folder.is_dir(): continue
        images = folder / "images.bin"
        points = folder / "points3D.bin"
        if images.exists():
            # Prefer registered-image count proxy, then reconstructed point data size.
            models.append(((images.stat().st_size, points.stat().st_size if points.exists() else 0), folder))
    if not models: raise RuntimeError("COLMAP did not register a usable camera model. Check texture, overlap, blur and camera motion.")
    return max(models, key=lambda x: x[0])[1]



def ply_header_stats(path: Path) -> dict:
    """Read PLY header counts without loading the complete geometry into memory."""
    stats = {"vertices": 0, "faces": 0, "format": "unknown"}
    try:
        with path.open("rb") as f:
            for _ in range(256):
                line = f.readline()
                if not line: break
                text = line.decode("ascii", errors="ignore").strip()
                if text.startswith("format "): stats["format"] = text
                elif text.startswith("element vertex "): stats["vertices"] = int(text.split()[-1])
                elif text.startswith("element face "): stats["faces"] = int(text.split()[-1])
                elif text == "end_header": break
    except Exception:
        pass
    return stats



def build_poisson_mesh(point_cloud_path: Path, mesh_path: Path, log: Path, max_points: int = 300_000):
    """Create a triangle mesh from COLMAP fused points using Open3D Poisson reconstruction."""
    try:
        import open3d as o3d
        import numpy as np
    except Exception as exc:
        raise RuntimeError("Open3D is required for meshing because this COLMAP build has no mesher. Install requirements.txt (open3d==0.19.0).") from exc

    print("[MESH] Loading fused point cloud for Poisson surface reconstruction...", flush=True)
    pcd = o3d.io.read_point_cloud(str(point_cloud_path))
    if pcd.is_empty() or len(pcd.points) < 1000:
        raise RuntimeError("Fused point cloud is empty or too small for surface reconstruction.")
    # Open3D API differs across releases: some return a PointCloud, while
    # older wrappers may return (PointCloud, indices). Never subscript the
    # PointCloud object itself.
    cleaned = pcd.remove_non_finite_points()
    if isinstance(cleaned, tuple):
        pcd = cleaned[0]
    elif cleaned is not None:
        pcd = cleaned

    # Keep the original fused.ply untouched; use a controlled-size copy for meshing.
    if len(pcd.points) > max_points:
        bounds = pcd.get_axis_aligned_bounding_box()
        diagonal = max(float(bounds.get_max_extent()), 1e-6)
        voxel = diagonal / 500.0
        sampled = pcd.voxel_down_sample(voxel)
        for _ in range(10):
            if len(sampled.points) <= max_points:
                break
            voxel *= 1.25
            sampled = pcd.voxel_down_sample(voxel)
        pcd = sampled
    if len(pcd.points) < 1000:
        raise RuntimeError("Point-cloud downsampling left too few points for meshing.")

    bounds = pcd.get_axis_aligned_bounding_box()
    normal_radius = max(float(bounds.get_max_extent()) * 0.02, 1e-6)
    print(f"[MESH] Estimating normals for {len(pcd.points):,} points (radius={normal_radius:.6g})...", flush=True)
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=normal_radius, max_nn=40))
    pcd.orient_normals_consistent_tangent_plane(30)

    print("[MESH] Running Poisson reconstruction (octree depth 9)...", flush=True)
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=9, width=0, scale=1.1, linear_fit=True
    )
    density = np.asarray(densities)
    if density.size:
        cutoff = float(np.quantile(density, 0.02))
        mesh.remove_vertices_by_mask(density < cutoff)

    bbox = pcd.get_axis_aligned_bounding_box()
    bbox = bbox.scale(1.015, bbox.get_center())
    mesh = mesh.crop(bbox)
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()
    mesh.compute_vertex_normals()
    if len(mesh.vertices) < 100 or len(mesh.triangles) < 100:
        raise RuntimeError("Poisson reconstruction did not produce a usable triangle surface.")
    if not o3d.io.write_triangle_mesh(str(mesh_path), mesh, write_ascii=False, compressed=False):
        raise RuntimeError("Open3D could not write the reconstructed mesh.")
    stats = {"vertices": len(mesh.vertices), "faces": len(mesh.triangles),
             "meshing_input_points": len(pcd.points), "algorithm": "Open3D Poisson surface reconstruction",
             "poisson_depth": 9}
    with log.open("a", encoding="utf-8", errors="replace") as f:
        f.write("\nOPEN3D MESH STATS: " + json.dumps(stats) + "\n")
    print(f"[MESH] Mesh saved: {stats['vertices']:,} vertices, {stats['faces']:,} triangles.", flush=True)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True); ap.add_argument("--colmap", required=True)
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--max-frames", type=int, default=180)
    ap.add_argument("--max-width", type=int, default=960)
    ap.add_argument("--jpeg-quality", type=int, default=94)
    ap.add_argument("--max-features", type=int, default=6000)
    ap.add_argument("--overlap", type=int, default=8)
    ap.add_argument("--iterations", type=int, default=2)
    ap.add_argument("--gpu-index", default="0")
    ap.add_argument("--skip-dense", action="store_true")
    args = ap.parse_args()
    video = Path(args.video).expanduser().resolve(); exe = str(args.colmap).strip().strip('"')
    if not video.is_file(): raise SystemExit(f"Video not found: {video}")
    if not Path(exe).exists() and not shutil.which(exe): raise SystemExit(f"COLMAP not found: {exe}")
    if args.max_frames < 20 or args.max_width < 320 or args.max_features < 500 or args.iterations < 1:
        raise SystemExit("Invalid reconstruction settings.")
    ws = Path(args.workspace).expanduser().resolve(); ws.mkdir(parents=True, exist_ok=True)
    images, sparse, dense = ws / "images", ws / "sparse", ws / "dense"
    db, log = ws / "database.db", ws / "colmap_pipeline.log"
    started = time.time(); timings = {}
    log.write_text(f"RECONSTRUCTAI QUALITY-AWARE PIPELINE\nStarted {time.ctime()}\n", encoding="utf-8")
    print("RECONSTRUCTAI - QUALITY-AWARE FAST PROFILE", flush=True)
    print(f"Max frames: {args.max_frames}; width: {args.max_width}; SIFT features: {args.max_features}; PatchMatch iterations: {args.iterations}", flush=True)
    # Read this installed COLMAP build's actual supported options.
    helps = {name: help_text(exe, name, log) for name in
             ("feature_extractor", "sequential_matcher", "mapper", "image_undistorter",
              "patch_match_stereo", "stereo_fusion", "model_converter")}

    def stage(label, fn):
        t = time.time(); result = fn(); timings[label] = round(time.time() - t, 2); return result

    print("\n[1/7] Selecting sharp, temporally distributed frames...", flush=True)
    meta = stage("frame_selection_seconds", lambda: extract_keyframes(video, images, args.max_frames, args.max_width, args.jpeg_quality))
    (ws / "input_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Selected {meta['frames_extracted']} frames from {meta['frames_read']} decoded frames; analysed {meta['candidate_frames_analysed']} candidates; mean feature coverage {meta['mean_feature_coverage']:.3f}.", flush=True)
    if db.exists(): db.unlink()
    reset_dir(sparse); reset_dir(dense)

    print("\n[2/7] SIFT feature extraction...", flush=True)
    def feature():
        a = ["feature_extractor", "--database_path", db, "--image_path", images]
        addopt(a, helps["feature_extractor"], "--ImageReader.camera_model", "OPENCV")
        addopt(a, helps["feature_extractor"], "--ImageReader.single_camera", "1")
        addopt(a, helps["feature_extractor"], "--SiftExtraction.max_num_features", args.max_features, True)
        addopt(a, helps["feature_extractor"], "--FeatureExtraction.use_gpu", "1")
        run_colmap(exe, a, log, "SIFT feature extraction")
    stage("sift_seconds", feature)

    print("\n[3/7] Matching overlapping views...", flush=True)
    def matching():
        a = ["sequential_matcher", "--database_path", db]
        addopt(a, helps["sequential_matcher"], "--SequentialMatching.overlap", args.overlap)
        addopt(a, helps["sequential_matcher"], "--SequentialMatching.loop_detection", "1")
        addopt(a, helps["sequential_matcher"], "--FeatureMatching.use_gpu", "1")
        run_colmap(exe, a, log, "sequential matching")
    stage("matching_seconds", matching)

    print("\n[4/7] Estimating camera poses and sparse 3D points...", flush=True)
    def sparse_reconstruction():
        a = ["mapper", "--database_path", db, "--image_path", images, "--output_path", sparse]
        for opt, val in (("--Mapper.ba_refine_focal_length", "1"),
                         ("--Mapper.ba_refine_principal_point", "0"),
                         ("--Mapper.ba_refine_extra_params", "1")):
            addopt(a, helps["mapper"], opt, val)
        run_colmap(exe, a, log, "sparse reconstruction")
        return find_model(sparse)
    model = stage("sparse_seconds", sparse_reconstruction)
    (ws / "selected_sparse_model.txt").write_text(str(model), encoding="utf-8")
    sparse_preview = ws / "sparse_preview.ply"
    if helps["model_converter"]:
        try:
            run_colmap(exe, ["model_converter", "--input_path", model, "--output_path", sparse_preview, "--output_type", "PLY"], log, "sparse preview export")
            if sparse_preview.is_file() and sparse_preview.stat().st_size > 0:
                print("PREVIEW_READY: workspace/sparse_preview.ply", flush=True)
        except Exception as e: print(f"Sparse preview export warning: {e}", flush=True)
    if args.skip_dense:
        print("PIPELINE COMPLETED (SPARSE PREVIEW ONLY)", flush=True); return 0

    print("\n[5/7] Preparing undistorted images...", flush=True)
    def undistort():
        a = ["image_undistorter", "--image_path", images, "--input_path", model,
             "--output_path", dense, "--output_type", "COLMAP"]
        addopt(a, helps["image_undistorter"], "--max_image_size", args.max_width)
        run_colmap(exe, a, log, "image undistortion")
    stage("undistortion_seconds", undistort)

    print("\n[6/7] Computing dense depth maps (GPU)...", flush=True)
    def patchmatch():
        a = ["patch_match_stereo", "--workspace_path", dense, "--workspace_format", "COLMAP"]
        addopt(a, helps["patch_match_stereo"], "--PatchMatchStereo.gpu_index", args.gpu_index)
        addopt(a, helps["patch_match_stereo"], "--PatchMatchStereo.num_iterations", args.iterations)
        addopt(a, helps["patch_match_stereo"], "--PatchMatchStereo.geom_consistency", "false")
        addopt(a, helps["patch_match_stereo"], "--PatchMatchStereo.max_image_size", args.max_width)
        addopt(a, helps["patch_match_stereo"], "--PatchMatchStereo.window_radius", "4")
        run_colmap(exe, a, log, "PatchMatch dense stereo")
    stage("patchmatch_seconds", patchmatch)

    print("\n[7/7] Fusing dense points and generating surface mesh...", flush=True)
    def fuse_and_mesh():
        fused = dense / "fused.ply"
        a = ["stereo_fusion", "--workspace_path", dense, "--workspace_format", "COLMAP", "--output_path", fused]
        addopt(a, helps["stereo_fusion"], "--input_type", "photometric")
        run_colmap(exe, a, log, "stereo fusion")
        if not fused.is_file() or fused.stat().st_size < 256: raise RuntimeError("Dense fusion produced no usable point cloud.")
        mesh = dense / "reconstructed_mesh_poisson.ply"
        mesh_stats = build_poisson_mesh(fused, mesh, log)
        return fused, mesh, mesh_stats
    fused, mesh, mesh_stats = stage("fusion_and_mesh_seconds", fuse_and_mesh)
    fused_stats = ply_header_stats(fused)
    summary = {"status": "completed", "video": str(video), **meta,
               "sparse_model": str(model), "sparse_preview": str(sparse_preview) if sparse_preview.exists() else None,
               "fused_point_cloud": str(fused), "fused_point_cloud_stats": fused_stats,
               "mesh": str(mesh), "mesh_stats": mesh_stats,
               "mesh_size_bytes": mesh.stat().st_size,
               "mesh_is_surface": mesh_stats["faces"] > 0,
               "quality_status": "surface_mesh" if mesh_stats["faces"] > 0 else "point_cloud_only_or_mesh_without_faces",
               "stage_timings_seconds": timings,
               "total_seconds": round(time.time() - started, 2),
               "settings": {"max_frames": args.max_frames, "max_width": args.max_width,
                            "max_features": args.max_features, "iterations": args.iterations,
                            "overlap": args.overlap, "gpu_index": args.gpu_index},
               "quality_notes": ["A successful COLMAP run does not prove that the target object is fully reconstructed.",
                                 "This pipeline reconstructs the visible scene; automatic semantic object segmentation is not included.",
                                 "Monocular scale is arbitrary without a known measurement.",
                                 "Smooth, reflective or textureless surfaces may remain incomplete."]}
    (ws / "reconstruction_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nPIPELINE COMPLETED", flush=True)
    print(f"MESH_READY: {mesh}", flush=True)
    print(f"FUSED_READY: {fused}", flush=True)
    print(f"TOTAL_SECONDS: {summary['total_seconds']}", flush=True)
    return 0


if __name__ == "__main__":
    try: sys.exit(main())
    except KeyboardInterrupt: print("Interrupted.", file=sys.stderr); sys.exit(130)
    except Exception as exc: print(f"RECONSTRUCTION FAILED: {exc}", file=sys.stderr); sys.exit(1)
