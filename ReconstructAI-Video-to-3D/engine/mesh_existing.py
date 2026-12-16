#!/usr/bin/env python3
import argparse
from pathlib import Path
from reconstruct_colmap import build_poisson_mesh

p=argparse.ArgumentParser(description="Create a Poisson mesh from an existing COLMAP fused PLY.")
p.add_argument("--input", required=True, help="Path to an existing fused.ply")
p.add_argument("--output", default=None, help="Output mesh path; defaults beside input")
a=p.parse_args()
src=Path(a.input).expanduser().resolve()
if not src.is_file(): raise SystemExit(f"Input PLY not found: {src}")
out=Path(a.output).expanduser().resolve() if a.output else src.with_name("reconstructed_mesh_poisson.ply")
log=src.with_name("poisson_meshing.log")
stats=build_poisson_mesh(src,out,log)
print(f"\nSUCCESS: {out}")
print(f"Vertices: {stats['vertices']:,}; triangles: {stats['faces']:,}")
