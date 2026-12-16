from __future__ import annotations
import os, shutil, sys
from pathlib import Path


def _valid(path: Path) -> bool:
    return path.is_file() and path.name.lower() in {"colmap.bat", "colmap.cmd", "colmap.exe"}


def find_colmap(project_root: Path | None = None) -> str | None:
    """Find COLMAP without prompting. Returns an absolute executable path or None."""
    project_root = (project_root or Path(__file__).resolve().parents[1]).resolve()
    candidates: list[Path] = []

    # Explicit environment configuration always has priority.
    for key in ("COLMAP_EXE", "COLMAP_PATH"):
        value = os.getenv(key, "").strip().strip('"')
        if value:
            p = Path(value).expanduser()
            candidates.append(p)
            if p.is_dir():
                candidates.extend(p / n for n in ("COLMAP.bat", "colmap.bat", "colmap.exe"))

    # Executable already available on PATH.
    for name in ("colmap.exe", "colmap.bat", "colmap"):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))

    # Project-local portable distributions and common Windows locations.
    names = ("COLMAP.bat", "colmap.bat", "COLMAP.exe", "colmap.exe")
    roots = [
        project_root,
        project_root.parent,
        Path(os.getenv("ProgramFiles", r"C:\Program Files")) / "COLMAP",
        Path(os.getenv("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "COLMAP",
        Path(os.getenv("LOCALAPPDATA", str(Path.home()))) / "Programs" / "COLMAP",
        Path(r"C:\COLMAP"), Path(r"D:\COLMAP"), Path(r"E:\COLMAP"),
        Path(r"E:\Charger_360_Reconstruction_V2\Charger_360_Reconstruction_V2\colmap-x64-windows-cuda"),
    ]
    for root in roots:
        candidates.extend(root / n for n in names)
        candidates.extend(root / "bin" / n for n in names)

    seen: set[str] = set()
    for candidate in candidates:
        try:
            resolved = candidate.expanduser().resolve()
            key = str(resolved).lower()
            if key in seen:
                continue
            seen.add(key)
            if _valid(resolved):
                return str(resolved)
        except (OSError, RuntimeError):
            continue

    # Bounded search inside the project and common install roots. Avoid scanning
    # the entire drive or user profile, which would make startup unpredictable.
    for root in (project_root, project_root.parent):
        if not root.is_dir():
            continue
        try:
            for current, dirs, files in os.walk(root):
                depth = len(Path(current).relative_to(root).parts)
                dirs[:] = [d for d in dirs if d.lower() not in {".venv", "venv", "node_modules", "__pycache__", ".git", "uploads", "jobs"}]
                if depth > 5:
                    dirs[:] = []
                    continue
                for filename in files:
                    if filename.lower() in {"colmap.bat", "colmap.exe"}:
                        found = Path(current) / filename
                        if _valid(found):
                            return str(found.resolve())
        except (OSError, ValueError):
            pass
    return None


if __name__ == "__main__":
    result = find_colmap()
    if result:
        print(result)
        raise SystemExit(0)
    print("COLMAP_NOT_FOUND", file=sys.stderr)
    raise SystemExit(2)
