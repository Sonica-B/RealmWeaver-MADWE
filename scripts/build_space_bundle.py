"""Assemble the files for the Hugging Face Space that runs the planner service.

Only the planner, the WFC solver and the files the Dockerfile needs are copied.
The Space card (deploy/hf-space/README.md) becomes the bundle's README.md.

    python scripts/build_space_bundle.py <out_dir>
    hf upload <user>/<space> <out_dir> . --repo-type space
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ["Dockerfile", ".dockerignore", "requirements-service.txt", "setup.py"]
PACKAGES = ["planner", "wfc"]


def build(out: Path) -> list:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for name in FILES:
        shutil.copy2(ROOT / name, out / name)
    for package in PACKAGES:
        for src in sorted((ROOT / "src" / package).glob("*.py")):
            dest = out / "src" / package / src.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
    shutil.copy2(ROOT / "deploy" / "hf-space" / "README.md", out / "README.md")
    return sorted(str(p.relative_to(out)).replace("\\", "/") for p in out.rglob("*") if p.is_file())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    for path in build(Path(sys.argv[1])):
        print(path)
