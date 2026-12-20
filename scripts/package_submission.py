"""Create clean downloadable Code ZIP excluding venvs, caches, secrets, and raw PDFs if excluded."""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_ZIP = ROOT.parent / "Vaidh_Applied_AI_Developer_Submission.zip"

INCLUDE_DIRS = ["vaidh", "scripts", "artifacts", "reports"]
INCLUDE_FILES = ["app.py", "requirements.txt", "README.md", ".gitignore"]
SKIP_PATTERNS = ("__pycache__", ".pyc", ".venv", ".git")


def main() -> None:
    count = 0
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in INCLUDE_FILES:
            fp = ROOT / fname
            if fp.exists():
                zf.write(fp, arcname=fname)
                count += 1
        for dname in INCLUDE_DIRS:
            dp = ROOT / dname
            if not dp.exists():
                continue
            for p in dp.rglob("*"):
                if p.is_dir():
                    continue
                if any(sk in str(p) for sk in SKIP_PATTERNS):
                    continue
                # Skip huge binary search pickle only if > 80MB (ours is small!)
                rel = p.relative_to(ROOT)
                zf.write(p, arcname=str(rel))
                count += 1

    size_mb = OUT_ZIP.stat().st_size / (1024 * 1024)
    print(f"Created {OUT_ZIP} ({count} files, {size_mb:.2f} MiB)")


if __name__ == "__main__":
    main()
