"""Run the collector without installing the package (works the same on Windows, macOS and Linux).

    python scripts/collect.py --start 2022-01 --end 2026-09 --per-month 200
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fos_complaints.collect import main  # noqa: E402

if __name__ == "__main__":
    main()
