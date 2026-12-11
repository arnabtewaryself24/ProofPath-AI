
from pathlib import Path
import runpy

PROJECT_ROOT = Path(__file__).resolve().parents[2]

APP_PATH = PROJECT_ROOT / "app" / "evidence_intelligence.py"

runpy.run_path(str(APP_PATH), run_name="__main__")

