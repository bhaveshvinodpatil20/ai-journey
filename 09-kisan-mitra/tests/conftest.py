import sys
from pathlib import Path

# Make this project's `src`, `api` and `app` importable from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
