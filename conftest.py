"""Root conftest.py — adds project root to sys.path so pytest finds app/ and src/."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
