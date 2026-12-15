"""pytest setup: make `import procurement_agent` work when running plain `pytest`."""

import sys
from pathlib import Path

# pytest puts the tests folder on the path, not the repo root, so add the root ourselves.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
