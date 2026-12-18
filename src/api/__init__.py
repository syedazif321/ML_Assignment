"""
FastAPI service for the trained ADENO / SQUAMOUS classifiers (Stage 8).

The project's modules (config, preprocessing, ...) are imported as top-level
modules, and the saved .joblib pipelines refer to them that way (for example
preprocessing.none_to_nan). Putting src/ on the import path here makes both
`uvicorn src.api.main:app` (from the project root) and `uvicorn api.main:app
--app-dir src` work, wherever the process is started from.
"""

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
