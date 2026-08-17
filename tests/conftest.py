import os
from pathlib import Path

# Tests stay offline/fast: do not load HuBERT/YAMNet during pytest.
os.environ["ENABLE_FOUNDATION_MODELS"] = "0"
os.environ.setdefault("DATA_DIR", str(Path(__file__).resolve().parents[1] / "data"))

from autoace.config import get_settings
from autoace.logging_setup import setup_logging

get_settings.cache_clear()
setup_logging("INFO")
