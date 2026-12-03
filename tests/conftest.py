import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

# Les tests utilisent SQLite : ils ne demandent ni PostgreSQL ni MLflow lancés.
os.environ["IGNORE_FEATURES_FILE"] = "1"
os.environ.setdefault("DATABASE_URL", "sqlite:///" + str(ROOT / ".pytest_cache" / "test.db"))
(ROOT / ".pytest_cache").mkdir(exist_ok=True)

from get_data import make_synthetic  # noqa: E402

from src.config import load_config  # noqa: E402


@pytest.fixture(scope="session")
def config():
    return load_config(ROOT / "config" / "config.yaml")


@pytest.fixture(scope="session")
def synthetic_df():
    return make_synthetic(n_patients=400, seed=0)
