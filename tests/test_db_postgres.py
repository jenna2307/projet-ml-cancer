import pytest

from src.db.database import get_engine, get_sessionmaker, init_db, ping, save_inference
from src.db.models import Inference

pytestmark = pytest.mark.skipif(not ping(), reason="PostgreSQL (Docker) injoignable")


def test_inference_saved_in_real_postgres():
    init_db()
    with get_sessionmaker()() as session:
        row = save_inference(
            session,
            input_data={"age": 50},
            prediction="test",
            model_version="test",
            status="success",
        )
        found = session.get(Inference, row.id)
        assert found is not None
        assert found.model_version == "test"
        assert found.status == "success"

        session.delete(found)
        session.commit()