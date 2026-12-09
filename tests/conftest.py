import pytest

from app.api.v1.services.visual_ask import clear_answer_cache


@pytest.fixture(autouse=True)
def _fresh_ask_cache():
    clear_answer_cache()
    yield
    clear_answer_cache()
