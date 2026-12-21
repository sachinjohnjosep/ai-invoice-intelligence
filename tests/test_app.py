"""Smoke tests: every dashboard page renders without an exception.

Needs the built database and models (python -m src.pipeline); skipped otherwise.
"""
import pytest

from src import config

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

PAGES = ["1_overview", "2_invoice_management", "3_risk_analysis", "4_model_performance", "5_approval_management"]


@pytest.mark.skipif(not config.DATABASE_PATH.exists(), reason="run python -m src.pipeline first")
@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    import sys

    sys.path.insert(0, str(config.PROJECT_ROOT / "app"))
    app = AppTest.from_file(str(config.PROJECT_ROOT / "app" / "pages" / f"{page}.py"), default_timeout=120)
    app.run()
    assert not app.exception, app.exception
