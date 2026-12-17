from streamlit.testing.v1 import AppTest

from lisbon_pricing.config import ROOT


def test_app_starts_without_errors() -> None:
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()

    assert not app.exception
