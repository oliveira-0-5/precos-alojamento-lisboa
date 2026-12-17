import pytest
from streamlit.testing.v1 import AppTest

from lisbon_pricing.config import ROOT


@pytest.fixture
def app() -> AppTest:
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()


def test_app_starts_and_shows_the_disclaimer(app: AppTest) -> None:
    assert not app.exception
    assert any("Não é aconselhamento comercial" in caption.value for caption in app.caption)


def test_private_room_asks_about_the_bathroom(app: AppTest) -> None:
    app.selectbox[1].select("Quarto privado").run()

    assert not app.exception
    assert "A casa de banho é" in [box.label for box in app.selectbox]


def test_changing_parish_works(app: AppTest) -> None:
    app.selectbox[0].select("Olivais").run()

    assert not app.exception
