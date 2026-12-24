import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from shared_shelf.config import load_config

ROOT = Path(__file__).parent.parent
FIXTURES = ROOT / "tests" / "fixtures"


@pytest.fixture(params=["test", "operation"], ids=["5초", "15초"])
def config(request):
    """마커 방식."""
    return load_config(ROOT / "config.default.toml", request.param, "marker")


@pytest.fixture
def test_config():
    """마커 방식."""
    return load_config(ROOT / "config.default.toml", "test", "marker")


@pytest.fixture(params=["test", "operation"], ids=["5초", "15초"])
def shape_config(request):
    return load_config(ROOT / "config.default.toml", request.param, "shape")


@pytest.fixture
def shelf_image():
    data = np.fromfile(FIXTURES / "shelf_front.png", np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


@pytest.fixture
def expected_positions():
    data = json.loads((FIXTURES / "shelf_front_expected.json").read_text("utf-8"))
    return {i["marker_id"]: (i["floor"], i["slot"]) for i in data["items"]}
