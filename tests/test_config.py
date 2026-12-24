import pytest

from shared_shelf.config import ConfigError, load_config
from tests.conftest import ROOT


def test_기준_시간은_설정의_묶음에서_고른다():
    assert load_config(ROOT / "config.default.toml", "test").timing.rent_seconds == 5
    assert load_config(ROOT / "config.default.toml", "operation").timing.return_seconds == 15


@pytest.mark.parametrize("old,new", [
    ("marker_ids = [4, 5, 6, 7]", "marker_ids = [3, 5, 6, 7]"),
    ('profile = "test"', 'profile = "없음"'),
    ("floor = 2", "floor = 3"),
    ('method = "shape"', 'method = "없음"'),
    ('label = "mouse"', 'label = "keyboard"'),
    ('label = "mouse"', 'label = "rat"'),
    ("input_size = 960", "input_size = 950"),
])
def test_잘못된_설정은_시작할_때_거부한다(tmp_path, old, new):
    text = (ROOT / "config.default.toml").read_text("utf-8")
    assert old in text
    (tmp_path / "config.toml").write_text(text.replace(old, new, 1), "utf-8")
    with pytest.raises(ConfigError):
        load_config(tmp_path / "config.toml")


def test_기본은_형태_인식이고_방식마다_DB가_다르다():
    shape = load_config(ROOT / "config.default.toml")
    marker = load_config(ROOT / "config.default.toml", method="marker")
    assert (shape.method, marker.method) == ("shape", "marker")
    assert shape.database != marker.database
    assert marker.database.name == "shelf.db"  # 1차에서 쓰던 기록을 그대로 쓴다
