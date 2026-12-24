"""설정만 바꿔 물품의 종류 수와 종류별 개수를 조정한다(N1-04)."""

import re

import pytest

from shared_shelf.app import format_status
from shared_shelf.config import ConfigError, load_config
from shared_shelf.service import create_service
from shared_shelf.shape import Sighting
from shared_shelf.storage import Store
from tests.conftest import ROOT

DEFAULT = (ROOT / "config.default.toml").read_text("utf-8")


def write(tmp_path, kinds, labels=("calculator", "mouse", "keyboard", "cable"), shelf=None):
    """kinds로 물품 종류를 통째로 바꾼 설정."""
    head, rest = DEFAULT.split("[[kinds]]", 1)
    text = head + kinds + rest[rest.index("[camera]"):]
    text = re.sub(r"labels = .*", f"labels = {list(labels)}", text)
    if shelf:
        text = text.replace("slots = 4 ", f"slots = {shelf} ", 1)
    path = tmp_path / "config.toml"
    path.write_text(text, "utf-8")
    return path


def kind(name, label, floor, count, more=""):
    return f'[[kinds]]\nname = "{name}"\nlabel = "{label}"\nfloor = {floor}\ncount = {count}\n{more}\n'


class Shelf:
    def __init__(self, config, path):
        self.config, self.now = config, 1_800_000_000.0
        self.store = Store(config, path)
        self.service = create_service(config, self.store)

    def show(self, *items, seconds=6):
        for _ in range(seconds * 4):
            self.service.process(self.now, tuple(Sighting(*i) for i in items))
            self.now += 0.25

    def stock(self):
        return {r["kind"]: (r["stored"], r["rented"], r["misplaced"])
                for r in self.store.inventory()}


def test_배포한_설정은_형태_방식에서만_책받침을_보류한다():
    shape = load_config(ROOT / "config.toml", method="shape")
    marker = load_config(ROOT / "config.toml", method="marker")
    assert [k.label for k in shape.kinds] == ["calculator", "mouse", "keyboard"]
    assert shape.shape.labels == ("calculator", "mouse", "keyboard")
    assert [k.name for k in marker.kinds] == ["전자계산기", "책받침", "마우스", "키보드"]
    assert shape.floor_name(2) == "지정 없음"


def test_보류한_종류를_다시_넣어도_다른_종류의_번호는_그대로다(tmp_path):
    text = (ROOT / "config.toml").read_text("utf-8")
    before = load_config(ROOT / "config.toml", method="shape")
    path = tmp_path / "config.toml"
    path.write_text(text.replace('methods = ["marker"]\n', "", 1)
                    .replace('"keyboard"]', '"keyboard", "writing_board"]', 1), "utf-8")
    after = load_config(path, method="shape")
    assert len(after.kinds) == 4 and after.shape.labels[-1] == "writing_board"
    assert set(before.kinds) < set(after.kinds)


def test_종류를_둘로_줄이고_층을_비워_둘_수_있다(tmp_path):
    config = load_config(write(
        tmp_path, kind("마우스", "mouse", 1, 2) + kind("키보드", "keyboard", 3, 1)))
    shelf = Shelf(config, tmp_path / "a.db")
    shelf.show(("마우스", (1, 1)), ("마우스", (1, 2)), ("키보드", (3, 4)))
    assert shelf.stock() == {"마우스": (2, 0, 0), "키보드": (1, 0, 0)}
    shelf.show(("마우스", (1, 1)), ("마우스", (4, 2)), ("키보드", (3, 4)))  # 지정 없는 층은 예외
    assert shelf.stock()["마우스"] == (2, 0, 1)
    assert "4층(지정 없음)" in format_status(config, shelf.store)


def test_한_층을_나눠_다섯_종류를_둘_수_있다(tmp_path):
    config = load_config(write(tmp_path, "".join([
        kind("전자계산기", "calculator", 1, 4), kind("마우스", "mouse", 2, 2, "slots = [1, 2]"),
        kind("케이블", "cable", 2, 2, "slots = [3, 4]"), kind("키보드", "keyboard", 3, 3),
        kind("허브", "hub", 4, 1)]), ("calculator", "mouse", "keyboard", "cable", "hub")))
    shelf = Shelf(config, tmp_path / "a.db")
    shelf.show(("마우스", (2, 1)), ("마우스", (2, 2)), ("케이블", (2, 3)), ("허브", (4, 4)))
    assert shelf.stock()["마우스"] == (2, 0, 0) and shelf.stock()["케이블"] == (1, 1, 0)
    # 같은 층이라도 다른 종류의 칸에 놓으면 예외다.
    shelf.show(("마우스", (2, 1)), ("마우스", (2, 4)), ("케이블", (2, 3)), ("허브", (4, 4)))
    assert shelf.stock()["마우스"] == (2, 0, 1)
    assert shelf.store.array(2)[3]["is_exception"] == 1


def test_칸_수보다_많이_둘_수_있다(tmp_path):
    config = load_config(write(tmp_path, kind("마우스", "mouse", 1, 6)))
    shelf = Shelf(config, tmp_path / "a.db")
    items = [("마우스", (1, s)) for s in (1, 1, 2, 3, 4, 4)]
    shelf.show(*items)
    assert shelf.stock() == {"마우스": (6, 0, 0)} and len(shelf.store.floor_items(1)) == 6
    assert "칸보다 많은 물품 2개" in format_status(config, shelf.store)
    shelf.show(*items[1:])
    assert shelf.stock() == {"마우스": (5, 1, 0)}
    assert all(n["marker_id"] is not None for n in shelf.store.array(1))


def test_개수를_늘리고_줄여도_기존_기록이_이어진다(tmp_path):
    items = [("마우스", (1, s)) for s in (1, 2, 3, 4)]
    path = tmp_path / "a.db"
    for count, seen, expected in [(2, 1, (1, 1, 0)), (4, 3, (3, 1, 0)), (3, 3, (3, 0, 0))]:
        shelf = Shelf(load_config(write(tmp_path, kind("마우스", "mouse", 1, count))), path)
        shelf.show(*items[:seen], seconds=12)
        assert shelf.stock() == {"마우스": expected}
        shelf.now += 100
        shelf.store.close()


def test_형태_방식은_count만_바꾸면_된다(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(DEFAULT.replace("count = 4", "count = 6", 1), "utf-8")
    ids = load_config(path).kinds[0].marker_ids
    assert ids[:4] == (0, 1, 2, 3) and len(set(ids)) == 6
    with pytest.raises(ConfigError, match="marker_ids"):  # 마커 방식은 붙일 마커 번호가 필요하다
        load_config(path, method="marker")


@pytest.mark.parametrize("kinds,message", [
    ("", "하나 이상|빠졌거나"),
    (kind("마우스", "mouse", 5, 1), "층은"),
    (kind("마우스", "mouse", 1, 0), "count"),
    (kind("마우스", "rat", 1, 1), "labels"),
    (kind("마우스", "mouse", 1, 1, "slots = [5]"), "slots"),
    (kind("마우스", "mouse", 1, 1) + kind("키보드", "keyboard", 1, 1), "함께 지정"),
    (kind("마우스", "mouse", 1, 1, "colour = 3"), "모르는 설정"),
    (kind("마우스", "mouse", 1, 1, 'methods = ["tag"]'), "methods"),
    (kind("마우스", "mouse", 1, 1, 'methods = ["marker"]'), "하나 이상"),
])
def test_잘못된_종류는_이유를_알린다(tmp_path, kinds, message):
    with pytest.raises(ConfigError, match=message):
        load_config(write(tmp_path, kinds))


def test_예전_DB도_그대로_열린다(tmp_path):
    import sqlite3
    config = load_config(ROOT / "config.default.toml", method="marker")
    old = sqlite3.connect(tmp_path / "old.db")
    source = sqlite3.connect(f"file:{ROOT / 'data' / 'simulator.db'}?mode=ro&immutable=1", uri=True)
    source.backup(old)
    before = old.execute("SELECT marker_id, status, floor, slot FROM item").fetchall()
    loans = old.execute("SELECT * FROM loan").fetchall()
    old.close(), source.close()
    store = Store(config, tmp_path / "old.db")
    assert [tuple(store.item(m)[k] for k in ("marker_id", "status", "floor", "slot"))
            for m, *_ in before] == before
    assert len(store.loans()) == len(loans)
    store.close()
