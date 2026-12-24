import sqlite3

import pytest

from shared_shelf.config import load_config
from shared_shelf.judge import Event, EventType
from shared_shelf.service import ShelfService
from shared_shelf.storage import Store, to_text
from tests.conftest import ROOT

T = 1_800_000_000.0


@pytest.fixture
def store(test_config, tmp_path, expected_positions):
    store = Store(test_config, tmp_path / "shelf.db")
    store.apply([Event(EventType.REGISTERED, m, T, p) for m, p in expected_positions.items()])
    yield store
    store.close()


def rent(marker_id, at):
    return Event(EventType.RENTED, marker_id, T + at)


def give_back(marker_id, at, position):
    return Event(EventType.RETURNED, marker_id, T + at, position)


def move(marker_id, at, position):
    return Event(EventType.MOVED, marker_id, T + at, position)


def nodes(store, floor):
    return [n["marker_id"] for n in store.array(floor)]


def stock(store, kind):
    [row] = [r for r in store.inventory() if r["kind"] == kind]
    return row["total"], row["stored"], row["rented"], row["misplaced"]


def test_배열은_층_4개와_예외_1개이고_층마다_노드가_4개다(store):
    assert [nodes(store, f) for f in (1, 2, 3, 4)] == [
        [0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15],
    ]
    assert store.exceptions() == []
    with pytest.raises(IndexError):
        store.array(6)


def test_꺼내도_층의_노드는_4개다(store):
    store.apply([rent(13, 1)])
    assert nodes(store, 4) == [12, None, 14, 15]
    assert stock(store, "키보드") == (4, 3, 1, 0)


def test_같은_종류끼리_자리가_바뀌면_예외_없이_노드만_재조정한다(store):
    store.apply([move(12, 1, (4, 2))])  # 두 물품을 차례로 옮기는 도중
    assert sorted(nodes(store, 4)) == [12, 13, 14, 15]
    store.apply([move(13, 2, (4, 1))])
    assert nodes(store, 4) == [13, 12, 14, 15]
    assert store.exceptions() == []
    assert store.item(12)["status"] == "보관" and store.item(12)["slot"] == 2


def test_반납_자리가_바뀌어도_같은_종류면_정상이다(store):
    store.apply([rent(12, 1), rent(15, 1)])
    store.apply([give_back(12, 9, (4, 4)), give_back(15, 9, (4, 1))])
    assert nodes(store, 4) == [15, 13, 14, 12]
    assert stock(store, "키보드") == (4, 4, 0, 0)


def test_빈_칸의_다른_종류는_칸을_예외로_만들고_지정은_유지한다(store):
    store.apply([rent(13, 1), move(8, 2, (4, 2))])
    slot = store.array(4)[1]
    assert (slot["is_exception"], slot["exception_marker_id"], slot["marker_id"]) == (1, 8, None)
    assert slot["kind_id"] == store.array(4)[0]["kind_id"]
    [node] = store.exceptions()
    assert (node["marker_id"], node["floor"], node["seen_slot"], node["home_floor"]) == (8, 4, 2, 3)
    assert node["is_overflow"] == 0
    assert store.item(8)["status"] == "예외" and store.item(8)["slot"] == 2
    assert stock(store, "마우스") == (4, 4, 0, 1)


def test_초과_반납은_층_노드가_아니라_예외_배열에_들어간다(store):
    store.apply([move(8, 1, (4, 2))])
    assert nodes(store, 4) == [12, 13, 14, 15]
    assert not any(n["is_exception"] for n in store.array(4))
    [node] = store.exceptions()
    assert (node["marker_id"], node["floor"], node["is_overflow"]) == (8, 4, 1)
    assert store.item(8)["slot"] is None
    assert store.floor_items(4) == [12, 13, 14, 15, 8]


def test_예외가_여럿일_때_하나만_정리해도_나머지를_구분한다(store):
    store.apply([move(8, 1, (4, 2)), move(0, 2, (2, 3)), move(9, 3, (4, 2))])
    before = {n["marker_id"]: n for n in store.exceptions()}
    assert list(before) == [8, 0, 9]
    store.apply([move(0, 4, (1, 1))])  # 가운데 노드만 정리
    after = store.exceptions()
    assert [(n["marker_id"], n["floor"], n["home_floor"]) for n in after] == [(8, 4, 3), (9, 4, 3)]
    assert [n["id"] for n in after] == [before[8]["id"], before[9]["id"]]
    assert nodes(store, 1) == [0, 1, 2, 3]
    store.apply([move(8, 5, (3, 1)), move(9, 6, (3, 2))])
    assert store.exceptions() == []


def test_초과_물품이_있던_칸이_비면_그_칸이_예외가_된다(store):
    store.apply([move(8, 1, (4, 2))])
    store.apply([rent(13, 2)])
    assert store.array(4)[1]["exception_marker_id"] == 8
    assert store.exceptions()[0]["is_overflow"] == 0


def test_예외_물품을_다시_꺼내면_예외가_풀리고_대여가_된다(store):
    store.apply([rent(13, 1), move(8, 2, (4, 2))])
    store.apply([rent(8, 3)])
    assert store.exceptions() == [] and not store.array(4)[1]["is_exception"]
    assert stock(store, "마우스") == (4, 3, 1, 0)


def test_대여와_반납_시각을_기록한다(store):
    store.apply([rent(12, 10)])
    store.apply([give_back(12, 70, (4, 1))])
    [loan] = store.loans(12)
    assert (loan["rented_at"], loan["returned_at"]) == (to_text(T + 10), to_text(T + 70))


def test_다시_열어도_상태와_예외_노드가_그대로다(test_config, tmp_path, store):
    store.apply([rent(12, 1), move(8, 2, (4, 2))])
    exceptions = store.exceptions()
    again = Store(test_config, tmp_path / "shelf.db")
    assert again.saved_state() == store.saved_state()
    assert again.exceptions() == exceptions
    assert len(again.loans()) == 1
    again.close()


def test_일부가_실패하면_전체를_되돌린다(store):
    with pytest.raises(sqlite3.IntegrityError):
        store.apply([rent(12, 1), rent(12, 2)])
    assert store.loans() == [] and store.item(12)["status"] == "보관"


def test_DB가_잠겨_있으면_사건을_버리지_않고_다시_반영한다(test_config, tmp_path, store):
    service = ShelfService(test_config, store)
    positions, _ = store.saved_state()
    service.process(T, positions)
    del positions[12]
    other = sqlite3.connect(tmp_path / "shelf.db", isolation_level=None)
    other.execute("BEGIN IMMEDIATE")
    events = []
    for i in range(1, 7):
        events += service.process(T + i, positions)
        if events:
            break
    assert len(events) == 1 and store.loans() == []
    other.execute("ROLLBACK")
    other.close()
    service.process(T + 8, None)
    assert [x["marker_id"] for x in store.loans()] == [12]


def test_선반_크기와_물품을_설정만으로_바꿀_수_있다(tmp_path):
    text = (ROOT / "config.default.toml").read_text("utf-8")
    text = text.replace("floors = 4", "floors = 2").replace("slots = 4", "slots = 5")
    head, *kinds = text.split("[[kinds]]")
    tail = "[camera]" + kinds[-1].split("[camera]")[1]
    kinds[1] = kinds[1].replace("[4, 5, 6, 7]", "[4, 5, 6, 7, 20]").replace("count = 4", "count = 5")
    (tmp_path / "config.toml").write_text(
        head + "[[kinds]]" + kinds[0] + "[[kinds]]" + kinds[1] + tail, "utf-8")
    store = Store(load_config(tmp_path / "config.toml"))
    assert [len(store.array(i)) for i in (1, 2, 3)] == [5, 5, 0]
    assert [r["total"] for r in store.inventory()] == [4, 5]
    store.close()


def test_대여_중인_물품을_설정에서_뺐다가_되돌려도_대여가_이어진다(test_config, tmp_path, store):
    from dataclasses import replace

    store.apply([rent(12, 1)])
    kinds = tuple(replace(k, marker_ids=tuple(m for m in k.marker_ids if m != 12))
                  for k in test_config.kinds)
    Store(replace(test_config, kinds=kinds), tmp_path / "shelf.db").close()
    again = Store(test_config, tmp_path / "shelf.db")
    assert again.saved_state()[1] == [12]
    again.apply([give_back(12, 9, (4, 1))])
    assert again.loans(12)[0]["returned_at"] == to_text(T + 9)
    again.close()


def raw_links(path, table):
    """Store를 거치지 않고 DB 파일에서 (노드, 물품, 다음 노드)를 읽는다."""
    db = sqlite3.connect(path)
    where = "WHERE floor = 4" if table == "shelf_node" else ""
    rows = db.execute(f"SELECT id, marker_id, next_id FROM {table} {where} ORDER BY id").fetchall()
    db.close()
    return rows


def test_층의_노드가_비어도_저장된_링크는_끊기지_않는다(store, tmp_path):
    path = tmp_path / "shelf.db"
    store.apply([rent(13, 1)])  # 가운데
    assert raw_links(path, "shelf_node") == [(13, 12, 14), (14, None, 15), (15, 14, 16), (16, 15, None)]
    store.apply([rent(12, 2), rent(15, 2)])  # 처음과 끝
    assert raw_links(path, "shelf_node") == [
        (13, None, 14), (14, None, 15), (15, 14, 16), (16, None, None)]
    assert nodes(store, 4) == [None, None, 14, None]


def test_예외_노드가_빠지면_저장된_링크가_앞뒤로_다시_이어진다(store, tmp_path):
    path = tmp_path / "shelf.db"
    for at, (marker, place) in enumerate([(8, (4, 2)), (0, (2, 3)), (9, (4, 3))], 1):
        store.apply([move(marker, at, place)])
    first, middle, last = (row[0] for row in raw_links(path, "exception_node"))
    assert raw_links(path, "exception_node") == [
        (first, 8, middle), (middle, 0, last), (last, 9, None)]
    store.apply([move(0, 4, (1, 1))])  # 가운데 제거
    assert raw_links(path, "exception_node") == [(first, 8, last), (last, 9, None)]
    store.apply([move(8, 5, (3, 1))])  # 처음 제거
    assert raw_links(path, "exception_node") == [(last, 9, None)]
    assert [n["marker_id"] for n in store.exceptions()] == [9]  # head도 옮겨졌다
