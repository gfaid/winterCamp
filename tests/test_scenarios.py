"""기획서 2.6의 검증 시나리오. 영상 → 인식 → 판정 → DB를 모두 거친다.

가상 이미지에서 마커를 지우거나 옮겨 상황을 만든다. 5초와 15초 설정에서 각각 돈다.
가상 이미지의 결과이므로 실제 카메라의 정확도(N1-01)를 뜻하지 않는다.
"""

import pytest

from shared_shelf.recognition import Recognizer
from shared_shelf.service import ShelfService
from shared_shelf.storage import Store, to_text

KEYBOARD, MOUSE = 13, 8  # 4층 2번, 3층 1번
AT = {KEYBOARD: (886, 271), MOUSE: (744, 482)}
OVER_KEYBOARD = (886, 180)  # 키보드가 있는 4층 2번 칸의 위쪽
HALF = 22
STEP = 0.25


class Shelf:
    """물품을 옮기며 시간을 보내는 가상 선반."""

    def __init__(self, config, image, database):
        self.config, self.original, self.database = config, image, database
        self.recognizer = Recognizer(config)
        self.hold = config.timing.rent_seconds
        self.now = 1_800_000_000.0
        self.moved = {}  # 마커 → 옮긴 화면 위치. None이면 선반에 없음
        self.hand = None  # 가린 영역
        self.start()
        self.wait(self.hold + STEP)

    def start(self):
        self.store = Store(self.config, self.database)
        self.service = ShelfService(self.config, self.store)

    def stop(self):
        self.store.close()

    def wait(self, seconds):
        positions = self.recognizer.recognize(self.image()).positions
        for _ in range(round(seconds / STEP)):
            self.service.process(self.now, positions)
            self.now += STEP

    def image(self):
        image = self.original.copy()
        for marker in self.moved:
            x, y = AT[marker]
            image[y - HALF:y + HALF, x - HALF:x + HALF] = 128
        for marker, target in self.moved.items():
            if target:
                (x, y), (tx, ty) = AT[marker], target
                image[ty - HALF:ty + HALF, tx - HALF:tx + HALF] = (
                    self.original[y - HALF:y + HALF, x - HALF:x + HALF])
        if self.hand:
            left, top, right, bottom = self.hand
            image[top:bottom, left:right] = (120, 150, 200)
        return image

    def stock(self, kind):
        [row] = [r for r in self.store.inventory() if r["kind"] == kind]
        return row["stored"]

    def rent_keyboard(self):
        self.moved[KEYBOARD] = None
        gone = self.now
        self.wait(self.hold + STEP)
        return gone


@pytest.fixture
def shelf(config, shelf_image, tmp_path):
    shelf = Shelf(config, shelf_image, tmp_path / "shelf.db")
    assert [r["stored"] for r in shelf.store.inventory()] == [4, 4, 4, 4]
    assert shelf.store.loans() == []
    yield shelf
    shelf.stop()


def test_키보드_1개를_꺼냄(shelf):
    gone = shelf.rent_keyboard()
    [loan] = shelf.store.loans()
    assert (loan["marker_id"], loan["rented_at"]) == (KEYBOARD, to_text(gone))
    assert loan["returned_at"] is None and not loan["rented_estimated"]
    assert shelf.stock("키보드") == 3


def test_그_키보드를_제자리에_놓음(shelf):
    shelf.rent_keyboard()
    del shelf.moved[KEYBOARD]
    back = shelf.now
    shelf.wait(shelf.hold + STEP)
    [loan] = shelf.store.loans()
    assert loan["returned_at"] == to_text(back)
    assert shelf.stock("키보드") == 4


def test_손으로_선반을_기준_시간보다_짧게_가림(shelf):
    shelf.hand = (690, 420, 1230, 900)  # 1~3층을 가림. 모서리 마커는 보임
    shelf.wait(shelf.hold - STEP)
    shelf.hand = None
    shelf.wait(shelf.hold * 2)
    assert shelf.store.loans() == []
    assert [r["stored"] for r in shelf.store.inventory()] == [4, 4, 4, 4]


def test_대여_중인_키보드를_놓았다가_다시_가져감(shelf):
    shelf.rent_keyboard()
    del shelf.moved[KEYBOARD]
    shelf.wait(shelf.hold - STEP)
    shelf.moved[KEYBOARD] = None
    shelf.wait(shelf.hold * 2)
    [loan] = shelf.store.loans()
    assert loan["returned_at"] is None
    assert shelf.store.item(KEYBOARD)["status"] == "대여"


def put_mouse_in_keyboard_slot(shelf):
    shelf.rent_keyboard()
    shelf.moved[MOUSE] = AT[KEYBOARD]
    shelf.wait(shelf.hold + STEP)


def test_빈_키보드_칸에_마우스를_놓음(shelf):
    put_mouse_in_keyboard_slot(shelf)
    slot = shelf.store.array(4)[1]
    assert (slot["is_exception"], slot["exception_marker_id"]) == (1, MOUSE)
    assert shelf.store.item(MOUSE)["status"] == "예외"
    assert len(shelf.store.loans()) == 1  # 마우스는 대여가 아니라 이동


def test_그_마우스를_제자리로_옮김(shelf):
    put_mouse_in_keyboard_slot(shelf)
    del shelf.moved[MOUSE]
    shelf.wait(shelf.hold + STEP)
    assert not shelf.store.array(4)[1]["is_exception"]
    assert shelf.store.exceptions() == []
    assert shelf.store.item(MOUSE)["status"] == "보관"


def test_가득_찬_키보드_층에_마우스를_놓음(shelf):
    shelf.moved[MOUSE] = OVER_KEYBOARD
    shelf.wait(shelf.hold + STEP)
    # 확정된 구조: 층 노드 4개는 그대로이고 마우스는 배열 5번(예외)에 층 정보와 함께 남는다.
    assert [n["marker_id"] for n in shelf.store.array(4)] == [12, 13, 14, 15]
    [node] = shelf.store.array(5)
    assert (node["marker_id"], node["floor"], node["home_floor"]) == (MOUSE, 4, 3)
    assert node["is_overflow"] == 1
    # 층 기준으로 보면 5번째 물품이다.
    assert shelf.store.floor_items(4) == [12, 13, 14, 15, MOUSE]


def test_시스템을_끈_사이_물품을_꺼낸_뒤_재시작(shelf):
    shelf.stop()
    shelf.moved[KEYBOARD] = None
    shelf.now += 3600
    shelf.start()
    restarted = shelf.now
    shelf.wait(shelf.hold + STEP)
    [loan] = shelf.store.loans()
    assert (loan["marker_id"], loan["rented_at"]) == (KEYBOARD, to_text(restarted))
    assert loan["rented_estimated"] == 1
    assert shelf.stock("키보드") == 3
