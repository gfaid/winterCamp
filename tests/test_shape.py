"""형태 방식: 탐지 결과 → 층·칸 → 번호 배정 → 판정 → DB.

탐지 결과는 정답으로 만든 가짜다. 학습한 모델의 정확도(N1-01)를 뜻하지 않는다.
"""

import numpy as np
import pytest

from shared_shelf.accuracy import create_accuracy
from shared_shelf.app import format_accuracy, format_status, main, run
from shared_shelf.capture import capture
from shared_shelf.recognition import ShelfReader
from shared_shelf.service import create_service
from shared_shelf.shape import (
    Detection, OnnxDetector, ShapeRecognition, ShapeRecognizer, Sighting, crop_shelf,
)
from shared_shelf.storage import Store, to_text
from tests.conftest import ROOT
from tests.test_app import FakeCamera

STEP = 0.25
CALC, BOARD, MOUSE, KEYBOARD = "전자계산기", "책받침", "마우스", "키보드"
FULL = [(kind, (floor, slot)) for floor, kind in enumerate((CALC, BOARD, MOUSE, KEYBOARD), 1)
        for slot in range(1, 5)]


class Shelf:
    """놓인 물품을 (종류, 칸)의 목록으로 다룬다. 개체는 알 수 없다."""

    def __init__(self, config, database):
        self.config, self.database = config, database
        self.hold = config.timing.rent_seconds
        self.now, self.items = 1_800_000_000.0, list(FULL)
        self.start()
        self.wait(self.hold + STEP)

    def start(self):
        self.store = Store(self.config, self.database)
        self.service = create_service(self.config, self.store)

    def wait(self, seconds, hidden=()):
        for _ in range(round(seconds / STEP)):
            self.service.process(self.now, tuple(
                Sighting(kind, place) for kind, place in self.items if place not in hidden))
            self.now += STEP

    def take(self, kind, place):
        self.items.remove((kind, place))
        return self.now

    def put(self, kind, place):
        self.items.append((kind, place))
        return self.now

    def settle(self):
        self.wait(self.hold + STEP)

    def stock(self, kind):
        [row] = [r for r in self.store.inventory() if r["kind"] == kind]
        return row["stored"], row["rented"]

    def loans(self):
        return [(x["rented_at"], x["returned_at"]) for x in self.store.loans()]


@pytest.fixture
def shelf(shape_config, tmp_path):
    shelf = Shelf(shape_config, tmp_path / "shelf.db")
    assert [r["stored"] for r in shelf.store.inventory()] == [4, 4, 4, 4]
    assert shelf.loans() == []
    yield shelf
    shelf.store.close()


# 종류별 수량 -------------------------------------------------------------

def test_꺼내면_종류의_수량이_줄고_돌려놓으면_늘어난다(shelf):
    gone = shelf.take(KEYBOARD, (4, 2))
    shelf.settle()
    assert shelf.stock(KEYBOARD) == (3, 1)
    back = shelf.put(KEYBOARD, (4, 2))
    shelf.settle()
    assert shelf.stock(KEYBOARD) == (4, 0)
    assert shelf.loans() == [(to_text(gone), to_text(back))]


def test_다른_칸에_돌려놓아도_반납이다(shelf):
    shelf.take(KEYBOARD, (4, 2))
    shelf.take(KEYBOARD, (4, 3))
    shelf.settle()
    assert shelf.stock(KEYBOARD) == (2, 2)
    shelf.put(KEYBOARD, (4, 3))
    shelf.settle()
    assert shelf.stock(KEYBOARD) == (3, 1)
    assert [n["marker_id"] is None for n in shelf.store.array(4)] == [False, True, False, False]


def test_여럿이_나가면_먼저_나간_기록부터_닫는다(shelf):
    # 번호가 큰 것이 먼저 나가도 순서는 나간 시각을 따른다. 다시 시작한 뒤에도 같다.
    first = shelf.take(MOUSE, (3, 4))
    shelf.settle()
    second = shelf.take(MOUSE, (3, 1))
    shelf.settle()
    shelf.store.close()
    shelf.start()
    back = shelf.put(MOUSE, (3, 2))  # 이미 있는 칸에 겹쳐 놓아도 된다
    shelf.settle()
    assert shelf.stock(MOUSE) == (3, 1)
    assert shelf.loans() == [(to_text(first), to_text(back)), (to_text(second), None)]


def test_기준_시간보다_짧게_가리거나_놓으면_바뀌지_않는다(shelf):
    shelf.wait(shelf.hold - STEP, hidden=[(1, 1), (1, 2), (3, 3)])
    shelf.settle()
    assert shelf.loans() == []
    shelf.take(MOUSE, (3, 3))
    shelf.settle()
    shelf.put(MOUSE, (3, 3))
    shelf.wait(shelf.hold - STEP)
    shelf.take(MOUSE, (3, 3))
    shelf.settle()
    assert shelf.stock(MOUSE) == (3, 1) and shelf.loans()[0][1] is None


def test_같은_층에서_자리를_옮기면_대여가_아니다(shelf):
    shelf.take(CALC, (1, 1))
    shelf.settle()
    shelf.take(CALC, (1, 4))
    shelf.put(CALC, (1, 1))
    shelf.settle()
    assert shelf.stock(CALC) == (3, 1) and len(shelf.loans()) == 1


def test_가려진_사이에_다른_것이_반납돼도_결국_수량이_맞다(shelf):
    shelf.take(KEYBOARD, (4, 4))
    shelf.settle()
    shelf.put(KEYBOARD, (4, 4))
    shelf.wait(shelf.hold - STEP, hidden=[(4, 1)])
    shelf.settle()
    shelf.settle()
    assert shelf.stock(KEYBOARD) == (4, 0)


def test_오배치와_초과를_예외로_저장하고_제자리로_옮기면_푼다(shelf):
    shelf.take(MOUSE, (3, 1))
    shelf.put(MOUSE, (4, 2))
    shelf.wait(2)
    [node] = shelf.store.exceptions()
    assert (node["floor"], node["home_floor"], node["is_overflow"]) == (4, 3, 1)
    assert shelf.stock(MOUSE) == (4, 0) and shelf.stock(KEYBOARD) == (4, 0)
    shelf.take(MOUSE, (4, 2))
    shelf.put(MOUSE, (3, 1))
    shelf.wait(2)
    assert shelf.store.exceptions() == [] and shelf.loans() == []


def test_보유_수량보다_많이_보이면_무시하고_알린다(shelf, caplog):
    shelf.put(MOUSE, (3, 2))
    shelf.settle()
    assert shelf.stock(MOUSE) == (4, 0)
    assert caplog.text.count("보유 수량보다 많이") == 1


def test_끈_사이_꺼낸_물품은_추정_시각으로_기록한다(shelf):
    shelf.store.close()
    shelf.take(BOARD, (2, 3))
    shelf.now += 3600
    shelf.start()
    shelf.settle()
    [loan] = shelf.store.loans()
    assert loan["rented_estimated"] == 1 and shelf.stock(BOARD) == (3, 1)


def test_현황에는_개체_번호를_보여주지_않는다(shelf):
    shelf.take(KEYBOARD, (4, 2))
    shelf.settle()
    text = format_status(shelf.config, shelf.store)
    assert "키보드: 전체 4, 보관 3, 대여 1" in text and "#" not in text


# 인식 --------------------------------------------------------------------

class FixedDetector:
    def __init__(self, detections):
        self.detections = detections

    def detect(self, image, region):
        return self.detections


def test_모서리_마커가_없으면_판정하지_않는다(shape_config, shelf_image):
    hidden = shelf_image.copy()
    hidden[285:335, 623:673] = 128
    result = ShapeRecognizer(shape_config, FixedDetector([])).recognize(hidden)
    assert result.positions is None and result.missing_corners == (40,)


def test_선반_밖의_탐지와_모르는_종류는_버린다(shape_config, shelf_image):
    detector = FixedDetector([
        Detection("mouse", 0.9, (720, 440, 770, 520)),
        Detection("mouse", 0.9, (100, 440, 150, 520)),
        Detection("cup", 0.9, (860, 440, 910, 520)),
    ])
    result = ShapeRecognizer(shape_config, detector).recognize(shelf_image)
    assert result.positions == (Sighting(MOUSE, (3, 1)),)


def test_자른_선반에는_맨_위층_물품까지_들어온다(shape_config, shelf_image):
    crop = crop_shelf(ShelfReader(shape_config), shelf_image)
    # 키보드의 위(84)부터 아래 모서리 마커(998)까지, 원래 크기 그대로
    assert crop.shape[0] >= 998 - 84 and 600 < crop.shape[1] < 800
    assert crop_shelf(ShelfReader(shape_config), np.zeros_like(shelf_image)) is None


class FakeNet:
    """원래 화면의 상자들을 모델 출력 형식으로 돌려준다."""

    def __init__(self, rows):
        self.rows, self.input = np.array(rows, np.float32), None

    def setInput(self, blob):
        self.input = blob

    def forward(self):
        return self.rows.T[None]


def test_모델_출력을_원래_화면_좌표로_되돌린다(shape_config):
    # 480x960 영역을 960으로: 배율 1, 좌우 여백 240
    net = FakeNet([
        [290, 100, 40, 60, 0, 0, 0.9, 0],
        [292, 101, 40, 60, 0, 0.6, 0, 0],  # 같은 물품이 다른 종류로 겹쳐 잡힘
        [500, 700, 80, 90, 0.8, 0, 0, 0],
        [600, 200, 80, 90, 0, 0, 0, 0.3],  # 기준 미달
    ])
    found = OnnxDetector(shape_config.shape, net).detect(
        np.zeros((1080, 1920, 3), np.uint8), (600, 50, 1080, 1010))
    assert net.input.shape == (1, 3, 960, 960)
    assert [d.label for d in found] == ["mouse", "calculator"]
    assert found[0].box == pytest.approx((630, 120, 670, 180))


def test_클래스_수가_다른_모델은_거부한다(shape_config):
    with pytest.raises(ValueError, match="labels"):
        OnnxDetector(shape_config.shape, FakeNet([[1, 1, 1, 1, 0.9]])).detect(
            np.zeros((100, 100, 3), np.uint8), (0, 0, 100, 100))


def test_카메라부터_DB까지_형태_방식으로_잇는다(shape_config, tmp_path, shelf_image):
    store = Store(shape_config, tmp_path / "shelf.db")
    recognizer = ShapeRecognizer(shape_config, FixedDetector(
        [Detection("mouse", 0.9, (720, 440, 770, 520))]))
    camera = FakeCamera([shelf_image] * 60, step=0.5)
    run(shape_config, camera, create_service(shape_config, store), clock=lambda: camera.now,
        sleep=lambda s: None, keep_going=camera.more, recognizer=recognizer)
    assert store.inventory()[2]["stored"] == 1
    store.close()


# 정확도와 촬영 -------------------------------------------------------------

def test_정확도는_종류와_층별_개수가_모두_맞아야_한다(shape_config):
    accuracy = create_accuracy(shape_config)
    full = [Sighting(k, p) for k, p in FULL]
    for seen in (full, full[1:], full + [Sighting(MOUSE, (3, 1))]):
        accuracy.add(ShapeRecognition(tuple(seen)))
    accuracy.add(ShapeRecognition(None, (40,)))
    assert (accuracy.ratio, accuracy.no_corners) == (0.25, 1)
    assert accuracy.failures == {CALC: 1, MOUSE: 1}
    assert "  마우스: 1프레임 실패" in format_accuracy(accuracy, 0.95)


def test_촬영은_모서리가_보일_때만_선반_부분을_저장한다(shape_config, shelf_image, tmp_path):
    camera = FakeCamera([shelf_image, np.zeros_like(shelf_image), None] * 10, step=1.0)
    reader = ShelfReader(shape_config)
    saved = capture(reader, camera, tmp_path, "day1", 3, 2.0,
                    clock=lambda: camera.now, sleep=lambda s: None)
    assert [p.name for p in saved] == ["day1_0001.jpg", "day1_0002.jpg", "day1_0003.jpg"]
    with pytest.raises(ValueError, match="이미"):
        capture(reader, camera, tmp_path, "day1", 1, 2.0)
    with pytest.raises(ValueError, match="영문"):
        capture(reader, camera, tmp_path, "../밖", 1, 2.0)


def test_모델이_없으면_카메라를_열기_전에_알린다(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("shared_shelf.app.Camera", lambda *_: pytest.fail("카메라를 열었다"))
    config = tmp_path / "config.toml"
    config.write_text((ROOT / "config.default.toml").read_text("utf-8"), "utf-8")
    assert main(["--config", str(config), "run"]) == 1
    assert "--method marker" in capsys.readouterr().err
    assert not (tmp_path / "data").exists()
