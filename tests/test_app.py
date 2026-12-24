import struct
import time

import cv2
import numpy as np
import pytest

from shared_shelf.accuracy import FrameAccuracy
from shared_shelf.app import format_status, main, measure, run
from shared_shelf.camera import Camera
from shared_shelf.markers import make_sheets, write_sheets
from shared_shelf.recognition import Recognition, Recognizer
from shared_shelf.service import ShelfService
from shared_shelf.storage import Store
from tests.conftest import ROOT


class FakeCamera:
    """clock을 frame 간격만큼 넘기며 정해진 화면을 돌려준다."""

    def __init__(self, script, step=0.1):
        self.script, self.step, self.now, self.i = script, step, 1_800_000_000.0, 0

    def read(self):
        frame = self.script[self.i]
        self.i += 1
        self.now += self.step
        return frame

    def more(self):
        return self.i < len(self.script)


def test_카메라가_끊기면_대여로_기록하지_않고_이어지면_계속_판정한다(test_config, tmp_path, shelf_image):
    store = Store(test_config, tmp_path / "shelf.db")
    camera = FakeCamera([shelf_image] * 60 + [None] * 200 + [np.zeros_like(shelf_image)] * 200
                        + [shelf_image] * 20)
    run(test_config, camera, ShelfService(test_config, store), clock=lambda: camera.now,
        sleep=lambda s: None, keep_going=camera.more)
    assert [r["stored"] for r in store.inventory()] == [4, 4, 4, 4]
    assert store.loans() == []
    text = format_status(test_config, store)
    assert "키보드: 전체 4, 보관 4, 대여 0, 예외 0" in text
    store.close()


def test_인식부터_DB_반영까지_3초_안(test_config, tmp_path, shelf_image):
    """이 컴퓨터에서 물품 16개가 한꺼번에 확정되는 프레임의 실제 처리 시간."""
    store = Store(test_config, tmp_path / "shelf.db")
    service, recognizer = ShelfService(test_config, store), Recognizer(test_config)
    positions = recognizer.recognize(shelf_image).positions
    for i in range(5):
        service.process(1_800_000_000.0 + i, positions)
    started = time.perf_counter()
    events = service.process(1_800_000_005.0, recognizer.recognize(shelf_image).positions)
    elapsed = time.perf_counter() - started
    assert len(events) == 16 and store.inventory()[0]["stored"] == 4
    assert elapsed < 3
    store.close()


def test_카메라는_끊기면_간격을_두고_다시_연결한다(test_config):
    now, opened = [0.0], []

    class Capture:
        def __init__(self, index):
            opened.append(now[0])
            self.reads = 0

        def isOpened(self):
            return len(opened) != 2  # 두 번째 연결은 실패

        def read(self):
            self.reads += 1
            return (self.reads == 1, "프레임" if self.reads == 1 else None)

        def set(self, *_): pass
        def get(self, _): return 0
        def release(self): pass

    camera = Camera(test_config.camera, Capture, lambda: now[0])
    assert camera.read() == "프레임"
    assert camera.read() is None
    assert camera.read() is None and len(opened) == 1
    now[0] = 2.0
    assert camera.read() is None and len(opened) == 2
    now[0] = 4.0
    assert camera.read() == "프레임"


def test_정확도는_프레임_기준이다(test_config, expected_positions):
    accuracy = FrameAccuracy(test_config.home_floors)
    one_missing = {m: p for m, p in expected_positions.items() if m != 5}
    wrong_floor = expected_positions | {7: (3, 4)}
    for positions in [expected_positions] * 6 + [one_missing, wrong_floor, None, None]:
        accuracy.add(Recognition(positions))
    assert (accuracy.ratio, accuracy.no_corners) == (0.6, 2)
    assert accuracy.failures == {5: 1, 7: 1}


def test_정확도_측정은_카메라가_없으면_멈춘다(test_config):
    with pytest.raises(RuntimeError):
        measure(test_config, FakeCamera([None] * 100), 10, sleep=lambda s: None)


def test_인쇄용_마커를_다시_읽으면_ID와_크기가_맞다(test_config, tmp_path):
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    sizes = {m: k.marker_size_mm for k in test_config.kinds for m in k.marker_ids}
    sizes |= dict.fromkeys(test_config.markers.corners, test_config.markers.corner_size_mm)
    seen = []
    for page in make_sheets(test_config, copies=2):
        corners, ids, _ = detector.detectMarkers(page)
        for marker_id, outline in zip(ids.ravel().tolist(), corners):
            seen.append(marker_id)
            side = np.linalg.norm(outline[0][0] - outline[0][1]) * 25.4 / 300
            assert side == pytest.approx(sizes[marker_id], abs=0.3)
    assert sorted(seen) == sorted(list(range(16)) * 2 + [40, 41, 42, 43])
    data = write_sheets(test_config, tmp_path)[0].read_bytes()
    at = data.index(b"pHYs") + 4
    assert struct.unpack(">IIB", data[at:at + 9]) == (11811, 11811, 1)
    assert cv2.imdecode(np.frombuffer(data, np.uint8), 0) is not None


def test_명령줄(tmp_path, capsys):
    config = tmp_path / "config.toml"
    config.write_text((ROOT / "config.default.toml").read_text("utf-8"), "utf-8")
    assert main(["--config", str(config), "status"]) == 1
    assert main(["--config", str(config), "markers", "--output", str(tmp_path / "m")]) == 0
    assert main(["--config", str(tmp_path / "없음.toml"), "status"]) == 2
