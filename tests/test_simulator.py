import cv2
import numpy as np
import pytest

from shared_shelf.judge import EventType
from shared_shelf.recognition import Recognizer
from shared_shelf.shape import ShapeRecognizer
from shared_shelf.simulator.demo import Demo
from shared_shelf.simulator.detector import SceneDetector
from shared_shelf.simulator.scene import Scene
from shared_shelf.simulator.screen import SCALE, SIZE, Screen, buttons
from shared_shelf.simulator.session import Session
from shared_shelf.simulator.video import Video
from shared_shelf.simulator.window import Controller

T = 1_800_000_000.0


class Bench:
    """창 없이 조작 창과 같은 입력을 넣는다."""

    def __init__(self, config, database):
        self.now = T
        self.session = Session(config, database)
        self.controller = Controller(self.session, lambda: self.now)
        self.session.power_on(self.now)
        self.wait(6)

    def wait(self, seconds):
        events = []
        for _ in range(round(seconds * 10)):
            self.now += 0.1
            events += self.session.step(self.now)
        return [(e.type, e.marker_id) for e in events]

    def drag(self, marker_id, target):
        start = [round(v * SCALE) for v in self.session.scene.marker_of(marker_id)]
        self.controller.press(*start)
        self.controller.drag(*(round(v * SCALE) for v in target))
        self.controller.release()

    def click(self, key):
        left, top, *_ = next(b.box for b in buttons() if b.key == key)
        self.controller.press(left + 5, top + 5)


@pytest.fixture
def bench(test_config, tmp_path):
    bench = Bench(test_config, tmp_path / "simulator.db")
    yield bench
    bench.session.power_off(bench.now)


def test_시연의_시나리오가_모두_통과한다(config, tmp_path):
    results = Demo(config, tmp_path / "demo.db", start=T).run()
    assert [name for name, passed in results if not passed] == []
    assert len(results) == 10


def test_형태_방식에서도_시연의_시나리오가_모두_통과한다(shape_config, tmp_path):
    results = Demo(shape_config, tmp_path / "demo.db", start=T).run()
    assert [name for name, passed in results if not passed] == []


def test_모의_탐지는_정답과_같고_가려진_물품은_빠진다(shape_config, expected_positions):
    scene = Scene(shape_config, shape_config.simulator_image)
    recognizer = ShapeRecognizer(shape_config, SceneDetector(shape_config, scene))
    kinds = {m: k.name for k in shape_config.kinds for m in k.marker_ids}
    seen = sorted((s.kind, s.position) for s in recognizer.recognize(scene.picture()).positions)
    assert seen == sorted((kinds[m], p) for m, p in expected_positions.items())
    scene.hand = (960.0, 485.0)
    left = recognizer.recognize(scene.picture()).positions
    assert 0 < sum(s.kind == "마우스" for s in left) < 4


def test_물품을_떼어_다시_그려도_모두_제자리로_읽힌다(test_config, expected_positions):
    scene = Scene(test_config, test_config.simulator_image)
    recognizer = Recognizer(test_config)
    assert recognizer.recognize(scene.picture()).positions == expected_positions
    for marker_id in list(scene.sprites):
        scene.move_marker_to(marker_id, 300, 500)
    assert recognizer.recognize(scene.picture()).positions == {}


def test_끌어서_선반_밖에_두면_대여_되돌리면_반납(bench):
    home = bench.session.scene.marker_of(13)
    bench.drag(13, (1500, 500))
    assert bench.wait(6) == [(EventType.RENTED, 13)]
    bench.drag(13, home)
    assert bench.wait(6) == [(EventType.RETURNED, 13)]


def test_버튼으로_가리고_끊어도_대여로_기록하지_않는다(bench):
    for key in ("2", "3"):
        bench.click(key)
        assert bench.wait(8) == []
        bench.click(key)
        assert bench.wait(1) == []
    assert bench.session.store.loans() == []


def test_손은_마우스를_따라_움직이며_물품을_가린다(bench):
    bench.click("1")
    bench.controller.drag(round(1000 * SCALE), round(600 * SCALE))
    bench.wait(1)
    assert {5, 6} <= set(bench.session.pending())
    bench.click("1")
    assert bench.wait(1) == [] and not bench.session.pending()


def test_껐다_켜면_DB의_상태에서_이어진다(bench):
    bench.click("4")
    assert not bench.session.powered and bench.wait(1) == []
    bench.drag(13, (1500, 500))
    bench.click("4")
    assert bench.wait(6) == [(EventType.RENTED, 13)]
    assert bench.session.store.loans()[0]["rented_estimated"] == 1


def test_형태_방식의_화면을_그린다(shape_config, tmp_path):
    bench = Bench(shape_config, tmp_path / "simulator.db")
    bench.drag(13, (1500, 500))
    bench.wait(shape_config.timing.rent_seconds + 11)
    bench.drag(13, (886, 271))
    bench.wait(1)
    assert Screen(bench.session).draw().shape == (SIZE[1], SIZE[0], 3)
    bench.session.power_off(bench.now)


def test_화면과_영상을_만든다(bench, tmp_path):
    frame = Screen(bench.session).draw()
    assert frame.shape == (SIZE[1], SIZE[0], 3)
    video = Video(tmp_path / "v.mp4", 20, SIZE)
    for _ in range(20):
        video.write(frame)
    video.close()
    reader = cv2.VideoCapture(str(tmp_path / "v.mp4"))
    ok, first = reader.read()
    reader.release()
    assert ok and np.abs(first.astype(int) - frame).mean() < 6


def test_실제_기록의_DB는_건드리지_않는다(test_config):
    assert test_config.simulator_database != test_config.database
