"""기획서 2.6의 시나리오를 차례로 시연한다. 통과 여부는 DB 값을 읽어 정한다."""

import time
from collections.abc import Callable
from pathlib import Path

from ..config import Config
from ..storage import to_text
from .screen import SIZE, Overlay, Screen
from .session import Session
from .video import Video

KEYBOARD, MOUSE, CALCULATOR = 13, 8, 0
OUTSIDE = {KEYBOARD: (1500, 520), MOUSE: (1420, 600)}
FPS = 20


class Demo:
    def __init__(self, config: Config, database: Path, emit: Callable | None = None,
                 start: float | None = None):
        """emit은 화면을 받는 함수다. 시간은 가상으로 흐르므로 실제로 기다리지 않는다."""
        self.config, self.emit = config, emit
        self.session = Session(config, database)
        self.screen = Screen(self.session) if emit else None
        self.hold = config.timing.rent_seconds
        self.now = time.time() if start is None else start
        self._tick = 0
        self._judge_every = max(1, round(FPS / config.camera.frames_per_second))
        self.scenarios = [
            ("키보드 1개를 꺼냄", self.take_out),
            ("키보드를 제자리에 놓음", self.put_back),
            ("손으로 짧게 가림", self.cover_briefly),
            ("놓았다가 기준 시간 전에 가져감", self.touch_and_go),
            ("빈 키보드 칸에 마우스를 놓음", self.wrong_slot),
            ("마우스를 제자리로 옮김", self.right_slot),
            ("가득 찬 키보드 층에 마우스", self.overflow),
            ("예외 2개 중 1개만 정리", self.sort_one),
            ("카메라 끊김과 모서리 가림", self.blind),
            ("끈 사이 꺼낸 뒤 재시작", self.restart),
        ]
        self.overlay = Overlay(checks=[(name, None) for name, _ in self.scenarios])

    def run(self) -> list[tuple[str, bool]]:
        self.session.power_on(self.now)
        self.say("시작", "비어 있는 DB에 선반의 물품 16개를 처음 등록합니다")
        self.wait(self.hold + 1)
        for i, (name, scenario) in enumerate(self.scenarios):
            self.overlay.current = i
            self.overlay.title = f"{i + 1}. {name}"
            passed = bool(scenario())
            self.overlay.checks[i] = (name, passed)
            self.overlay.caption += "  → 통과" if passed else "  → 실패"
            self.wait(1.8)
        self.overlay.current = -1
        passed = sum(ok for _, ok in self.overlay.checks)
        self.say(f"시나리오 {passed}/{len(self.scenarios)} 통과",
                 "가상 이미지의 결과입니다. 실제 카메라의 정확도(N1-01)는 실물로 확인해야 합니다")
        self.wait(3)
        self.session.power_off(self.now)
        return list(self.overlay.checks)

    # 진행 ---------------------------------------------------------------

    def say(self, title: str, caption: str) -> None:
        self.overlay.title, self.overlay.caption = title, caption

    def caption(self, text: str) -> None:
        self.overlay.caption = text

    def wait(self, seconds: float) -> None:
        for _ in range(round(seconds * FPS)):
            self._advance()

    def _advance(self) -> None:
        self.now += 1 / FPS
        if self._tick % self._judge_every == 0:
            self.session.step(self.now)
        self._tick += 1
        if self.emit:
            self.emit(self.screen.draw(self.overlay))

    def move(self, marker_id: int, target: tuple[float, float], seconds: float = 0.8) -> None:
        scene = self.session.scene
        scene.raise_item(marker_id)
        (x0, y0), (x1, y1) = scene.marker_of(marker_id), target
        steps = round(seconds * FPS)
        for i in range(1, steps + 1):
            t = i / steps
            t = t * t * (3 - 2 * t)
            scene.move_marker_to(marker_id, x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)
            self._advance()

    def home(self, marker_id: int) -> tuple[float, float]:
        sprite = self.session.scene.sprites[marker_id]
        return sprite.home[0] + sprite.marker[0], sprite.home[1] + sprite.marker[1]

    def stock(self, kind: str, column: str = "stored") -> int:
        return next(r[column] for r in self.session.store.inventory() if r["kind"] == kind)

    def status(self, marker_id: int) -> str:
        return self.session.store.item(marker_id)["status"]

    # 시나리오: 화면을 움직인 뒤 DB 값이 기대와 같은지 돌려준다 -----------------------

    def take_out(self) -> bool:
        self.caption("키보드#13을 선반 밖으로 꺼냅니다")
        left = self.now
        self.move(KEYBOARD, OUTSIDE[KEYBOARD])
        arrived = self.now
        self.caption(f"물품이 {self.hold:g}초 동안 안 보이면 대여로 판정합니다")
        self.wait(self.hold + 0.3)
        self.caption("보관 4개 → 3개. 대여 시각은 물품이 사라진 시각입니다")
        [loan] = self.session.store.loans()
        return (loan["marker_id"] == KEYBOARD and loan["returned_at"] is None
                and to_text(left) <= loan["rented_at"] <= to_text(arrived)
                and self.stock("키보드") == 3)

    def put_back(self) -> bool:
        self.caption("같은 키보드를 원래 칸에 놓습니다")
        left = self.now
        self.move(KEYBOARD, self.home(KEYBOARD))
        arrived = self.now
        self.caption(f"물품이 {self.hold:g}초 동안 유지되면 반납으로 판정합니다")
        self.wait(self.hold + 0.3)
        self.caption("보관 3개 → 4개. 반납 시각은 물품이 다시 보인 시각입니다")
        [loan] = self.session.store.loans()
        return (loan["returned_at"] is not None
                and to_text(left) <= loan["returned_at"] <= to_text(arrived + 0.2)
                and self.stock("키보드") == 4)

    def cover_briefly(self) -> bool:
        scene, before = self.session.scene, len(self.session.store.loans())
        self.caption(f"{self.hold:g}초보다 짧게 가립니다. 대기 시간은 가림이 풀리면 처음으로 돌아갑니다")
        for x in range(2100, 960, -90):
            scene.hand = (x, 485)
            self._advance()
        self.wait(self.hold * 0.6)
        waiting = len(self.session.pending())
        for x in range(960, 2150, 90):
            scene.hand = (x, 485)
            self._advance()
        scene.hand = None
        self.wait(1.5)
        self.caption("대여 기록이 생기지 않았습니다")
        return (waiting > 0 and not self.session.pending()
                and len(self.session.store.loans()) == before and self.stock("마우스") == 4)

    def touch_and_go(self) -> bool:
        self.caption("먼저 키보드#13을 대여합니다")
        self.move(KEYBOARD, OUTSIDE[KEYBOARD])
        self.wait(self.hold + 0.3)
        self.caption(f"잠깐 놓았다가 {self.hold:g}초가 되기 전에 다시 가져갑니다")
        self.move(KEYBOARD, self.home(KEYBOARD))
        self.wait(self.hold * 0.6)
        waiting = KEYBOARD in self.session.pending()
        self.move(KEYBOARD, OUTSIDE[KEYBOARD])
        self.wait(2)
        self.caption("반납으로 기록되지 않고 대여 상태가 유지됩니다")
        return (waiting and not self.session.pending() and self.status(KEYBOARD) == "대여"
                and self.session.store.loans(KEYBOARD)[-1]["returned_at"] is None)

    def wrong_slot(self) -> bool:
        self.caption("마우스#8을 비어 있는 4층 2번 칸(키보드 자리)에 놓습니다")
        self.move(MOUSE, self.session.scene.slot_target(MOUSE, 4, 2))
        self.wait(2)
        self.caption("4층 2번 노드는 예외가 되고, 마우스는 예외 배열에 들어갑니다")
        node = self.session.store.array(4)[1]
        return (node["is_exception"] == 1 and node["exception_marker_id"] == MOUSE
                and [n["marker_id"] for n in self.session.store.exceptions()] == [MOUSE]
                and self.stock("마우스") == 4)

    def right_slot(self) -> bool:
        self.caption("마우스#8을 3층으로 돌려놓습니다")
        self.move(MOUSE, self.home(MOUSE))
        self.wait(1.6)
        self.caption("예외가 자동으로 풀렸습니다")
        return (not self.session.store.exceptions() and self.status(MOUSE) == "보관"
                and not self.session.store.array(4)[1]["is_exception"])

    def overflow(self) -> bool:
        self.caption("먼저 키보드#13을 반납해 4층을 채웁니다")
        self.move(KEYBOARD, self.home(KEYBOARD))
        self.wait(self.hold + 0.3)
        self.caption("가득 찬 4층의 키보드 사이에 마우스#8을 놓습니다")
        _, y = self.session.scene.slot_target(MOUSE, 4, 2)
        self.move(MOUSE, (818, y))
        self.wait(2)
        self.caption("4층의 노드 4개는 그대로이고, 마우스는 예외 배열에 초과로 저장됩니다")
        store = self.session.store
        exceptions = store.exceptions()
        return ([n["marker_id"] for n in store.array(4)] == [12, 13, 14, 15]
                and [(n["marker_id"], n["floor"], n["is_overflow"]) for n in exceptions]
                == [(MOUSE, 4, 1)] and store.floor_items(4) == [12, 13, 14, 15, MOUSE])

    def sort_one(self) -> bool:
        store = self.session.store
        self.caption("전자계산기#0도 비어 있는 3층 1번 칸에 잘못 놓습니다")
        self.move(CALCULATOR, self.session.scene.slot_target(CALCULATOR, 3, 1))
        self.wait(2)
        both = {n["marker_id"]: n["id"] for n in store.exceptions()}
        self.caption("예외가 2개입니다. 그중 전자계산기#0만 제자리로 옮깁니다")
        self.move(CALCULATOR, self.home(CALCULATOR))
        self.wait(1.6)
        rest = {n["marker_id"]: n["id"] for n in store.exceptions()}
        self.caption("전자계산기의 노드만 빠지고 마우스#8의 노드는 그대로 남았습니다")
        return set(both) == {MOUSE, CALCULATOR} and rest == {MOUSE: both[MOUSE]}

    def blind(self) -> bool:
        scene, before = self.session.scene, len(self.session.store.loans())
        self.caption(f"카메라를 {self.hold:g}초보다 오래 끊습니다")
        scene.connected = False
        self.wait(self.hold + 1)
        scene.connected = True
        self.wait(0.8)
        self.caption(f"모서리 기준 마커를 {self.hold:g}초보다 오래 가립니다")
        scene.corner_covered = True
        self.wait(self.hold + 1)
        scene.corner_covered = False
        self.wait(0.8)
        self.caption("판정을 멈췄으므로 대여로 기록된 물품이 없습니다")
        return (len(self.session.store.loans()) == before
                and sum(r["rented"] for r in self.session.store.inventory()) == 0)

    def restart(self) -> bool:
        self.caption("시스템을 끄고 키보드#13을 꺼냅니다")
        self.session.power_off(self.now)
        self.wait(0.6)
        self.move(KEYBOARD, OUTSIDE[KEYBOARD])
        self.wait(0.8)
        self.caption("다시 켜서 선반과 DB를 비교합니다")
        self.session.power_on(self.now)
        self.wait(self.hold + 0.4)
        self.caption("대여로 반영했습니다. 실제 시각을 모르므로 추정으로 표시합니다")
        loan = self.session.store.loans(KEYBOARD)[-1]
        return (self.status(KEYBOARD) == "대여" and loan["rented_estimated"] == 1
                and self.stock("키보드") == 3)


def record(config: Config, path: Path) -> tuple[list[tuple[str, bool]], Video]:
    video = Video(path, FPS, SIZE)
    try:
        return Demo(config, config.simulator_database, video.write).run(), video
    finally:
        video.close()
