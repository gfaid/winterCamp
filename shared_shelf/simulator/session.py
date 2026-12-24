"""가상 카메라 화면을 실제 인식·판정·저장 코드에 넣는다."""

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from ..config import Config
from ..judge import Event
from ..recognition import Recognition, Recognizer
from ..service import ShelfService, create_service
from ..shape import ShapeRecognizer
from ..storage import Store
from .detector import SceneDetector
from .scene import Scene


@dataclass
class Snapshot:
    """DB에서 읽은 내용. 화면에는 DB에 저장된 값만 보여준다."""

    inventory: list[dict] = field(default_factory=list)
    floors: dict[int, list[dict]] = field(default_factory=dict)
    exceptions: list[dict] = field(default_factory=list)
    items: dict[int, dict] = field(default_factory=dict)


class Session:
    def __init__(self, config: Config, database: Path):
        self.config, self.database = config, database
        for suffix in ("", "-wal", "-shm"):
            Path(f"{database}{suffix}").unlink(missing_ok=True)
        self.scene = Scene(config, config.simulator_image)
        self.events: deque[tuple[float, str, Event | None]] = deque(maxlen=50)
        self.result = Recognition(None)
        self.snapshot = Snapshot()
        self.store: Store | None = None
        self.service: ShelfService | None = None
        self._recognizer = (
            ShapeRecognizer(config, SceneDetector(config, self.scene))
            if config.method == "shape" else Recognizer(config))
        self._recognized: tuple | None = None

    @property
    def powered(self) -> bool:
        return self.store is not None

    def power_on(self, now: float) -> None:
        self.store = Store(self.config, self.database)
        self.service = create_service(self.config, self.store)
        self._read()
        self.note(now, "시스템 시작")

    def power_off(self, now: float) -> None:
        if self.store:
            self.service.flush()
            self.store.close()
            self.store = self.service = None
            self.note(now, "시스템 종료")

    def note(self, now: float, text: str) -> None:
        self.events.append((now, text, None))

    def step(self, now: float) -> list[Event]:
        """프레임 하나를 처리한다. 시스템이 꺼져 있으면 아무 일도 일어나지 않는다."""
        if not self.powered:
            return []
        frame = self.scene.camera_frame()
        if frame is None:
            self.result, self._recognized = Recognition(None), None
        elif self._recognized != self.scene.key():  # 같은 화면은 결과도 같다
            self.result, self._recognized = self._recognizer.recognize(frame), self.scene.key()
        events = self.service.process(now, self.result.positions)
        for event in events:
            self.events.append((now, event.type.value, event))
        if events:
            self._read()
        return events

    def outlines(self) -> dict:
        """번호마다 화면에 그릴 외곽선."""
        return self.service.assigned(self.result) if self.service else {}

    def pending(self):
        return self.service.pending() if self.service else {}

    def _read(self) -> None:
        store = self.store
        self.snapshot = Snapshot(
            store.inventory(),
            {f: store.array(f) for f in range(1, self.config.shelf.floors + 1)},
            store.exceptions(),
            {m: store.item(m) for m in self.config.item_ids},
        )
