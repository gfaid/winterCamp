"""판정과 저장을 잇는다. 카메라는 알지 못한다."""

import logging
import sqlite3
from collections.abc import Mapping, Sequence

from .assign import KindAssigner
from .config import Config
from .judge import Event, Judge, Position
from .shape import Sighting
from .storage import Store, to_text

log = logging.getLogger(__name__)


class ShelfService:
    """마커 방식: 읽힌 마커 번호를 그대로 판정한다."""

    def __init__(self, config: Config, store: Store):
        self._store = store
        stored, rented = store.saved_state()
        self._judge = Judge(config.timing, config.item_ids, stored, rented)
        self._waiting: list[Event] = []  # 아직 DB에 반영하지 못한 사건
        self._before: dict[int, Position] | None = stored if stored or rented else None

    def process(self, now: float, positions: Mapping[int, Position] | None) -> list[Event]:
        """프레임 하나를 처리하고 새로 확정된 사건을 돌려준다."""
        if positions is not None and self._before is not None:
            self._log_differences(positions)
        events = self._judge.update(now, positions)
        self._waiting += events
        self.flush()
        for event in events:
            log.info(
                "%s: 마커 %d, 시각 %s%s%s", event.type.value, event.marker_id, to_text(event.at),
                "(추정)" if event.estimated else "",
                ", {}층 {}번 칸".format(*event.position) if event.position else "",
            )
        return events

    def pending(self):
        return self._judge.pending()

    def flush(self) -> bool:
        """밀린 사건을 DB에 반영한다. DB가 잠겨 있으면 다음 호출에서 다시 시도한다."""
        if not self._waiting:
            return True
        try:
            self._store.apply(self._waiting)
        except sqlite3.OperationalError as error:
            log.error("DB 반영 실패, 다시 시도합니다(%d건): %s", len(self._waiting), error)
            return False
        self._waiting = []
        return True

    def assigned(self, result) -> dict[int, object]:
        """화면 표시용: 번호 → 화면 속 외곽선."""
        return result.outlines

    def _log_differences(self, positions: Mapping[int, Position]) -> None:
        before, self._before = self._before, None
        differences = sorted(
            m for m in before.keys() | positions.keys() if before.get(m) != positions.get(m)
        )
        log.info(
            "재시작: DB와 선반이 다른 물품 %s", differences or "없음",
        )


class KindShelfService(ShelfService):
    """형태 방식: 본 물품에 종류별 번호를 배정한 뒤 같은 판정을 거친다."""

    def __init__(self, config: Config, store: Store):
        super().__init__(config, store)
        self._assigner = KindAssigner(
            {k.name: k.marker_ids for k in config.kinds}, store.saved_state()[1])
        self._matched: dict[int, int] = {}
        self._extra: list[str] = []

    def process(self, now: float, positions: Sequence[Sighting] | None) -> list[Event]:
        if positions is None:
            self._matched = {}
            return super().process(now, None)
        self._matched, extra = self._assigner.assign(positions, self._judge.tracks())
        extra = sorted(positions[i].kind for i in extra)
        if extra and extra != self._extra:
            log.warning("보유 수량보다 많이 보이는 물품을 무시합니다: %s", ", ".join(extra))
        self._extra = extra
        events = super().process(
            now, {m: positions[i].position for m, i in self._matched.items()})
        self._assigner.record(events)
        return events

    def assigned(self, result) -> dict[int, object]:
        return {m: result.positions[i].outline for m, i in self._matched.items()
                if result.positions is not None and i < len(result.positions)}


def create_service(config: Config, store: Store) -> ShelfService:
    return (KindShelfService if config.method == "shape" else ShelfService)(config, store)
