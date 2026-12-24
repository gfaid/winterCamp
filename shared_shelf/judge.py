"""판정: 프레임마다 읽힌 위치로 대여·반납·이동을 판정한다.

카메라와 DB를 부르지 않는다. 현재 시각(초)은 호출하는 쪽이 넘긴다.
판정 대기 상태는 여기에만 있고 DB에는 확정된 사건만 전달된다.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum

from .config import Timing

Position = tuple[int, int]
_EPSILON = 1e-6


class EventType(Enum):
    RENTED = "대여"
    RETURNED = "반납"
    MOVED = "이동"
    REGISTERED = "최초 확인"  # 상태를 모르던 물품이 선반에 있음을 확인. 대여 기록은 없다.


@dataclass(frozen=True)
class Event:
    type: EventType
    marker_id: int
    at: float  # 마커가 사라지거나 다시 보인 시각
    position: Position | None = None
    estimated: bool = False  # 관측하지 못한 사이에 일어나 실제 시각을 모름


class Status(Enum):
    UNKNOWN = "미확인"
    STORED = "보관"
    RENTED = "대여"


@dataclass(frozen=True)
class Track:
    """물품의 현재 판정 상태. 형태 방식에서 번호를 배정할 때 쓴다."""

    status: Status
    position: Position | None
    waiting: bool  # 이동이나 반납을 확인하는 중


@dataclass(frozen=True)
class _Mark:
    """대기가 시작된 순간. 경과는 관측 시간으로, 기록은 실제 시각으로 한다."""

    at: float
    observed: float
    estimated: bool


@dataclass
class _Item:
    status: Status = Status.UNKNOWN
    position: Position | None = None
    missing: _Mark | None = None
    appeared: _Mark | None = None
    last_seen: float = 0.0  # 관측 시간 기준
    candidate: Position | None = None
    candidate_mark: _Mark | None = None


class Judge:
    def __init__(
        self,
        timing: Timing,
        item_ids: Iterable[int],
        stored: Mapping[int, Position] | None = None,
        rented: Iterable[int] = (),
    ):
        """stored와 rented는 DB에 남아 있던 상태다. 둘 다 아니면 미확인으로 시작한다."""
        self._timing = timing
        self._items = {m: _Item() for m in item_ids}
        for marker_id, position in (stored or {}).items():
            self._items[marker_id] = _Item(Status.STORED, position)
        for marker_id in rented:
            self._items[marker_id] = _Item(Status.RENTED)
        self._observed = 0.0  # 판정할 수 있었던 시간의 합
        self._last_valid: float | None = None
        self._previous_valid = False

    def update(self, now: float, positions: Mapping[int, Position] | None) -> list[Event]:
        """positions가 None이면 판정할 수 없는 프레임이다. 대기 시간도 흐르지 않는다."""
        if positions is None:
            self._previous_valid = False
            return []
        gap = None if self._last_valid is None else now - self._last_valid
        continuous = gap is not None and 0 <= gap <= self._timing.max_frame_gap_seconds
        if continuous and self._previous_valid:
            self._observed += gap
        self._last_valid = now
        self._previous_valid = True

        mark = _Mark(now, self._observed, estimated=not continuous)
        events = []
        for marker_id, item in self._items.items():
            if item.status is Status.STORED:
                event = self._judge_stored(marker_id, item, positions.get(marker_id), mark)
            else:
                event = self._judge_absent(marker_id, item, positions.get(marker_id), mark)
            if event:
                events.append(event)
        return events

    def tracks(self) -> dict[int, Track]:
        return {
            m: Track(i.status, i.position, bool(i.appeared or i.candidate_mark))
            for m, i in self._items.items()
        }

    def pending(self) -> dict[int, tuple[EventType, float, float]]:
        """판정 대기 중인 물품: (판정될 내용, 지난 시간, 기준 시간). 화면 표시용이다."""
        timing, result = self._timing, {}
        for marker_id, item in self._items.items():
            if item.missing:
                kind, mark, needed = EventType.RENTED, item.missing, timing.rent_seconds
            elif item.appeared:
                known = item.status is Status.RENTED
                kind = EventType.RETURNED if known else EventType.REGISTERED
                mark, needed = item.appeared, timing.return_seconds
            elif item.candidate_mark:
                kind, mark = EventType.MOVED, item.candidate_mark
                needed = timing.move_confirm_seconds
            else:
                continue
            result[marker_id] = kind, self._observed - mark.observed, needed
        return result

    def _elapsed(self, since: _Mark, seconds: float) -> bool:
        return self._observed - since.observed >= seconds - _EPSILON

    def _judge_stored(self, marker_id, item, seen, mark) -> Event | None:
        if seen is None:
            item.candidate = item.candidate_mark = None
            item.missing = item.missing or mark
            if self._elapsed(item.missing, self._timing.rent_seconds):
                return self._rent(marker_id, item)
            return None

        item.missing = None
        if seen == item.position:
            item.candidate = item.candidate_mark = None
            return None
        if seen != item.candidate:
            item.candidate, item.candidate_mark = seen, mark
        if self._elapsed(item.candidate_mark, self._timing.move_confirm_seconds):
            started = item.candidate_mark
            item.position = seen
            item.candidate = item.candidate_mark = None
            return Event(EventType.MOVED, marker_id, started.at, seen, started.estimated)
        return None

    def _judge_absent(self, marker_id, item, seen, mark) -> Event | None:
        """대여 중이거나 아직 상태를 모르는 물품."""
        if seen is None:
            if item.appeared and (
                self._observed - item.last_seen
                > self._timing.return_miss_tolerance_seconds + _EPSILON
            ):
                item.appeared = None
            if item.status is Status.UNKNOWN:
                item.missing = item.missing or mark
                if self._elapsed(item.missing, self._timing.rent_seconds):
                    return self._rent(marker_id, item)
            return None

        item.missing = None
        item.last_seen = self._observed
        item.appeared = item.appeared or mark
        if not self._elapsed(item.appeared, self._timing.return_seconds):
            return None
        started = item.appeared
        known = item.status is Status.RENTED
        self._items[marker_id] = _Item(Status.STORED, seen)
        kind = EventType.RETURNED if known else EventType.REGISTERED
        return Event(kind, marker_id, started.at, seen, started.estimated)

    def _rent(self, marker_id, item) -> Event:
        started = item.missing
        # 상태를 모르던 물품은 언제 나갔는지 알 수 없다.
        estimated = started.estimated or item.status is Status.UNKNOWN
        self._items[marker_id] = _Item(Status.RENTED)
        return Event(EventType.RENTED, marker_id, started.at, None, estimated)
