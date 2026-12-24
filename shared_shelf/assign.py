"""형태 방식에서 본 물품에 번호를 배정한다. 카메라와 DB를 모르는 순수 계산이다.

형태로는 같은 종류끼리 구분할 수 없으므로, 번호는 개체가 아니라 수량을 세는 자리다.
판정과 저장은 마커 방식과 같은 코드를 쓴다.
"""

from collections.abc import Iterable, Mapping, Sequence

from .judge import Event, EventType, Position, Status, Track
from .shape import Sighting


class KindAssigner:
    def __init__(self, kinds: Mapping[str, Sequence[int]], rented: Iterable[int] = ()):
        """rented는 대여 중인 번호를 먼저 나간 순서로 늘어놓은 것이다."""
        self._kinds = {kind: tuple(ids) for kind, ids in kinds.items()}
        self._rented = list(rented)
        self._last: dict[int, Position] = {}  # 번호마다 마지막으로 배정한 위치

    def assign(
        self, sightings: Sequence[Sighting], tracks: Mapping[int, Track],
    ) -> tuple[dict[int, int], list[int]]:
        """(번호 → sightings의 순번, 보유 수량보다 많아 배정하지 못한 순번)을 돌려준다."""
        result: dict[int, int] = {}
        extra: list[int] = []
        for kind, ids in self._kinds.items():
            seen = sorted((i for i, s in enumerate(sightings) if s.kind == kind),
                          key=lambda i: sightings[i].position)
            matched, left = self._assign_kind(
                ids, {i: sightings[i].position for i in seen}, tracks)
            result |= matched
            extra += left
        self._last |= {m: sightings[i].position for m, i in result.items()}
        return result, extra

    def record(self, events: Iterable[Event]) -> None:
        """대여와 반납의 순서를 기억한다."""
        for event in events:
            if event.marker_id in self._rented:
                self._rented.remove(event.marker_id)
            if event.type is EventType.RENTED:
                self._rented.append(event.marker_id)

    def _assign_kind(self, ids, seen: dict[int, Position], tracks):
        result: dict[int, int] = {}

        def take(marker_id: int, index: int) -> None:
            result[marker_id] = index
            del seen[index]

        def exact(places: Mapping[int, Position]) -> None:
            for marker_id, place in places.items():
                index = next((i for i, p in seen.items() if p == place), None)
                if marker_id not in result and index is not None:
                    take(marker_id, index)

        def nearest(places: Mapping[int, Position]) -> None:
            pairs = sorted(
                (abs(place[0] - p[0]), abs(place[1] - p[1]), marker_id, i)
                for marker_id, place in places.items() if marker_id not in result
                for i, p in seen.items()
            )
            for _, _, marker_id, index in pairs:
                if marker_id not in result and index in seen:
                    take(marker_id, index)

        stored = {m: tracks[m].position for m in ids if tracks[m].status is Status.STORED}
        waiting = {m: self._last[m] for m in ids if tracks[m].waiting and m in self._last}
        # 1. 제자리에 그대로 있는 것  2. 이동·반납을 확인하는 중인 것(중간에 번호가 바뀌면 안 된다)
        exact(stored)
        exact(waiting)
        nearest(waiting)
        # 3. 있던 자리에서 사라진 것이 옮겨졌다고 본다. 어느 쪽이든 수량은 같다.
        nearest(stored)
        # 4. 아직 확인하지 못한 것  5. 먼저 나간 것부터 돌아왔다고 본다.
        rest = [m for m in ids if tracks[m].status is Status.UNKNOWN]
        rest += [m for m in self._rented if m in ids and tracks[m].status is Status.RENTED]
        for marker_id in rest:
            if seen and marker_id not in result:
                take(marker_id, next(iter(seen)))
        return result, list(seen)
