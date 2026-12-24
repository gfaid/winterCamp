"""선반에 보이는 물품을 층 목록의 노드와 예외 물품으로 나눈다. DB를 모르는 순수 계산이다."""

from collections.abc import Iterable
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Placed:
    marker_id: int
    home_floor: int
    floor: int
    seen_slot: int  # 카메라가 읽은 칸
    placed_at: str
    home_slots: tuple[int, ...] | None = None  # 지정 칸. None이면 층 전체

    @property
    def at_home(self) -> bool:
        return self.floor == self.home_floor and (
            self.home_slots is None or self.seen_slot in self.home_slots)


@dataclass
class Layout:
    nodes: dict[tuple[int, int], int] = field(default_factory=dict)  # 칸 → 지정 종류의 물품
    intruders: dict[tuple[int, int], int] = field(default_factory=dict)  # 예외 칸 → 놓인 물품
    slots: dict[int, int | None] = field(default_factory=dict)  # 물품 → 칸(들어갈 칸이 없으면 None)
    exceptions: list[int] = field(default_factory=list)  # 놓인 순서


def arrange(items: Iterable[Placed], slots: int) -> Layout:
    result = Layout()
    items = sorted(items, key=lambda i: (i.placed_at, i.marker_id))
    right = [i for i in items if i.at_home]
    wrong = [i for i in items if not i.at_home]
    wrong_places = {(i.floor, i.seen_slot) for i in wrong}

    # 지정 종류끼리는 어느 칸에 있어도 정상이다. 보이는 칸의 노드에 넣고,
    # 한 칸에 둘이 보이면 나중 물품을 가장 가까운 빈 노드에 넣는다.
    # 보유 수량이 칸 수보다 많아 빈 노드가 없으면 칸 없이 보관한다. 제자리이므로 예외는 아니다.
    displaced = []
    for item in right:
        place = (item.floor, item.seen_slot)
        if place in result.nodes:
            displaced.append(item)
        else:
            result.nodes[place] = item.marker_id
            result.slots[item.marker_id] = item.seen_slot
    for item in displaced:
        free = [s for s in item.home_slots or range(1, slots + 1)
                if (item.floor, s) not in result.nodes]
        if not free:
            result.slots[item.marker_id] = None
            continue
        slot = min(free, key=lambda s: (
            (item.floor, s) in wrong_places, abs(s - item.seen_slot), s,
        ))
        result.nodes[item.floor, slot] = item.marker_id
        result.slots[item.marker_id] = slot

    # 다른 종류는 모두 예외다. 빈 칸에 있으면 그 칸을 차지하고, 아니면 초과 반납이다.
    for item in wrong:
        place = (item.floor, item.seen_slot)
        result.exceptions.append(item.marker_id)
        if place in result.nodes or place in result.intruders:
            result.slots[item.marker_id] = None
        else:
            result.intruders[place] = item.marker_id
            result.slots[item.marker_id] = item.seen_slot
    return result
