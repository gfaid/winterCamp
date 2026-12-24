"""가상 선반의 모습. 물품을 옮기거나 가린 상태를 카메라 화면 한 장으로 그린다."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..config import Config
from ..recognition import Recognizer

# shelf_front.png에서 물품이 차지하는 영역(왼쪽, 위, 오른쪽, 아래)
BOXES = {
    0: (707, 816, 792, 944), 1: (850, 816, 927, 944),
    2: (992, 816, 1069, 944), 3: (1129, 816, 1213, 944),
    4: (687, 565, 810, 735), 5: (829, 565, 948, 735),
    6: (971, 565, 1090, 735), 7: (1110, 565, 1233, 735),
    8: (716, 442, 777, 519), 9: (861, 442, 915, 519),
    10: (1006, 442, 1059, 519), 11: (1143, 442, 1205, 519),
    12: (694, 84, 791, 293), 13: (841, 84, 933, 293),
    14: (987, 84, 1079, 293), 15: (1128, 84, 1227, 293),
}
# 물품 뒤로 선반 기둥이 지나가는 가로 범위
POLES = {4: (687, 706), 7: (1215, 1233)}
HAND_SIZE = (330, 150)


@dataclass
class Sprite:
    image: np.ndarray
    mask: np.ndarray  # 0~1
    home: tuple[int, int]  # 원래 왼쪽 위 좌표
    marker: tuple[float, float]  # 왼쪽 위에서 마커 중심까지


class Scene:
    def __init__(self, config: Config, image_path: Path):
        data = np.fromfile(image_path, np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        found = Recognizer(config).recognize(image)
        if found.positions is None or set(found.positions) != set(BOXES) or (
            set(config.item_ids) != set(BOXES)
        ):
            raise ValueError("가상 카메라는 물품 그림이 정해져 있어 기본 설정에서만 쓸 수 있습니다. "
                             "--config config.default.toml을 붙여 실행하세요")
        self.slot_centers = {
            place: tuple(found.outlines[m].mean(axis=0)) for m, place in found.positions.items()
        }
        self._corners = [found.outlines[c].mean(axis=0) for c in config.markers.corners]
        self.size = image.shape[1], image.shape[0]
        self._empty = image.copy()
        for marker_id, box in BOXES.items():
            _erase(self._empty, box, POLES.get(marker_id))
        self.sprites = {
            m: _cut(image, self._empty, box, found.outlines[m].mean(axis=0))
            for m, box in BOXES.items()
        }
        self.order = list(BOXES)  # 뒤에 있을수록 앞에 그린다
        self.offsets = {m: (0.0, 0.0) for m in BOXES}
        self.hand: tuple[float, float] | None = None  # 손 중심
        self.corner_covered = False
        self.connected = True
        self._drawn: tuple | None = None
        self._frame: np.ndarray | None = None

    def key(self) -> tuple:
        return (tuple(self.order), tuple(self.offsets.values()), self.hand, self.corner_covered)

    def picture(self) -> np.ndarray:
        """선반의 현재 모습. 바뀐 것이 없으면 전에 그린 것을 돌려준다."""
        if self._drawn == self.key():
            return self._frame
        frame = self._empty.copy()
        for marker_id in self.order:
            sprite, (x, y) = self.sprites[marker_id], self.corner_of(marker_id)
            _paste(frame, sprite.image, sprite.mask, x, y)
        if self.corner_covered:
            x, y = map(int, self._corners[0])
            cv2.rectangle(frame, (x - 32, y - 32), (x + 32, y + 32), (110, 215, 250), -1)
        if self.hand:
            _draw_hand(frame, *map(int, self.hand))
        self._drawn, self._frame = self.key(), frame
        return frame

    def camera_frame(self) -> np.ndarray | None:
        return self.picture() if self.connected else None

    def corner_of(self, marker_id: int) -> tuple[int, int]:
        home, (dx, dy) = self.sprites[marker_id].home, self.offsets[marker_id]
        return round(home[0] + dx), round(home[1] + dy)

    def marker_of(self, marker_id: int) -> tuple[float, float]:
        (x, y), (mx, my) = self.corner_of(marker_id), self.sprites[marker_id].marker
        return x + mx, y + my

    def visible_items(self) -> dict[int, tuple[tuple[int, int, int, int], float]]:
        """물품마다 (화면 영역, 앞의 물품이나 손에 가리지 않은 비율)."""
        front = np.zeros((self.size[1], self.size[0]), np.uint8)
        if self.hand:
            _draw_hand(front, *map(int, self.hand), (1, 1, 1), (1, 1, 1))
        result = {}
        for marker_id in reversed(self.order):
            x, y = self.corner_of(marker_id)
            solid = self.sprites[marker_id].mask[..., 0] > 0.5
            height, width = solid.shape
            area = front[y:y + height, x:x + width]
            visible = float((solid & (area == 0)).sum() / solid.sum())
            result[marker_id] = (x, y, x + width, y + height), visible
            area[solid] = 1
        return result

    def at(self, x: float, y: float) -> int | None:
        """그 자리에서 가장 앞에 있는 물품."""
        for marker_id in reversed(self.order):
            left, top = self.corner_of(marker_id)
            mask = self.sprites[marker_id].mask
            px, py = int(x - left), int(y - top)
            if 0 <= py < mask.shape[0] and 0 <= px < mask.shape[1] and mask[py, px, 0] > 0.5:
                return marker_id
        return None

    def raise_item(self, marker_id: int) -> None:
        self.order.remove(marker_id)
        self.order.append(marker_id)

    def move_marker_to(self, marker_id: int, x: float, y: float) -> None:
        """마커 중심이 (x, y)에 오게 옮긴다. 물품이 화면 밖으로 나가지는 않는다."""
        sprite = self.sprites[marker_id]
        height, width = sprite.mask.shape[:2]
        left = min(max(x - sprite.marker[0], 0), self.size[0] - width)
        top = min(max(y - sprite.marker[1], 0), self.size[1] - height)
        self.offsets[marker_id] = (left - sprite.home[0], top - sprite.home[1])

    def slot_target(self, marker_id: int, floor: int, slot: int) -> tuple[float, float]:
        """물품이 그 칸의 판 위에 서도록 하는 마커 위치."""
        there = next(m for m, c in self._home_slots().items() if c == (floor, slot))
        bottom = self.sprites[there].home[1] + self.sprites[there].mask.shape[0]
        sprite = self.sprites[marker_id]
        return self.slot_centers[floor, slot][0], bottom - sprite.mask.shape[0] + sprite.marker[1]

    def _home_slots(self) -> dict[int, tuple[int, int]]:
        return {m: (m // 4 + 1, m % 4 + 1) for m in BOXES}

    def reset(self) -> None:
        self.offsets = {m: (0.0, 0.0) for m in BOXES}
        self.order = list(BOXES)
        self.hand, self.corner_covered, self.connected = None, False, True


def _erase(image, box, pole) -> None:
    """좌우 배경을 가로로 이어 물품을 지운다. 벽과 선반 판은 가로로 거의 같은 색이다."""
    x0, y0, x1, y1 = box
    left = image[y0:y1, x0 - 4:x0].mean(axis=1, keepdims=True)
    right = image[y0:y1, x1:x1 + 4].mean(axis=1, keepdims=True)
    if pole and pole[0] == x0:
        image[y0:y1, x0:pole[1]], x0, left = left, pole[1], right
    elif pole:
        image[y0:y1, pole[0]:x1], x1, right = right, pole[0], left
    ratio = np.linspace(0, 1, x1 - x0).reshape(1, -1, 1)
    image[y0:y1, x0:x1] = left * (1 - ratio) + right * ratio


def _cut(image, empty, box, marker) -> Sprite:
    x0, y0, x1, y1 = box
    picture = image[y0:y1, x0:x1].copy()
    difference = cv2.absdiff(picture, empty[y0:y1, x0:x1]).max(axis=2)
    solid = cv2.morphologyEx((difference > 14).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3)))
    points = cv2.findNonZero(solid)
    mask = np.zeros(solid.shape, np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(points), 255)
    soft = cv2.GaussianBlur(mask, (3, 3), 0).astype(np.float32)[..., None] / 255
    return Sprite(picture, soft, (x0, y0), (float(marker[0] - x0), float(marker[1] - y0)))


def _paste(frame, image, mask, x, y) -> None:
    height, width = mask.shape[:2]
    area = frame[y:y + height, x:x + width]
    area[:] = image * mask + area * (1 - mask)


def _draw_hand(frame, x, y, skin=(150, 180, 226), sleeve=(120, 88, 60)) -> None:
    """오른쪽에서 뻗은 팔과 손."""
    w, h = HAND_SIZE
    cv2.rectangle(frame, (x + w // 2 - 40, y - h // 2 + 20), (frame.shape[1], y + h // 2 - 5), sleeve, -1)
    cv2.rectangle(frame, (x - w // 4, y - h // 2), (x + w // 2, y + h // 2), skin, -1, cv2.LINE_AA)
    for i in range(4):
        cy = y - h // 2 + round((i + 0.5) * h / 4)
        cv2.line(frame, (x - w // 2 + 18, cy), (x - w // 4, cy), skin, round(h / 4) - 3, cv2.LINE_AA)
