"""인식: 영상 한 장에서 물품을 찾아 층과 칸으로 바꾼다. 판정과 DB는 알지 못한다.

여기에는 두 방식이 함께 쓰는 선반 좌표 계산과 마커 방식이 있다. 형태 방식은 shape.py에 있다.
"""

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import Config

Position = tuple[int, int]  # (층, 칸)


@dataclass(frozen=True)
class Recognition:
    """positions가 None이면 판정에 쓸 수 없는 프레임이다."""

    positions: dict[int, Position] | None
    missing_corners: tuple[int, ...] = ()
    unknown_ids: tuple[int, ...] = ()
    outlines: dict[int, np.ndarray] = field(default_factory=dict)

    def drawings(self) -> list[tuple[np.ndarray, str]]:
        """확인용 화면에 그릴 외곽선과 글자."""
        result = []
        for marker_id, outline in self.outlines.items():
            place = (self.positions or {}).get(marker_id)
            result.append((outline, f"{marker_id}" + (f" ({place[0]}-{place[1]})" if place else "")))
        return result


class ShelfReader:
    """마커를 읽고, 모서리 기준 마커로 화면 좌표를 선반의 층과 칸으로 바꾼다."""

    def __init__(self, config: Config):
        self._shelf = config.shelf
        self._corners = config.markers.corners
        dictionary = cv2.aruco.getPredefinedDictionary(
            getattr(cv2.aruco, config.markers.dictionary)
        )
        self._detector = cv2.aruco.ArucoDetector(dictionary)

    def read_markers(self, image: np.ndarray) -> dict[int, np.ndarray]:
        corners, ids, _ = self._detector.detectMarkers(image)
        # 같은 ID가 여러 번 보이면(양면 부착, 반사) 가장 크게 보이는 것을 쓴다.
        found: dict[int, np.ndarray] = {}
        for marker_id, outline in zip([] if ids is None else ids.ravel().tolist(), corners):
            outline = outline.reshape(4, 2).astype(np.float32)
            if marker_id not in found or _area(outline) > _area(found[marker_id]):
                found[marker_id] = outline
        return found

    def missing_corners(self, found: dict[int, np.ndarray]) -> tuple[int, ...]:
        return tuple(c for c in self._corners if c not in found)

    def to_shelf(self, found: dict[int, np.ndarray]) -> np.ndarray:
        """화면 좌표를 모서리 마커 사각형이 (0,0)~(1,1)인 선반 좌표로 바꾸는 행렬."""
        source = np.array([_center(found[c]) for c in self._corners], np.float32)
        target = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], np.float32)
        return cv2.getPerspectiveTransform(source, target)

    def place(self, outline: np.ndarray, to_shelf: np.ndarray) -> Position | None:
        point = _center(outline).reshape(1, 1, 2)
        return self.locate(*cv2.perspectiveTransform(point, to_shelf).ravel().tolist())

    def locate(self, u: float, v: float) -> Position | None:
        """모서리 마커 사각형을 (0,0)~(1,1)로 편 좌표를 층과 칸으로 바꾼다.

        v=0은 맨 위 판, v=1은 맨 아래 판이다. 맨 위층 물품은 v가 0보다 작다.
        """
        floors, slots, tolerance = (
            self._shelf.floors, self._shelf.slots, self._shelf.edge_tolerance,
        )
        if not -tolerance <= u <= 1 + tolerance or v > 1 + tolerance:
            return None
        slot = min(max(math.floor(u * slots) + 1, 1), slots)
        if v < 0 or floors == 1:
            return floors, slot
        floor = floors - 1 - math.floor(v * (floors - 1))
        return max(floor, 1), slot


class Recognizer(ShelfReader):
    """마커 방식: 물품마다 붙인 마커로 개체를 구분한다."""

    def __init__(self, config: Config):
        super().__init__(config)
        self._items = set(config.item_ids)

    def recognize(self, image: np.ndarray) -> Recognition:
        found = self.read_markers(image)
        unknown = tuple(sorted(set(found) - self._items - set(self._corners)))
        missing = self.missing_corners(found)
        if missing:
            return Recognition(None, missing, unknown, found)
        to_shelf = self.to_shelf(found)
        positions = {}
        for marker_id in sorted(self._items & set(found)):
            position = self.place(found[marker_id], to_shelf)
            if position:
                positions[marker_id] = position
        return Recognition(positions, (), unknown, found)


def _center(outline: np.ndarray) -> np.ndarray:
    return outline.mean(axis=0)


def _area(outline: np.ndarray) -> float:
    return float(cv2.contourArea(outline))
