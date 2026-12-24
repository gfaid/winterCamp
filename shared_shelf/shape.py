"""형태 방식 인식: 태그 없이 물품의 종류와 층·칸을 알아낸다. 개체는 구분하지 않는다."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import cv2
import numpy as np

from .config import Config, Shape
from .recognition import Position, Recognizer, ShelfReader

# 모서리 마커 사각형보다 넓게 자르는 비율. 맨 위층 물품은 사각형 위에 서 있다.
_SIDE, _TOP, _BOTTOM = 0.08, 0.45, 0.05
Box = tuple[float, float, float, float]  # 왼쪽, 위, 오른쪽, 아래


@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    box: Box  # 원래 화면 좌표

    @property
    def outline(self) -> np.ndarray:
        x0, y0, x1, y1 = self.box
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)


@dataclass(frozen=True)
class Sighting:
    """선반 위에서 본 물품 하나. 어느 개체인지는 모른다."""

    kind: str
    position: Position
    outline: np.ndarray = field(compare=False, repr=False, default=None)
    score: float = field(compare=False, default=1.0)


@dataclass(frozen=True)
class ShapeRecognition:
    """positions가 None이면 판정에 쓸 수 없는 프레임이다."""

    positions: tuple[Sighting, ...] | None
    missing_corners: tuple[int, ...] = ()
    unknown_ids: tuple[int, ...] = ()  # 마커 방식과 모양을 맞춘 것. 형태 방식에서는 늘 비어 있다

    def drawings(self) -> list[tuple[np.ndarray, str]]:
        return [
            (s.outline, f"{s.kind} {s.position[0]}-{s.position[1]} {s.score:.2f}")
            for s in self.positions or ()
        ]


class Detector(Protocol):
    def detect(self, image: np.ndarray, region: tuple[int, int, int, int]) -> Sequence[Detection]:
        """region(왼쪽, 위, 오른쪽, 아래) 안의 물품을 원래 화면 좌표로 돌려준다."""


class ShapeRecognizer(ShelfReader):
    def __init__(self, config: Config, detector: Detector | None = None):
        super().__init__(config)
        self._shape_detector = detector or OnnxDetector(config.shape)
        self._kinds = {k.label: k.name for k in config.kinds}

    def recognize(self, image: np.ndarray) -> ShapeRecognition:
        found = self.read_markers(image)
        missing = self.missing_corners(found)
        if missing:
            return ShapeRecognition(None, missing)
        to_shelf = self.to_shelf(found)
        sightings = []
        for detection in self._shape_detector.detect(image, shelf_region(to_shelf, image.shape)):
            position = self.place(detection.outline, to_shelf)
            if detection.label in self._kinds and position:
                sightings.append(Sighting(
                    self._kinds[detection.label], position, detection.outline, detection.score))
        return ShapeRecognition(tuple(sightings))


def crop_shelf(reader: ShelfReader, image: np.ndarray) -> np.ndarray | None:
    """모델에 넣는 것과 똑같이 자른 선반 사진. 학습용 촬영에 쓴다."""
    found = reader.read_markers(image)
    if reader.missing_corners(found):
        return None
    x0, y0, x1, y1 = shelf_region(reader.to_shelf(found), image.shape)
    return image[y0:y1, x0:x1]


def shelf_region(to_shelf: np.ndarray, shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    """선반과 맨 위층 물품이 들어오는 화면 영역. 작은 물품이 축소되지 않도록 여기만 본다."""
    corners = np.float32([[[-_SIDE, -_TOP], [1 + _SIDE, -_TOP],
                           [-_SIDE, 1 + _BOTTOM], [1 + _SIDE, 1 + _BOTTOM]]])
    points = cv2.perspectiveTransform(corners, np.linalg.inv(to_shelf))[0]
    (x0, y0), (x1, y1) = np.floor(points.min(axis=0)), np.ceil(points.max(axis=0))
    return (max(int(x0), 0), max(int(y0), 0),
            min(int(x1), shape[1]), min(int(y1), shape[0]))


class OnnxDetector:
    """YOLO(v8 이후) 형식의 ONNX 모델. 출력은 (1, 4 + 클래스 수, 후보 수)이고 NMS는 여기서 한다."""

    def __init__(self, shape: Shape, net=None):
        if net is None:
            if not shape.model.exists():
                raise FileNotFoundError(
                    f"형태 인식 모델이 없습니다: {shape.model}\n"
                    "training 폴더의 안내대로 학습해 넣거나, --method marker로 실행하세요.")
            # 한글 경로에서도 읽히도록 파일을 직접 읽어 넘긴다.
            net = cv2.dnn.readNetFromONNX(np.fromfile(shape.model, np.uint8))
        self._shape, self._net = shape, net

    def detect(self, image: np.ndarray, region: tuple[int, int, int, int]) -> list[Detection]:
        x0, y0, x1, y1 = region
        crop, size = image[y0:y1, x0:x1], self._shape.input_size
        if crop.size == 0:
            return []
        scale = size / max(crop.shape[:2])
        width, height = (max(1, round(n * scale)) for n in (crop.shape[1], crop.shape[0]))
        left, top = (size - width) // 2, (size - height) // 2
        canvas = np.full((size, size, 3), 114, np.uint8)
        canvas[top:top + height, left:left + width] = cv2.resize(crop, (width, height))
        self._net.setInput(cv2.dnn.blobFromImage(canvas, 1 / 255, swapRB=True))
        return self._decode(self._net.forward(), scale, (x0 - left / scale, y0 - top / scale))

    def _decode(self, output: np.ndarray, scale: float, origin) -> list[Detection]:
        labels = self._shape.labels
        if output.ndim != 3 or output.shape[1] != 4 + len(labels):
            raise ValueError(f"모델 출력 {output.shape}이 클래스 {len(labels)}개와 맞지 않습니다. "
                             "config.toml의 [shape] labels를 확인하세요")
        rows = output[0].T
        classes = rows[:, 4:].argmax(axis=1)
        scores = rows[np.arange(len(rows)), 4 + classes]
        keep = scores >= self._shape.confidence
        rows, classes, scores = rows[keep], classes[keep], scores[keep]
        if not len(rows):
            return []
        corner, wh = rows[:, :2] - rows[:, 2:4] / 2, rows[:, 2:4]
        # 물품 하나가 두 종류로 잡히지 않도록 종류와 상관없이 겹침을 없앤다.
        chosen = cv2.dnn.NMSBoxes(np.hstack([corner, wh]).tolist(), scores.tolist(),
                                  self._shape.confidence, self._shape.overlap)
        result = []
        for i in np.asarray(chosen).ravel():
            x, y = corner[i] / scale + origin
            w, h = wh[i] / scale
            result.append(Detection(labels[classes[i]], float(scores[i]),
                                    (float(x), float(y), float(x + w), float(y + h))))
        return result


def create_recognizer(config: Config) -> ShapeRecognizer | Recognizer:
    """설정한 방식의 인식기. 형태 방식인데 모델 파일이 없으면 FileNotFoundError."""
    return ShapeRecognizer(config) if config.method == "shape" else Recognizer(config)
