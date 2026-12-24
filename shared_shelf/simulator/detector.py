"""모의 탐지: 가상 선반이 아는 정답으로 탐지 결과를 만든다. 학습한 모델의 성능과는 관계가 없다."""

from ..config import Config
from ..shape import Detection
from .scene import Scene

VISIBLE = 0.5  # 물품이 이만큼은 보여야 탐지한 것으로 본다


class SceneDetector:
    def __init__(self, config: Config, scene: Scene):
        self._scene = scene
        self._labels = {m: k.label for k in config.kinds for m in k.marker_ids}

    def detect(self, image, region) -> list[Detection]:
        left, top, right, bottom = region
        result = []
        for marker_id, (box, visible) in self._scene.visible_items().items():
            x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            if visible >= VISIBLE and left <= x <= right and top <= y <= bottom:
                result.append(Detection(self._labels[marker_id], visible, box))
        return result
