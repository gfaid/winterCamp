"""가상 화면을 MP4로 저장한다. 실제 카메라 영상에는 쓰지 않는다(N1-03)."""

from pathlib import Path

import cv2
import numpy as np


class Video:
    def __init__(self, path: Path, fps: float, size: tuple[int, int]):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        # Windows에서는 어디서나 재생되는 H.264로, 안 되면 MPEG-4로 저장한다.
        self._writer = cv2.VideoWriter(
            str(path), cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"H264"), fps, size)
        self.codec = "H.264"
        if not self._writer.isOpened():
            self._writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
            self.codec = "MPEG-4"
        if not self._writer.isOpened():
            raise RuntimeError(f"영상 파일을 만들 수 없습니다: {path}")

    def write(self, frame: np.ndarray) -> None:
        self._writer.write(frame)

    def close(self) -> None:
        self._writer.release()
