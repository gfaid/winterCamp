"""웹캠에서 프레임을 읽는다. 끊기면 다시 연결한다. 영상은 저장하지 않는다."""

import logging
import time

import cv2
import numpy as np

from .config import Camera as CameraConfig

log = logging.getLogger(__name__)


class Camera:
    def __init__(self, config: CameraConfig, open_capture=cv2.VideoCapture, clock=time.monotonic):
        self._config, self._open, self._clock = config, open_capture, clock
        self._capture = None
        self._retry_at = 0.0
        self._reported = False

    def read(self) -> np.ndarray | None:
        """프레임을 돌려준다. 연결이 끊긴 동안은 None이다."""
        if self._capture is None and not self._connect():
            return None
        ok, frame = self._capture.read()
        if ok:
            return frame
        self.close()
        self._lost()
        return None

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def _connect(self) -> bool:
        if self._clock() < self._retry_at:
            return False
        capture = self._open(self._config.index)
        if not capture.isOpened():
            capture.release()
            self._lost()
            return False
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._config.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._config.height)
        self._capture, self._reported = capture, False
        log.info("카메라 %d번 연결: %dx%d", self._config.index,
                 capture.get(cv2.CAP_PROP_FRAME_WIDTH), capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return True

    def _lost(self) -> None:
        self._retry_at = self._clock() + self._config.reconnect_seconds
        if not self._reported:
            log.warning("카메라 %d번을 읽을 수 없습니다. 판정을 멈추고 다시 연결합니다.",
                        self._config.index)
            self._reported = True
