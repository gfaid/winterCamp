"""형태 인식 학습용 사진을 찍는다.

"원본 영상은 저장하지 않는다"(N1-03)의 예외이므로 이 명령을 직접 실행할 때만 저장하고,
전체 화면이 아니라 모델에 넣는 선반 부분만 남긴다. 사람이 나오지 않게 찍어야 한다.
"""

import logging
import re
import time
from pathlib import Path

import cv2

from .recognition import ShelfReader
from .shape import crop_shelf

log = logging.getLogger(__name__)


def capture(reader: ShelfReader, camera, output: Path, session: str, count: int,
            interval: float, clock=time.monotonic, sleep=time.sleep) -> list[Path]:
    """모서리 마커가 모두 보일 때만 interval초마다 한 장씩, count장을 저장한다."""
    if not re.fullmatch(r"[A-Za-z0-9-]+", session):
        raise ValueError("회차 이름에는 영문, 숫자, -만 쓸 수 있습니다")
    folder = output / session
    if folder.exists() and any(folder.iterdir()):
        raise ValueError(f"이미 찍은 회차입니다. 다른 이름을 쓰세요: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    next_at, failures, blocked = clock(), 0, False
    while len(saved) < count:
        frame = camera.read()
        if frame is None:
            failures += 1
            if failures > 50:
                raise RuntimeError("카메라를 읽을 수 없어 촬영을 멈춥니다")
            sleep(0.2)
            continue
        failures = 0
        if clock() < next_at:  # 쌓인 프레임은 읽어서 버린다
            continue
        shelf = crop_shelf(reader, frame)
        if shelf is None:
            if not blocked:
                log.warning("모서리 기준 마커가 모두 보일 때까지 기다립니다.")
            blocked = True
            continue
        blocked, next_at = False, clock() + interval
        path = folder / f"{session}_{len(saved) + 1:04d}.jpg"
        ok, data = cv2.imencode(".jpg", shelf, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise RuntimeError("사진을 저장할 수 없습니다")
        path.write_bytes(data.tobytes())
        saved.append(path)
        log.info("%d/%d %s", len(saved), count, path.name)
    return saved
