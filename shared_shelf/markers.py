"""인쇄용 마커를 A4 300dpi PNG로 만든다."""

import struct
import zlib
from pathlib import Path

import cv2
import numpy as np

from .config import Config

DPI = 300
PAGE_MM = (210, 297)
MARGIN_MM = 15
HEADER_MM = 22
LABEL_MM = 8


def _px(mm: float) -> int:
    return round(mm * DPI / 25.4)


def make_sheets(config: Config, copies: int = 1) -> list[np.ndarray]:
    names = dict(zip(config.markers.corners, ("top-left", "top-right", "bottom-left", "bottom-right")))
    todo = [(m, k.marker_size_mm, f"ID {m} / floor {k.floor}")
            for k in config.kinds for m in k.marker_ids for _ in range(copies)]
    todo += [(m, config.markers.corner_size_mm, f"ID {m} {names[m]}") for m in config.markers.corners]
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, config.markers.dictionary))

    # 마커 둘레에는 흰 여백이 있어야 읽힌다. 자르는 선은 여백 바깥에 옅게 그린다.
    largest = max(size for _, size, _ in todo)
    cell_w, cell_h = largest * 4 / 3 + 6, largest * 4 / 3 + LABEL_MM + 4
    columns = int((PAGE_MM[0] - 2 * MARGIN_MM) // cell_w)
    rows = int((PAGE_MM[1] - 2 * MARGIN_MM - HEADER_MM) // cell_h)
    if columns < 1 or rows < 1:
        raise ValueError("마커가 A4보다 큽니다. 설정의 마커 크기를 줄이세요")

    sheets = []
    for start in range(0, len(todo), columns * rows):
        page = np.full((_px(PAGE_MM[1]), _px(PAGE_MM[0])), 255, np.uint8)
        _draw_ruler(page)
        for i, (marker_id, size, label) in enumerate(todo[start:start + columns * rows]):
            x = MARGIN_MM + (i % columns) * cell_w
            y = MARGIN_MM + HEADER_MM + (i // columns) * cell_h
            quiet, side = size / 6, _px(size)
            left, top = _px(x + quiet), _px(y + quiet)
            page[top:top + side, left:left + side] = cv2.aruco.generateImageMarker(
                dictionary, marker_id, side)
            cv2.rectangle(page, (_px(x), _px(y)),
                          (_px(x + size + 2 * quiet), _px(y + size + 2 * quiet)), 200, 1)
            cv2.putText(page, f"{label} ({size:g}mm)", (_px(x), _px(y + size + 2 * quiet + 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, 90, 2, cv2.LINE_AA)
        sheets.append(page)
    return sheets


def _draw_ruler(page: np.ndarray) -> None:
    left, y = _px(MARGIN_MM), _px(MARGIN_MM + 8)
    cv2.line(page, (left, y), (left + _px(100), y), 0, 2)
    for mm in range(0, 101, 10):
        cv2.line(page, (left + _px(mm), y - _px(2)), (left + _px(mm), y), 0, 2)
    cv2.putText(page, "Print at 100% (actual size). This line must be 100 mm.",
                (left, y + _px(6)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2, cv2.LINE_AA)


def write_sheets(config: Config, folder: str | Path, copies: int = 1) -> list[Path]:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for number, page in enumerate(make_sheets(config, copies), 1):
        path = folder / f"markers_{number}.png"
        path.write_bytes(_png(page))
        paths.append(path)
    return paths


def _png(page: np.ndarray) -> bytes:
    """실제 크기로 인쇄되도록 해상도 정보(pHYs)를 넣는다."""
    data = cv2.imencode(".png", page)[1].tobytes()
    per_metre = round(DPI / 0.0254)
    body = b"pHYs" + struct.pack(">IIB", per_metre, per_metre, 1)
    chunk = struct.pack(">I", 9) + body + struct.pack(">I", zlib.crc32(body))
    header_end = 8 + 25  # PNG 서명과 IHDR
    return data[:header_end] + chunk + data[header_end:]
