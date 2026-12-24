"""저장: 확정된 사건을 SQLite에 반영하고 재고를 계산한다. 인식 방법은 알지 못한다.

선반은 배열 [층 수 + 1]이다. 1~N번은 층 목록이고 마지막은 예외 목록이다.
층 목록은 칸 수만큼의 노드(shelf_node)를 항상 갖고, 예외 목록(exception_node)은
다른 층에 놓인 물품만큼 노드를 갖는다. 노드는 next_id로 이어진다.
"""

import sqlite3
from collections.abc import Sequence
from contextlib import closing
from datetime import datetime
from pathlib import Path

from .config import Config
from .judge import Event, EventType, Position
from .layout import Placed, arrange

SCHEMA = """
CREATE TABLE IF NOT EXISTS item_kind (          -- 물품 종류
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    total INTEGER NOT NULL                      -- 총 보유 수
);
CREATE TABLE IF NOT EXISTS item (               -- 물품
    marker_id INTEGER PRIMARY KEY,
    kind_id INTEGER NOT NULL REFERENCES item_kind(id),
    status TEXT CHECK (status IN ('보관', '대여', '예외')),  -- NULL: 아직 확인 전
    floor INTEGER,                              -- 현재 층
    slot INTEGER,                               -- 현재 칸. 들어갈 칸이 없으면 비움
    seen_slot INTEGER,                          -- 카메라가 읽은 칸
    placed_at TEXT
);
CREATE TABLE IF NOT EXISTS shelf_array (        -- 배열. 마지막 원소가 예외 목록
    idx INTEGER PRIMARY KEY,
    role TEXT NOT NULL CHECK (role IN ('층', '예외')),
    head_id INTEGER                             -- 첫 노드(층: shelf_node, 예외: exception_node)
);
CREATE TABLE IF NOT EXISTS shelf_node (         -- 칸 = 층 목록의 노드
    id INTEGER PRIMARY KEY,
    floor INTEGER NOT NULL,
    slot INTEGER NOT NULL,
    kind_id INTEGER REFERENCES item_kind(id),   -- 지정 종류. 예외여도 바뀌지 않음. 비면 지정 없음
    marker_id INTEGER UNIQUE,                   -- 이 노드의 지정 종류 물품
    is_exception INTEGER NOT NULL DEFAULT 0,
    exception_marker_id INTEGER,                -- 예외일 때 실제 놓인 물품
    next_id INTEGER,
    UNIQUE (floor, slot)
);
CREATE TABLE IF NOT EXISTS exception_node (     -- 예외 목록의 노드
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    marker_id INTEGER NOT NULL UNIQUE,
    floor INTEGER NOT NULL,                     -- 잘못 놓인 층
    seen_slot INTEGER NOT NULL,                 -- 잘못 놓인 칸(카메라 기준)
    home_floor INTEGER NOT NULL,                -- 돌아가야 할 층
    is_overflow INTEGER NOT NULL,               -- 빈 칸이 아닌 곳에 놓인 초과 반납
    placed_at TEXT NOT NULL,
    next_id INTEGER
);
CREATE TABLE IF NOT EXISTS loan (               -- 대여 기록
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    marker_id INTEGER NOT NULL,
    rented_at TEXT NOT NULL,
    rented_estimated INTEGER NOT NULL,          -- 1: 관측하지 못한 사이에 일어난 추정 시각
    returned_at TEXT,
    returned_estimated INTEGER
);
CREATE UNIQUE INDEX IF NOT EXISTS open_loan ON loan(marker_id) WHERE returned_at IS NULL;
"""


def to_text(at: float) -> str:
    return datetime.fromtimestamp(at).astimezone().isoformat(timespec="milliseconds")


class Store:
    def __init__(self, config: Config, path: str | Path | None = None):
        self._config = config
        path = Path(path or config.database)
        path.parent.mkdir(parents=True, exist_ok=True)
        # 잠겨 있으면 빨리 포기하고 다음 프레임에 다시 시도한다(3초 안 반영).
        self._db = sqlite3.connect(path, timeout=0.5)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode = WAL")  # 2차의 앱이 읽는 동안에도 쓸 수 있게
        # 층 목록은 시작할 때마다 새로 만든다. 지정 없는 칸을 둘 수 없던 예전 표만 지운다.
        if any(r["name"] == "kind_id" and r["notnull"]
               for r in self._db.execute("PRAGMA table_info(shelf_node)")):
            self._db.execute("DROP TABLE shelf_node")
        self._db.executescript(SCHEMA)
        with self._db:
            self._sync_config()
            self._rearrange()

    def close(self) -> None:
        self._db.close()

    # 쓰기 ---------------------------------------------------------------

    def apply(self, events: Sequence[Event]) -> None:
        """사건을 한 트랜잭션으로 반영한다. 실패하면 아무것도 바뀌지 않는다."""
        with self._db:
            for event in sorted(events, key=lambda e: (e.at, e.marker_id)):
                self._apply_one(event)
            self._rearrange()

    def _apply_one(self, event: Event) -> None:
        at, estimated = to_text(event.at), int(event.estimated)
        if event.type is EventType.RENTED:
            self._db.execute(
                "INSERT INTO loan (marker_id, rented_at, rented_estimated) VALUES (?, ?, ?)",
                (event.marker_id, at, estimated),
            )
            self._db.execute(
                "UPDATE item SET status = '대여', floor = NULL, slot = NULL,"
                " seen_slot = NULL, placed_at = NULL WHERE marker_id = ?",
                (event.marker_id,),
            )
            return
        if event.type is EventType.RETURNED:
            self._db.execute(
                "UPDATE loan SET returned_at = ?, returned_estimated = ?"
                " WHERE marker_id = ? AND returned_at IS NULL",
                (at, estimated, event.marker_id),
            )
        floor, slot = event.position
        # 보관인지 예외인지는 _rearrange가 정한다.
        self._db.execute(
            "UPDATE item SET status = '보관', floor = ?, seen_slot = ?, placed_at = ?"
            " WHERE marker_id = ?",
            (floor, slot, at, event.marker_id),
        )

    def _rearrange(self) -> None:
        """현재 놓인 물품에 맞춰 층 목록과 예외 목록을 다시 잇는다."""
        kinds = {m: k for k in self._config.kinds for m in k.marker_ids}
        placed = [
            Placed(r["marker_id"], kinds[r["marker_id"]].floor, r["floor"], r["seen_slot"],
                   r["placed_at"], kinds[r["marker_id"]].slots)
            for r in self._db.execute("SELECT * FROM item WHERE floor IS NOT NULL")
        ]
        layout = arrange(placed, self._config.shelf.slots)

        self._db.execute(
            "UPDATE shelf_node SET marker_id = NULL, is_exception = 0, exception_marker_id = NULL"
        )
        for (floor, slot), marker_id in layout.nodes.items():
            self._db.execute(
                "UPDATE shelf_node SET marker_id = ? WHERE floor = ? AND slot = ?",
                (marker_id, floor, slot),
            )
        for (floor, slot), marker_id in layout.intruders.items():
            self._db.execute(
                "UPDATE shelf_node SET is_exception = 1, exception_marker_id = ?"
                " WHERE floor = ? AND slot = ?",
                (marker_id, floor, slot),
            )
        for item in placed:
            status = "예외" if item.marker_id in layout.exceptions else "보관"
            self._db.execute(
                "UPDATE item SET status = ?, slot = ? WHERE marker_id = ?",
                (status, layout.slots[item.marker_id], item.marker_id),
            )

        # 남아 있는 예외 노드는 id를 유지하고, 새 예외는 목록 끝에 붙는다.
        for row in self._db.execute("SELECT marker_id FROM exception_node").fetchall():
            if row["marker_id"] not in layout.exceptions:
                self._db.execute("DELETE FROM exception_node WHERE marker_id = ?", tuple(row))
        by_id = {i.marker_id: i for i in placed}
        for marker_id in layout.exceptions:
            item = by_id[marker_id]
            values = (
                item.floor, item.seen_slot, item.home_floor,
                int(layout.slots[marker_id] is None), item.placed_at, marker_id,
            )
            changed = self._db.execute(
                "UPDATE exception_node SET floor = ?, seen_slot = ?, home_floor = ?,"
                " is_overflow = ?, placed_at = ? WHERE marker_id = ?", values,
            ).rowcount
            if not changed:
                self._db.execute(
                    "INSERT INTO exception_node"
                    " (floor, seen_slot, home_floor, is_overflow, placed_at, marker_id)"
                    " VALUES (?, ?, ?, ?, ?, ?)", values,
                )
        self._db.execute(
            "UPDATE exception_node SET next_id ="
            " (SELECT MIN(n.id) FROM exception_node n WHERE n.id > exception_node.id)"
        )
        self._db.execute(
            "UPDATE shelf_array SET head_id = (SELECT MIN(id) FROM exception_node)"
            " WHERE role = '예외'"
        )

    def _sync_config(self) -> None:
        """설정의 물품과 선반을 DB에 등록한다. 물품의 상태와 대여 기록은 유지한다."""
        config, db = self._config, self._db
        for kind in config.kinds:
            db.execute(
                "INSERT INTO item_kind (name, total) VALUES (?, ?)"
                " ON CONFLICT (name) DO UPDATE SET total = excluded.total",
                (kind.name, len(kind.marker_ids)),
            )
            for marker_id in kind.marker_ids:
                db.execute(
                    "INSERT INTO item (marker_id, kind_id)"
                    " VALUES (?, (SELECT id FROM item_kind WHERE name = ?))"
                    " ON CONFLICT (marker_id) DO UPDATE SET kind_id = excluded.kind_id",
                    (marker_id, kind.name),
                )
        # 설정에서 빠진 물품은 목록에서만 지운다. 대여 기록은 남는다.
        for row in db.execute("SELECT marker_id FROM item").fetchall():
            if row["marker_id"] not in config.item_ids:
                db.execute("DELETE FROM item WHERE marker_id = ?", tuple(row))
        # 뺐다가 다시 등록한 물품에 끝나지 않은 대여가 있으면 이어서 쓴다.
        db.execute(
            "UPDATE item SET status = '대여' WHERE status IS NULL"
            " AND marker_id IN (SELECT marker_id FROM loan WHERE returned_at IS NULL)"
        )
        # 선반이 작아져 없어진 자리의 물품은 다시 확인한다.
        db.execute(
            "UPDATE item SET status = NULL, floor = NULL, slot = NULL, seen_slot = NULL,"
            " placed_at = NULL WHERE floor > ? OR seen_slot > ?",
            (config.shelf.floors, config.shelf.slots),
        )

        db.execute("DELETE FROM shelf_node")
        db.execute("DELETE FROM shelf_array")
        slots = config.shelf.slots
        designated = config.designated
        for floor in range(1, config.shelf.floors + 1):
            first = (floor - 1) * slots + 1
            db.execute("INSERT INTO shelf_array VALUES (?, '층', ?)", (floor, first))
            for slot in range(1, slots + 1):
                node, kind = first + slot - 1, designated.get((floor, slot))
                db.execute(
                    "INSERT INTO shelf_node (id, floor, slot, kind_id, next_id)"
                    " VALUES (?, ?, ?, (SELECT id FROM item_kind WHERE name = ?), ?)",
                    (node, floor, slot, kind and kind.name, node + 1 if slot < slots else None),
                )
        db.execute("INSERT INTO shelf_array VALUES (?, '예외', NULL)", (config.shelf.floors + 1,))
        db.execute(
            "DELETE FROM item_kind WHERE id NOT IN (SELECT kind_id FROM item)"
            " AND id NOT IN (SELECT kind_id FROM shelf_node WHERE kind_id IS NOT NULL)"
        )

    # 읽기 ---------------------------------------------------------------

    def saved_state(self) -> tuple[dict[int, Position], list[int]]:
        """판정 모듈을 다시 시작할 때 쓸 (보관 위치, 대여 중) 상태. 대여는 먼저 나간 순서다."""
        stored, rented = {}, []
        out = {x["marker_id"]: (x["rented_at"], x["id"]) for x in self._rows(
            "SELECT * FROM loan WHERE returned_at IS NULL")}
        for row in self._rows("SELECT * FROM item"):
            if row["status"] == "대여":
                rented.append(row["marker_id"])
            elif row["status"]:
                stored[row["marker_id"]] = (row["floor"], row["seen_slot"])
        return stored, sorted(rented, key=lambda m: out.get(m, ("", 0)))

    def inventory(self) -> list[dict]:
        """종류별 수량. 보관에는 예외도 들어간다. 확인 전은 첫 실행 직후에만 있다."""
        return self._rows("""
            SELECT k.name AS kind, k.total AS total,
                   COALESCE(SUM(i.status IN ('보관', '예외')), 0) AS stored,
                   COALESCE(SUM(i.status = '대여'), 0) AS rented,
                   COALESCE(SUM(i.status = '예외'), 0) AS misplaced,
                   COALESCE(SUM(i.marker_id IS NOT NULL AND i.status IS NULL), 0) AS unknown
            FROM item_kind k LEFT JOIN item i ON i.kind_id = k.id
            GROUP BY k.id ORDER BY MIN(i.marker_id)""")

    def array(self, idx: int) -> list[dict]:
        """배열의 idx번 목록을 head부터 next_id를 따라 읽는다."""
        head = self._rows("SELECT role, head_id FROM shelf_array WHERE idx = ?", idx)[0]
        table = "shelf_node" if head["role"] == "층" else "exception_node"
        nodes, node_id = [], head["head_id"]
        while node_id is not None:
            node = self._rows(f"SELECT * FROM {table} WHERE id = ?", node_id)[0]
            nodes.append(node)
            node_id = node["next_id"]
        return nodes

    def exceptions(self) -> list[dict]:
        return self.array(self._config.shelf.floors + 1)

    def floor_items(self, floor: int) -> list[int]:
        """그 층에 실제로 있는 모든 물품. 지정 물품, 칸을 못 받은 지정 물품, 예외 물품 순서다."""
        return [n["marker_id"] for n in self.array(floor) if n["marker_id"] is not None] + [
            r["marker_id"] for r in self._rows(
                "SELECT marker_id FROM item WHERE status = '보관' AND slot IS NULL AND floor = ?"
                " ORDER BY placed_at, marker_id", floor)
        ] + [
            n["marker_id"] for n in self.exceptions() if n["floor"] == floor
        ]

    def item(self, marker_id: int) -> dict:
        return self._rows("SELECT * FROM item WHERE marker_id = ?", marker_id)[0]

    def loans(self, marker_id: int | None = None) -> list[dict]:
        if marker_id is None:
            return self._rows("SELECT * FROM loan ORDER BY id")
        return self._rows("SELECT * FROM loan WHERE marker_id = ? ORDER BY id", marker_id)

    def _rows(self, sql: str, *args) -> list[dict]:
        with closing(self._db.execute(sql, args)) as cursor:
            return [dict(r) for r in cursor]
