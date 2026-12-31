# -*- coding: utf-8 -*-
"""邮编检测结果入库（SQLite）

表 detections：每次检测一行，图片落盘在 data/uploads/，库文件 data/postal.db。
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "postal.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS detections (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT NOT NULL,
    image_path  TEXT NOT NULL,
    code        TEXT NOT NULL,
    province    TEXT NOT NULL,
    city        TEXT,
    confidence  REAL,
    n_digits    INTEGER,
    boxes       TEXT
);
CREATE INDEX IF NOT EXISTS idx_code ON detections(code);
CREATE INDEX IF NOT EXISTS idx_created ON detections(created_at);
"""


def connect() -> sqlite3.Connection:
    DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB)
    conn.executescript(SCHEMA)
    return conn


def save(image_path: str, code: str, province: str, city: str,
         confidence: float, boxes: list) -> int:
    with connect() as conn:
        cur = conn.execute(
            "INSERT INTO detections(created_at, image_path, code, province, city, "
            "confidence, n_digits, boxes) VALUES (?,?,?,?,?,?,?,?)",
            (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), image_path, code, province,
             city, round(float(confidence), 4), len(boxes),
             json.dumps([[str(b[0]), round(float(b[2]), 1), round(float(b[3]), 1),
                          round(float(b[4]), 1), round(float(b[5]), 1)] for b in boxes],
                        ensure_ascii=False)))
        return int(cur.lastrowid)


def query(code: str = "", province: str = "", limit: int = 200):
    sql = "SELECT id, created_at, code, province, city, confidence, n_digits, image_path " \
          "FROM detections WHERE 1=1"
    args = []
    if code:
        sql += " AND code LIKE ?"
        args.append(f"%{code}%")
    if province:
        sql += " AND province = ?"
        args.append(province)
    sql += " ORDER BY id DESC LIMIT ?"
    args.append(limit)
    cols = ["id", "created_at", "code", "province", "city", "confidence", "n_digits", "image_path"]
    with connect() as conn:
        rows = conn.execute(sql, args).fetchall()
    return [dict(zip(cols, r)) for r in rows]


def stats():
    with connect() as conn:
        total = conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
        by_prov = conn.execute(
            "SELECT province, COUNT(*) c FROM detections GROUP BY province ORDER BY c DESC"
        ).fetchall()
        avg = conn.execute("SELECT AVG(confidence) FROM detections").fetchone()[0]
    return {"total": total, "by_province": by_prov, "avg_conf": avg or 0.0}
