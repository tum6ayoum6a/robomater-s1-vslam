"""Session-local, durable sensor evidence anchored to optimized camera frames.

Grid cells are derived data. This journal retains local metric observations, not
old raster images; rebuilding therefore does not repeatedly resample a grid.
"""

import io
import math
import sqlite3
import time
from pathlib import Path

import numpy as np
from obstacle_grid import ObstacleGrid


def se2(pose):
    x, y, yaw = np.asarray(pose, dtype=float)
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, x], [s, c, y], [0.0, 0.0, 1.0]])


def planar(transform):
    return np.array(
        [transform[0, 3], transform[1, 3], math.atan2(transform[1, 0], transform[0, 0])]
    )


class ObservationHistory:
    def __init__(self, path, max_bytes=256 * 1024**2):
        if max_bytes <= 0:
            raise ValueError("Positive history storage limit required")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS evidence (id INTEGER PRIMARY KEY, kind TEXT NOT NULL, stamp REAL NOT NULL, anchor REAL NOT NULL, relative BLOB NOT NULL, payload BLOB NOT NULL)"
        )
        self.db.execute("CREATE UNIQUE INDEX IF NOT EXISTS evidence_frame ON evidence(kind,stamp)")
        self.db.commit()
        self.max_bytes = max_bytes
        self.bytes = self.db.execute(
            "SELECT COALESCE(SUM(LENGTH(relative)+LENGTH(payload)),0) FROM evidence"
        ).fetchone()[0]
        self.count = self.db.execute("SELECT COUNT(*) FROM evidence").fetchone()[0]
        self.full = False
        self.last_commit = time.monotonic()
        self.last_body = None

    def append(self, kind, stamp, anchor_stamp, anchor_pose, sensor_pose, payload):
        if (
            kind not in ("body", "camera", "tof")
            or not np.isfinite(
                np.r_[stamp, anchor_stamp, anchor_pose, sensor_pose, np.asarray(payload).ravel()]
            ).all()
        ):
            raise ValueError("Invalid sensor evidence")
        relative = np.linalg.inv(se2(anchor_pose)) @ se2(sensor_pose)
        data = io.BytesIO()
        np.savez_compressed(data, values=np.asarray(payload, dtype=np.float32))
        blob = data.getvalue()
        cost = relative.nbytes + len(blob)
        if self.bytes + cost > self.max_bytes:
            self.full = True
            return False  # Never evict accepted evidence or add an unrebuildable observation.
        result = self.db.execute(
            "INSERT OR IGNORE INTO evidence(kind,stamp,anchor,relative,payload) VALUES (?,?,?,?,?)",
            (kind, float(stamp), float(anchor_stamp), relative.astype("<f8").tobytes(), blob),
        )
        if not result.rowcount:
            return False
        self.count += 1
        self.bytes += cost
        if time.monotonic() - self.last_commit > 1:
            self.flush()
        return True

    def flush(self):
        self.db.commit()
        self.last_commit = time.monotonic()

    def close(self):
        self.flush()
        self.db.close()

    def backup(self, path):
        self.flush()
        target = sqlite3.connect(path)
        try:
            self.db.backup(target)
        finally:
            target.close()

    def rebuild(self, anchors, *, resolution=0.05, size=20.0, tof_enabled=False):
        return Rebuild(self, anchors, resolution, size, tof_enabled)

    @staticmethod
    def apply(grid, kind, sensor, payload, tof_enabled):
        pose = [sensor[0, 2], sensor[1, 2], math.atan2(sensor[1, 0], sensor[0, 0])]
        if kind == "body":
            grid.footprint(*pose)
        elif kind == "tof":
            if tof_enabled:
                grid.range_arc(*pose, *np.asarray(payload).ravel())
        elif kind == "camera":
            values = np.asarray(payload)
            if not len(values):
                return
            world = values[:, :2] @ sensor[:2, :2].T + sensor[:2, 2]
            cells = np.floor((world - grid.origin) / grid.resolution).astype(int)
            labels = values[:, 2]
            if values.shape[1] >= 5:
                # Rasterize the retained measurement patches, not just centres.
                # Rotating a lattice of centres alone creates checkerboard holes.
                offsets = np.array([(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)])
                candidates = cells[:, None, :] + offsets
                delta = grid.origin + (candidates + 0.5) * grid.resolution - world[:, None, :]
                theta = pose[2] + values[:, 3]
                c, s = np.cos(theta)[:, None], np.sin(theta)[:, None]
                bx = c * delta[:, :, 0] + s * delta[:, :, 1]
                by = -s * delta[:, :, 0] + c * delta[:, :, 1]
                inside = (abs(bx) <= values[:, 4, None] / 2 + 1e-7) & (
                    abs(by) <= values[:, 4, None] / 2 + 1e-7
                )
                labels = np.broadcast_to(labels[:, None], inside.shape)[inside]
                cells = candidates[inside]
            keep = ((cells >= 0) & (cells < grid.n)).all(axis=1)
            cells, labels = cells[keep], labels[keep]
            # Several original samples may land in one new cell. A blocked ray wins.
            indices = cells[:, 1] * grid.n + cells[:, 0]
            unique = np.unique(indices)
            blocked = np.isin(unique, indices[labels < 0])
            free = np.isin(unique, indices[labels > 0]) & ~blocked
            grid.camera_observation(
                unique // grid.n, unique % grid.n, free, sensor[:2, 2], blocked=blocked
            )
        else:
            raise ValueError("Unknown observation kind")


class Rebuild:
    def __init__(self, journal, anchors, resolution, size, tof_enabled):
        self.grid = ObstacleGrid(size=size, resolution=resolution)
        self.anchors = anchors
        required = {row[0] for row in journal.db.execute("SELECT DISTINCT anchor FROM evidence")}
        self.missing = required - anchors.keys()
        self.total = journal.count
        self.processed = 0
        self.tof_enabled = tof_enabled
        # A fixed high-water mark makes the rebuild atomic even if new rows exist later.
        self.cursor = journal.db.execute(
            "SELECT kind,anchor,relative,payload FROM evidence WHERE id <= (SELECT MAX(id) FROM evidence) ORDER BY stamp,id"
        )
        self.done = False

    def step(self, budget_s=0.015, max_records=40):
        if self.missing:
            return False
        deadline = time.monotonic() + budget_s
        for _ in range(max_records):
            row = self.cursor.fetchone()
            if row is None:
                self.done = True
                return True
            kind, anchor, relative, blob = row
            sensor = se2(self.anchors[anchor]) @ np.frombuffer(relative, dtype="<f8").reshape(3, 3)
            with np.load(io.BytesIO(blob), allow_pickle=False) as values:
                ObservationHistory.apply(
                    self.grid, kind, sensor, values["values"], self.tof_enabled
                )
            self.processed += 1
            if time.monotonic() >= deadline:
                break
        return False
