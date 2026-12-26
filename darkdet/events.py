"""Fitur CCTV: pencatatan event (kelas yang dipantau terdeteksi) + snapshot, dan perekam video hasil."""
import csv
import time
from datetime import datetime
from pathlib import Path

import cv2

from .config import EVENTS_DIR


class EventLogger:
    """Menyimpan snapshot ber-timestamp dan baris log CSV saat kelas yang dipantau muncul.

    `cooldown` (detik) mencegah banjir event untuk objek yang sama yang terus terlihat.
    """

    FIELDS = ['waktu', 'sumber', 'kelas', 'jumlah', 'conf_maks', 'kecerahan', 'tingkat', 'mode', 'enhancement', 'snapshot']

    def __init__(self, watch, cooldown=5.0, min_conf=0.4, out_dir=None, source=''):
        self.watch = set(watch or [])
        self.cooldown, self.min_conf, self.source = float(cooldown), float(min_conf), source
        self.dir = Path(out_dir or EVENTS_DIR) / datetime.now().strftime('%Y%m%d')
        self.dir.mkdir(parents=True, exist_ok=True)
        self.csv = self.dir / 'log_event.csv'
        if not self.csv.exists():
            with open(self.csv, 'w', newline='', encoding='utf-8') as f:
                csv.writer(f).writerow(self.FIELDS)
        self._last = {}
        self.history = []

    def present(self, res):
        """Kelas yang dipantau dan terlihat di frame ini (conf >= min_conf)."""
        found = {}
        for n, c in zip(res['names'], res['conf']):
            if n in self.watch and c >= self.min_conf:
                found.setdefault(n, []).append(float(c))
        return found

    def update(self, res, frame_to_save):
        found = self.present(res)
        now = time.time()
        new = []
        for cls, confs in found.items():
            if now - self._last.get(cls, 0) < self.cooldown:
                continue
            self._last[cls] = now
            ts = datetime.now()
            snap = self.dir / f"{ts.strftime('%H%M%S_%f')[:-3]}_{cls}.jpg"
            cv2.imwrite(str(snap), frame_to_save, [cv2.IMWRITE_JPEG_QUALITY, 90])
            row = dict(waktu=ts.strftime('%Y-%m-%d %H:%M:%S'), sumber=self.source, kelas=cls, jumlah=len(confs),
                       conf_maks=round(max(confs), 3), kecerahan=round(res['brightness'], 1), tingkat=res['level'],
                       mode=res['mode'], enhancement=res['used'], snapshot=str(snap))
            with open(self.csv, 'a', newline='', encoding='utf-8') as f:
                csv.DictWriter(f, self.FIELDS).writerow(row)
            self.history.append(row)
            new.append(row)
        return found, new


class Recorder:
    """Perekam mp4 hasil anotasi (codec mp4v; dibuka dengan VLC / pemutar video biasa)."""

    def __init__(self, path, fps=15.0):
        self.path, self.fps, self.writer = Path(path), float(fps), None
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, frame):
        if self.writer is None:
            h, w = frame.shape[:2]
            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*'mp4v'), self.fps, (w, h))
            self.size = (w, h)
        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = cv2.resize(frame, self.size)
        self.writer.write(frame)

    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        return self.path
