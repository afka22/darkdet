"""Pipeline lengkap: resize -> enhancement (CLAHE / Zero-DCE++ / otomatis) -> YOLOv11 -> overlay."""
import time
from collections import Counter, deque

import cv2
import numpy as np

from .config import CLASSES, MODE_LABEL, load_summary
from .detector import Detector
from .enhance import Enhancer, resize_max

# warna per kelas (BGR), kontras tinggi di citra gelap
_PALETTE = [(0, 215, 255), (255, 170, 0), (180, 105, 255), (0, 140, 255), (60, 220, 60), (255, 90, 200),
            (200, 200, 60), (90, 200, 255), (0, 255, 170), (255, 120, 120), (0, 255, 255), (170, 170, 255)]
COLORS = {c: _PALETTE[i] for i, c in enumerate(CLASSES)}


class Pipeline:
    def __init__(self, summary=None):
        self.summary = summary or load_summary()
        self.enhancer = Enhancer(self.summary)
        self.detector = Detector()
        self.max_side = int(self.summary.get('max_side', 640))

    def process(self, frame_bgr, variant='yolo11n', mode='auto', conf=0.25, imgsz=640, backend='pytorch',
                max_side=None):
        t0 = time.perf_counter()
        img = resize_max(frame_bgr, max_side or self.max_side)
        e = self.enhancer(img, mode, variant)
        d = self.detector.detect(e['image'], variant, e['used'], conf=conf, imgsz=imgsz, backend=backend)
        total = (time.perf_counter() - t0) * 1000
        return dict(original=img, enhanced=e['image'], used=e['used'], mode=mode, brightness=e['brightness'],
                    level=e['level'], t_enh=e['t_enh'], t_det=d['t_det'], t_total=total,
                    xyxy=d['xyxy'], conf=d['conf'], names=d['names'], kind=d['kind'],
                    counts=Counter(d['names']))


def draw_boxes(img, res, thickness=None):
    out = img.copy()
    h, w = out.shape[:2]
    th = thickness or max(1, round(max(h, w) / 400))
    fs = max(0.4, max(h, w) / 1300)
    for (x1, y1, x2, y2), c, n in zip(res['xyxy'].astype(int), res['conf'], res['names']):
        col = COLORS.get(n, (0, 255, 255))
        cv2.rectangle(out, (x1, y1), (x2, y2), col, th)
        label = f'{n} {c:.2f}'
        (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        y0 = max(tht + 4, y1)
        cv2.rectangle(out, (x1, y0 - tht - 4), (x1 + tw + 4, y0), col, -1)
        cv2.putText(out, label, (x1 + 2, y0 - 3), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def draw_hud(img, res, fps=None, alert=None, source=None):
    """Panel info ala CCTV: waktu, mode, kecerahan, FPS, jumlah objek, dan banner peringatan."""
    out = img
    h, w = out.shape[:2]
    fs = max(0.42, w / 1400)
    mode_txt = MODE_LABEL[res['mode']] + (f" -> {MODE_LABEL[res['used']]}" if res['mode'] == 'auto' else '')
    lines = [time.strftime('%d-%m-%Y %H:%M:%S') + (f'  |  {source}' if source else ''),
             f"Mode: {mode_txt}",
             f"Kecerahan L={res['brightness']:.0f} ({res['level']})",
             f"enh {res['t_enh']:.1f} ms | deteksi {res['t_det']:.1f} ms" + (f" | {fps:.1f} FPS" if fps else ''),
             'Objek: ' + (', '.join(f'{k} {v}' for k, v in sorted(res['counts'].items())) or '-')]
    lh = int(22 * fs / 0.5)
    box_w = int(max(cv2.getTextSize(l, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)[0][0] for l in lines) + 16)
    overlay = out.copy()
    cv2.rectangle(overlay, (6, 6), (6 + box_w, 12 + lh * len(lines)), (0, 0, 0), -1)
    out = cv2.addWeighted(overlay, 0.55, out, 0.45, 0)
    for i, l in enumerate(lines):
        cv2.putText(out, l, (14, 6 + lh * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
    if alert:
        bh = int(lh * 1.4)
        cv2.rectangle(out, (0, h - bh), (w, h), (0, 0, 200), -1)
        cv2.putText(out, f'PERINGATAN: {alert}', (12, h - int(bh * 0.3)), cv2.FONT_HERSHEY_SIMPLEX, fs * 1.15,
                    (255, 255, 255), 2, cv2.LINE_AA)
    return out


def render(res, view='enhanced', hud=True, fps=None, alert=None, source=None):
    base = res['enhanced'] if view == 'enhanced' else res['original']
    out = draw_boxes(base, res)
    return draw_hud(out, res, fps, alert, source) if hud else out


class FPSMeter:
    def __init__(self, n=30):
        self.t = deque(maxlen=n)

    def tick(self):
        self.t.append(time.perf_counter())
        return self.fps

    @property
    def fps(self):
        return (len(self.t) - 1) / (self.t[-1] - self.t[0]) if len(self.t) > 1 and self.t[-1] > self.t[0] else 0.0
