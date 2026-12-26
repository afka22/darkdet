"""Membuat assets/hero.jpg: before/after (kiri citra gelap asli, kanan Zero-DCE++ + deteksi YOLOv11).

python tools/make_hero.py [path_citra]   (default: samples/people_2015_06402.jpg; hero saat ini dari ExDark/People/2015_06402.jpg resolusi asli)
"""
import sys
from pathlib import Path

import cv2
import numpy as np

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from darkdet import Pipeline  # noqa: E402
from darkdet.pipeline import draw_boxes  # noqa: E402

W, H = 1600, 640


def cover(img, w, h):
    s = max(w / img.shape[1], h / img.shape[0])
    img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_CUBIC)
    y0, x0 = (img.shape[0] - h) // 2, (img.shape[1] - w) // 2
    return img[y0:y0 + h, x0:x0 + w]


def main(src):
    img = cv2.imread(str(src), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    pipe = Pipeline()
    base = cover(img, W, H)
    enh = pipe.enhancer.zdce(base)
    det = pipe.detector.detect(enh, 'yolo11n', 'zerodce', conf=0.3, imgsz=640)
    det['names'] = det['names']
    right = draw_boxes(enh, det, thickness=3)
    out = base.copy()
    out[:, W // 2:] = right[:, W // 2:]
    # garis pemisah halus + gradasi gelap di atas agar judul terbaca
    cv2.line(out, (W // 2, 0), (W // 2, H), (255, 255, 255), 2, cv2.LINE_AA)
    hh = int(H * 0.62)
    grad = np.linspace(0.72, 0, hh)[:, None, None]
    out[:hh] = (out[:hh] * (1 - grad)).astype(np.uint8)
    dst = APP / 'assets' / 'hero.jpg'
    dst.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(dst), out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print('->', dst, len(det['names']), 'deteksi', det['names'])


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else APP / 'samples' / 'people_2015_06402.jpg')
