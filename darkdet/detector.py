"""Detektor YOLOv11 untuk tiap skenario enhancement.

Model hasil penelitian: weights/{varian}_{skenario}.pt (mis. yolo11n_clahe.pt).
Bila belum ada, dipakai YOLOv11n pralatih COCO: ke-12 kelas ExDark semuanya ada di COCO,
sehingga aplikasi tetap bisa dipakai sebelum bundel hasil pelatihan dipasang.
"""
import shutil
import threading
import time
from pathlib import Path

import numpy as np

from .config import CLASSES, SCENARIOS, WEIGHTS_DIR

# COCO id -> nama kelas ExDark
COCO_TO_EXDARK = {1: 'bicycle', 8: 'boat', 39: 'bottle', 5: 'bus', 2: 'car', 15: 'cat', 56: 'chair',
                  41: 'cup', 16: 'dog', 3: 'motorbike', 0: 'people', 60: 'table'}


def trained_variants():
    return [v for v in ('yolo11n', 'yolo11s') if all((WEIGHTS_DIR / f'{v}_{s}.pt').exists() for s in SCENARIOS)]


def backend_available(backend):
    try:
        if backend == 'onnx':
            import onnxruntime  # noqa: F401
        elif backend == 'openvino':
            import openvino  # noqa: F401
        return True
    except Exception:
        return False


class Detector:
    def __init__(self):
        self._models, self._locks = {}, {}
        self.trained = trained_variants()

    @property
    def fallback(self):
        return not self.trained

    def weight_path(self, variant, scenario):
        if self.fallback:
            return WEIGHTS_DIR / 'yolo11n.pt', 'coco'
        if variant not in self.trained:
            variant = self.trained[0]
        return WEIGHTS_DIR / f'{variant}_{scenario}.pt', 'exdark'

    def _export(self, pt, backend, imgsz):
        from ultralytics import YOLO
        out_dir = WEIGHTS_DIR / 'export'
        out_dir.mkdir(exist_ok=True)
        if backend == 'onnx':
            dst = out_dir / f'{pt.stem}_{imgsz}.onnx'
            if not dst.exists():
                p = YOLO(str(pt)).export(format='onnx', imgsz=imgsz, dynamic=False, simplify=False, verbose=False)
                shutil.move(p, dst)
            return dst
        dst = out_dir / f'{pt.stem}_{imgsz}_openvino_model'
        if not dst.exists():
            p = YOLO(str(pt)).export(format='openvino', imgsz=imgsz, half=False, verbose=False)
            shutil.move(p, dst)
        return dst

    def get(self, variant, scenario, backend='pytorch', imgsz=640):
        from ultralytics import YOLO
        pt, kind = self.weight_path(variant, scenario)
        key = (str(pt), backend, imgsz if backend != 'pytorch' else 0)
        if key not in self._models:
            path = pt if backend == 'pytorch' else self._export(pt, backend, imgsz)
            self._models[key] = (YOLO(str(path), task='detect'), kind)
            self._locks[key] = threading.Lock()
        return self._models[key], self._locks[key]

    def detect(self, img_bgr, variant, scenario, conf=0.25, imgsz=640, backend='pytorch'):
        (model, kind), lock = self.get(variant, scenario, backend, imgsz)
        t0 = time.perf_counter()
        with lock:
            r = model.predict(img_bgr, imgsz=imgsz, conf=conf, iou=0.7, verbose=False, device='cpu',
                              classes=list(COCO_TO_EXDARK) if kind == 'coco' else None)[0]
        t = (time.perf_counter() - t0) * 1000
        b = r.boxes
        xyxy = b.xyxy.cpu().numpy() if len(b) else np.zeros((0, 4))
        confs = b.conf.cpu().numpy() if len(b) else np.zeros(0)
        cls = b.cls.cpu().numpy().astype(int) if len(b) else np.zeros(0, int)
        names = [COCO_TO_EXDARK.get(c, str(c)) if kind == 'coco' else CLASSES[c] for c in cls]
        return dict(xyxy=xyxy, conf=confs, names=names, t_det=t, kind=kind)
