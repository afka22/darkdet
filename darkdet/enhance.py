"""Enhancement citra gelap: CLAHE (kanal L), Zero-DCE++, dan mode Otomatis (adaptif berbasis kecerahan)."""
import time
import cv2
import numpy as np

from .config import WEIGHTS_DIR, load_summary, policy_for


def apply_clahe(img_bgr, clip=2.0, tile=8):
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(int(tile), int(tile))).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def brightness(img_bgr):
    """Rata-rata kanal L (0–255), dihitung pada versi kecil supaya cepat (<1 ms)."""
    h, w = img_bgr.shape[:2]
    s = 160 / max(h, w)
    small = cv2.resize(img_bgr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else img_bgr
    return float(cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[:, :, 0].mean())


def resize_max(img, max_side=640):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


class Enhancer:
    def __init__(self, summary=None, zdce_weights=None, device='cpu'):
        self.summary = summary or load_summary()
        c = self.summary['clahe']
        self.clip, self.tile = float(c['clipLimit']), int(c['tileGridSize'])
        self.edges = list(self.summary['auto']['bin_edges'])
        self.bin_names = list(self.summary['auto']['bin_names'])
        self.zdce_weights = zdce_weights or (WEIGHTS_DIR / 'zerodce_epoch99.pth')
        self.device = device
        self._zdce = None

    @property
    def zdce(self):
        if self._zdce is None:
            from .zerodce import ZeroDCE
            self._zdce = ZeroDCE(self.zdce_weights, self.device)
        return self._zdce

    def bin_of(self, b):
        return int(np.searchsorted(self.edges, b, side='right'))

    def choose(self, b, variant):
        """Mode Otomatis: tingkat kecerahan -> skenario terbaik (dipilih dari data validasi saat penelitian)."""
        return policy_for(self.summary, variant)[self.bin_of(b)]

    def __call__(self, img_bgr, mode='auto', variant='yolo11n'):
        t0 = time.perf_counter()
        b = brightness(img_bgr)
        used = self.choose(b, variant) if mode == 'auto' else mode
        if used == 'clahe':
            out = apply_clahe(img_bgr, self.clip, self.tile)
        elif used == 'zerodce':
            out = self.zdce(img_bgr)
        else:
            out = img_bgr
        return dict(image=out, used=used, brightness=b, level=self.bin_names[self.bin_of(b)],
                    t_enh=(time.perf_counter() - t0) * 1000)
