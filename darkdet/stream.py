"""Pembaca video live di thread terpisah: webcam, kamera HP (IP Webcam/DroidCam), CCTV RTSP, atau file video.

Thread selalu menyimpan frame TERBARU saja, sehingga bila deteksi lebih lambat dari kamera,
frame lama dibuang (tidak ada lag menumpuk) — perilaku yang dibutuhkan untuk pemantauan CCTV.
"""
import os
import threading
import time

import cv2

# RTSP lewat TCP lebih stabil daripada UDP di jaringan Wi-Fi
os.environ.setdefault('OPENCV_FFMPEG_CAPTURE_OPTIONS', 'rtsp_transport;tcp')


def parse_source(src):
    s = str(src).strip()
    return int(s) if s.isdigit() else s


def mask_url(src):
    """Sembunyikan user:password pada URL RTSP saat ditampilkan."""
    s = str(src)
    if os.path.isfile(s):
        return os.path.basename(s)
    if '://' in s and '@' in s:
        proto, rest = s.split('://', 1)
        return f"{proto}://***@{rest.split('@', 1)[1]}"
    return s


class VideoStream:
    def __init__(self, source, loop_file=True, reconnect=True):
        self.source = parse_source(source)
        self.is_file = isinstance(self.source, str) and os.path.isfile(self.source)
        self.loop_file, self.reconnect = loop_file, reconnect
        self.cap = None
        self.frame, self.frame_id, self.ok = None, 0, False
        self.error = None
        self.fps_in = 0.0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None

    def _open(self):
        if isinstance(self.source, int) and os.name == 'nt':
            cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)   # webcam Windows: buka lebih cepat
        else:
            cap = cv2.VideoCapture(self.source)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def start(self, timeout=10):
        self.cap = self._open()
        if not self.cap.isOpened():
            self.error = f'Sumber video tidak bisa dibuka: {mask_url(self.source)}'
            return False
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps_in = fps if 1 <= fps <= 120 else 25.0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        t0 = time.time()
        while self.frame is None and time.time() - t0 < timeout and not self.error:
            time.sleep(0.02)
        if self.frame is None and not self.error:
            self.error = 'Tidak ada frame yang diterima dari sumber video.'
        return self.frame is not None

    def _run(self):
        period = 1.0 / self.fps_in if self.is_file else 0
        fails = 0
        while not self._stop.is_set():
            t0 = time.perf_counter()
            ok, frame = self.cap.read()
            if not ok:
                if self.is_file and self.loop_file:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0); continue
                fails += 1
                if self.is_file or not self.reconnect or fails > 50:
                    self.error = self.error or 'Stream berakhir / terputus.'
                    self.ok = False
                    break
                time.sleep(0.2)
                if fails % 10 == 0:               # coba sambung ulang (CCTV/RTSP sering putus sesaat)
                    self.cap.release(); self.cap = self._open()
                continue
            fails = 0
            with self._lock:
                self.frame, self.ok = frame, True
                self.frame_id += 1
            if period:                            # file video diputar sesuai FPS aslinya (simulasi CCTV)
                time.sleep(max(0.0, period - (time.perf_counter() - t0)))

    def read(self):
        with self._lock:
            return self.ok, (None if self.frame is None else self.frame.copy()), self.frame_id

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        if self.cap is not None:
            self.cap.release()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *a):
        self.stop()
