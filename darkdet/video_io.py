"""Penulis video mp4 yang bisa diputar langsung di browser (H.264 via PyAV), dengan cadangan OpenCV mp4v."""
from pathlib import Path

import cv2


class BrowserVideoWriter:
    def __init__(self, path, fps=15.0):
        self.path, self.fps = Path(path), float(fps)
        self._av = self._stream = self._cv = None
        self.codec = None

    def _init(self, w, h):
        w, h = w - w % 2, h - h % 2
        self.size = (w, h)
        try:
            import av
            for codec in ('libx264', 'h264', 'libopenh264'):
                try:
                    cont = av.open(str(self.path), 'w')
                    st = cont.add_stream(codec, rate=int(round(self.fps)))
                    st.width, st.height, st.pix_fmt = w, h, 'yuv420p'
                    self._av, self._stream, self.codec = cont, st, codec
                    return
                except Exception:
                    try:
                        cont.close()
                    except Exception:
                        pass
        except ImportError:
            pass
        self._cv = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*'mp4v'), self.fps, (w, h))
        self.codec = 'mp4v'

    def write(self, frame_bgr):
        if self._av is None and self._cv is None:
            self._init(frame_bgr.shape[1], frame_bgr.shape[0])
        if (frame_bgr.shape[1], frame_bgr.shape[0]) != self.size:
            frame_bgr = cv2.resize(frame_bgr, self.size)
        if self._av is not None:
            import av
            vf = av.VideoFrame.from_ndarray(frame_bgr, format='bgr24')
            for pkt in self._stream.encode(vf):
                self._av.mux(pkt)
        else:
            self._cv.write(frame_bgr)

    def close(self):
        if self._av is not None:
            for pkt in self._stream.encode():
                self._av.mux(pkt)
            self._av.close()
        if self._cv is not None:
            self._cv.release()
        return self.path

    @property
    def browser_playable(self):
        return self.codec in ('libx264', 'h264', 'libopenh264')
