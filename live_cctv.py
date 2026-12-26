"""DarkDet Live — pemantauan CCTV/kamera dalam kondisi gelap tanpa browser (untuk PC pos jaga).

Contoh:
  python live_cctv.py                                   # webcam laptop
  python live_cctv.py --source http://192.168.1.5:8080/video      # HP dengan aplikasi IP Webcam
  python live_cctv.py --source "rtsp://user:pass@192.168.1.10:554/stream1" --watch people car motorbike
  python live_cctv.py --source rekaman_malam.mp4 --enh zerodce --record hasil.mp4

Tombol saat jendela aktif:
  a = Otomatis   0 = Tanpa enhancement   1 = CLAHE   2 = Zero-DCE++
  v = tampilkan citra asli / hasil enhancement   s = simpan snapshot   q / Esc = keluar
"""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from darkdet import FPSMeter, Pipeline, render  # noqa: E402
from darkdet.config import CLASSES, EVENTS_DIR  # noqa: E402
from darkdet.events import EventLogger, Recorder  # noqa: E402
from darkdet.stream import VideoStream, mask_url  # noqa: E402

KEYS = {ord('a'): 'auto', ord('0'): 'raw', ord('1'): 'clahe', ord('2'): 'zerodce'}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--source', default='0', help='indeks webcam (0,1,..), URL http/rtsp, atau path file video')
    ap.add_argument('--model', default='n', choices=['n', 's'], help='YOLOv11 nano atau small')
    ap.add_argument('--enh', default='auto', choices=['auto', 'raw', 'clahe', 'zerodce'])
    ap.add_argument('--imgsz', type=int, default=640, help='ukuran masukan YOLO (320/416/640)')
    ap.add_argument('--conf', type=float, default=0.30)
    ap.add_argument('--backend', default='pytorch', choices=['pytorch', 'onnx', 'openvino'])
    ap.add_argument('--skip', type=int, default=1, help='proses 1 dari N frame')
    ap.add_argument('--watch', nargs='*', default=['people'], help=f'kelas yang memicu event, pilihan: {" ".join(CLASSES)}')
    ap.add_argument('--cooldown', type=float, default=5.0, help='jeda minimal (detik) antar event kelas yang sama')
    ap.add_argument('--record', default=None, help='simpan video hasil ke file mp4')
    ap.add_argument('--view', default='enhanced', choices=['enhanced', 'original'])
    ap.add_argument('--no-window', action='store_true', help='tanpa jendela (mode server; hanya log & snapshot)')
    ap.add_argument('--duration', type=float, default=0, help='berhenti otomatis setelah N detik (0 = terus)')
    a = ap.parse_args()

    variant = f'yolo11{a.model}'
    pipe = Pipeline()
    if pipe.detector.fallback:
        print('[info] bobot hasil pelatihan belum dipasang -> memakai YOLOv11n pralatih COCO')
    src_name = mask_url(a.source)
    stream = VideoStream(a.source)
    print(f'Membuka sumber: {src_name} ...')
    if not stream.start():
        print('[gagal]', stream.error); return 1
    logger = EventLogger(a.watch, a.cooldown, source=src_name) if a.watch else None
    rec = Recorder(a.record, fps=min(stream.fps_in, 15)) if a.record else None
    fps, mode, view = FPSMeter(), a.enh, a.view
    last_id, n, t_start, res = -1, 0, time.time(), None
    print(f'Berjalan: model={variant} enhancement={mode} imgsz={a.imgsz} backend={a.backend} '
          f'pantau={a.watch} | log: {logger.csv if logger else "-"}')
    try:
        while True:
            ok, frame, fid = stream.read()
            if stream.error and not ok:
                print('[stream]', stream.error); break
            if frame is None or fid == last_id:
                time.sleep(0.003); continue
            last_id = fid; n += 1
            if res is None or n % max(1, a.skip) == 0:
                res = pipe.process(frame, variant, mode, a.conf, a.imgsz, a.backend)
            alert, new = None, []
            if logger:
                found, new = logger.update(res, render(res, view, hud=False))
                if found:
                    alert = ', '.join(f'{k} ({len(v)})' for k, v in found.items()) + ' terdeteksi'
            for e in new:
                print(f"[EVENT] {e['waktu']} {e['kelas']} x{e['jumlah']} conf={e['conf_maks']} "
                      f"L={e['kecerahan']} enh={e['enhancement']} -> {e['snapshot']}")
            out = render(res, view, hud=True, fps=fps.tick(), alert=alert, source=src_name)
            if rec:
                rec.write(out)
            if not a.no_window:
                cv2.imshow('DarkDet Live - CCTV kondisi gelap (q = keluar)', out)
                k = cv2.waitKey(1) & 0xFF
                if k in (ord('q'), 27):
                    break
                if k in KEYS:
                    mode = KEYS[k]; print('mode ->', mode)
                elif k == ord('v'):
                    view = 'original' if view == 'enhanced' else 'enhanced'
                elif k == ord('s'):
                    p = EVENTS_DIR / f"snapshot_{datetime.now():%Y%m%d_%H%M%S}.jpg"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(p), out); print('snapshot ->', p)
            elif n % 50 == 0:
                print(f'{n} frame | {fps.fps:.1f} FPS | {dict(res["counts"])}')
            if a.duration and time.time() - t_start > a.duration:
                break
    finally:
        stream.stop()
        if rec:
            print('video tersimpan:', rec.close())
        cv2.destroyAllWindows()
    print(f'Selesai: {n} frame, rata-rata {n / max(1e-6, time.time() - t_start):.1f} FPS, '
          f'{len(logger.history) if logger else 0} event.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
