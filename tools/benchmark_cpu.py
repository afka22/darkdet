"""Benchmark kecepatan pipeline DarkDet di CPU perangkat ini (untuk laporan bagian penerapan).

python tools/benchmark_cpu.py   -> results/benchmark_cpu_<nama-cpu>.csv
"""
import platform
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from darkdet import Pipeline  # noqa: E402
from darkdet.detector import backend_available  # noqa: E402


def cpu_name():
    try:
        if platform.system() == 'Windows':
            out = subprocess.run(['powershell', '-c', '(Get-CimInstance Win32_Processor).Name'], capture_output=True, text=True)
            return out.stdout.strip()
    except Exception:
        pass
    return platform.processor() or 'cpu'


def main(n=15):
    imgs = [cv2.imread(str(p)) for p in sorted((APP / 'samples').glob('*.jpg'))]
    pipe = Pipeline()
    variant = (pipe.detector.trained or ['yolo11n'])[0]
    rows = []
    # waktu enhancement
    for mode in ['raw', 'clahe', 'zerodce']:
        ts = []
        for i in range(n + 3):
            r = pipe.enhancer(cv2.resize(imgs[i % len(imgs)], (640, 480)), mode, variant)
            if i >= 3:
                ts.append(r['t_enh'])
        rows.append(dict(bagian='enhancement', mode=mode, backend='-', imgsz=640, ms=np.mean(ts)))
        print(rows[-1])
    # waktu deteksi
    for backend in [b for b in ('pytorch', 'onnx', 'openvino') if b == 'pytorch' or backend_available(b)]:
        for sz in (320, 416, 640):
            try:
                ts = []
                for i in range(n + 3):
                    r = pipe.process(imgs[i % len(imgs)], variant, 'raw', 0.3, sz, backend)
                    if i >= 3:
                        ts.append(r['t_det'])
                rows.append(dict(bagian='deteksi', mode='raw', backend=backend, imgsz=sz, ms=np.mean(ts)))
            except Exception as e:
                rows.append(dict(bagian='deteksi', mode='raw', backend=backend, imgsz=sz, ms=np.nan, error=str(e)[:80]))
            print(rows[-1])
    df = pd.DataFrame(rows)
    df['FPS_setara'] = 1000 / df['ms']
    name = cpu_name()
    df.insert(0, 'cpu', name)
    out = APP / 'results' / f"benchmark_cpu_{''.join(c for c in name if c.isalnum())[:30]}.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    print(df.round(1).to_string(index=False))
    print('->', out)


if __name__ == '__main__':
    main()
