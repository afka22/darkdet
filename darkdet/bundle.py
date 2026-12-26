"""Pemasangan hasil Colab (uas_bundle.zip): weights/*.pt, weights/zerodce_epoch99.pth, dan results/."""
import shutil
import zipfile

from .config import APP_DIR, RESULTS_DIR, SCENARIOS, WEIGHTS_DIR


def install_bundle(zip_source):
    """zip_source: path atau objek file (mis. hasil st.file_uploader). Mengembalikan daftar varian yang terpasang."""
    with zipfile.ZipFile(zip_source) as z:
        names = [n for n in z.namelist() if not n.endswith('/')]
        pts = [n for n in names if n.startswith('weights/') and n.endswith('.pt')]
        if not pts or not any(n.startswith('results/') for n in names):
            raise ValueError('Ini bukan uas_bundle.zip dari notebook (folder weights/ atau results/ tidak ada).')
        keep = {p.name: p.read_bytes() for p in RESULTS_DIR.glob('benchmark_cpu_*.csv')}
        shutil.rmtree(RESULTS_DIR, ignore_errors=True)
        RESULTS_DIR.mkdir(parents=True)
        for name, data in keep.items():          # hasil benchmark CPU lokal tetap disimpan
            (RESULTS_DIR / name).write_bytes(data)
        for n in names:
            if not (n.startswith('weights/') or n.startswith('results/')):
                continue
            dst = APP_DIR / n
            dst.parent.mkdir(parents=True, exist_ok=True)
            with z.open(n) as src, open(dst, 'wb') as out:
                shutil.copyfileobj(src, out)
    shutil.rmtree(WEIGHTS_DIR / 'export', ignore_errors=True)   # ekspor ONNX/OpenVINO lama tidak berlaku lagi
    variants = [v for v in ('yolo11n', 'yolo11s') if all((WEIGHTS_DIR / f'{v}_{s}.pt').exists() for s in SCENARIOS)]
    if not variants:
        raise ValueError('Bundel terpasang, tetapi tidak ada varian dengan 3 model lengkap (raw, clahe, zerodce).')
    return variants
