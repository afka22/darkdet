"""Lokasi berkas & konfigurasi hasil penelitian (dibaca dari results/summary.json bila ada)."""
import json
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = APP_DIR / 'weights'
RESULTS_DIR = APP_DIR / 'results'
EVENTS_DIR = APP_DIR / 'events'

CLASSES = ['bicycle', 'boat', 'bottle', 'bus', 'car', 'cat', 'chair', 'cup', 'dog', 'motorbike', 'people', 'table']
SCENARIOS = ['raw', 'clahe', 'zerodce']
MODE_LABEL = {'auto': 'Otomatis (adaptif)', 'raw': 'Tanpa enhancement', 'clahe': 'CLAHE', 'zerodce': 'Zero-DCE++'}
VARIANT_LABEL = {'yolo11n': 'YOLOv11n (nano, cepat)', 'yolo11s': 'YOLOv11s (small, lebih akurat)'}

# Nilai bawaan dipakai sampai bundel hasil pelatihan (uas_bundle.zip) dipasang.
DEFAULTS = {
    'clahe': {'clipLimit': 2.0, 'tileGridSize': 8},
    'auto': {'bin_edges': [45.0, 70.0, 100.0],
             'bin_names': ['Sangat gelap', 'Gelap', 'Redup', 'Cukup terang'],
             'policy': {}},
    'max_side': 640,
}
DEFAULT_POLICY = ['zerodce', 'zerodce', 'clahe', 'raw']


def load_summary():
    p = RESULTS_DIR / 'summary.json'
    s = dict(DEFAULTS)
    if p.exists():
        try:
            s.update(json.loads(p.read_text(encoding='utf-8')))
            s['_loaded'] = True
        except Exception:  # berkas rusak -> pakai default
            s['_loaded'] = False
    else:
        s['_loaded'] = False
    return s


def policy_for(summary, variant):
    pol = summary.get('auto', {}).get('policy', {}).get(variant)
    if not pol:  # varian ini tidak dilatih / belum ada hasil -> pakai varian lain atau default
        pols = list(summary.get('auto', {}).get('policy', {}).values())
        pol = pols[0] if pols else DEFAULT_POLICY
    return pol
