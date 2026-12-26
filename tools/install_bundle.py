"""Pasang hasil Colab (uas_bundle.zip) ke aplikasi: weights/*.pt, weights/zerodce_epoch99.pth, results/.

python tools/install_bundle.py path/ke/uas_bundle.zip
(Bisa juga lewat aplikasi: sidebar -> "Cara memasang model hasil penelitian".)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from darkdet.bundle import install_bundle  # noqa: E402

if __name__ == '__main__':
    if len(sys.argv) != 2:
        print(__doc__); sys.exit(1)
    print('Terpasang, model untuk varian:', ', '.join(install_bundle(sys.argv[1])))
