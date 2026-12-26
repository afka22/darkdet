"""Unggah aplikasi DarkDet ke Hugging Face Spaces (SDK docker).

Persiapan (sekali):
  1. Buat akun di https://huggingface.co lalu buat token *write* di Settings -> Access Tokens.
  2. Login di terminal:  hf auth login   (tempel token-mu; token tidak disimpan di proyek ini)
Lalu:
  python tools/deploy_hf.py                 # Space: <username>/darkdet (publik)
  python tools/deploy_hf.py --name nama-lain --private
"""
import argparse
from pathlib import Path

from huggingface_hub import HfApi

APP = Path(__file__).resolve().parents[1]
IGNORE = ['events/**', 'weights/export/**', '**/__pycache__/**', '*.pyc', '.claude/**', '.venv/**']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='darkdet')
    ap.add_argument('--private', action='store_true')
    a = ap.parse_args()
    api = HfApi()
    user = api.whoami()['name']
    repo = f'{user}/{a.name}'
    api.create_repo(repo, repo_type='space', space_sdk='docker', private=a.private, exist_ok=True)
    api.upload_folder(folder_path=str(APP), repo_id=repo, repo_type='space', ignore_patterns=IGNORE,
                      commit_message='Deploy DarkDet')
    print(f'Selesai. Space: https://huggingface.co/spaces/{repo}  (build Docker ±5–10 menit)')


if __name__ == '__main__':
    main()
