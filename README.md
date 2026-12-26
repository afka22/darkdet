---
title: DarkDet - Deteksi Objek dengan Citra Gelap
emoji: 🌙
colorFrom: indigo
colorTo: yellow
sdk: docker
app_port: 8501
pinned: false
license: agpl-3.0
short_description: CLAHE / Zero-DCE++ + YOLOv11 untuk deteksi objek gelap
---

# DarkDet: deteksi objek dengan citra gelap (CLAHE / Zero-DCE++ + YOLOv11)

Implementasi penelitian UAS Visi Komputer: **Perbandingan CLAHE dan Zero-DCE sebagai Preprocessing YOLOv11 untuk Deteksi Objek Gelap**
Afika Adek Saras Trianingsih (2303040047), Teknik Informatika Universitas Muhammadiyah Purwokerto.

## Fitur
| Tab / program | Fungsi |
|---|---|
| **Gambar** | Unggah foto. Tampilan berdampingan: asli, hasil enhancement, deteksi. Ada mode bandingkan 4 enhancement dan unduh hasil. |
| **Video** | Proses file video menjadi mp4 beranotasi, beserta grafik jumlah objek & kecerahan per frame. |
| **Live** | Stream live dari webcam, kamera HP (IP Webcam/DroidCam), atau **CCTV RTSP**. Ada overlay ala CCTV, peringatan, snapshot + log CSV event, dan rekam mp4. |
| **Webcam (browser)** | Live webcam pengunjung lewat WebRTC (untuk versi online). |
| **Hasil uji** | Tabel & grafik eksperimen (mAP, per kondisi cahaya, per kecerahan, trade-off). |
| `live_cctv.py` | Program desktop tanpa browser untuk PC pos jaga. |

**Mode Otomatis**: citra dikelompokkan berdasarkan kecerahan kanal L. Untuk tiap tingkat dipakai enhancement yang memberi mAP tertinggi di data validasi ExDark, beserta model YOLOv11 yang dilatih dengan enhancement tersebut.

## Menjalankan di laptop (Windows)
```powershell
cd app
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
streamlit run app.py
```
Pasang hasil pelatihan Colab (`uas_bundle.zip` dari Google Drive):
```powershell
python tools\install_bundle.py C:\Users\...\Downloads\uas_bundle.zip
```
Kalau bundel belum dipasang, aplikasi tetap jalan dengan YOLOv11n pralatih COCO (ke-12 kelas ExDark ada di COCO).

## Memakai CCTV / kamera live
| Sumber | Isi kolom sumber / `--source` |
|---|---|
| Webcam laptop | `0` |
| HP Android + aplikasi *IP Webcam* | `http://IP-HP:8080/video` |
| HP + *DroidCam* | `http://IP-HP:4747/video` |
| CCTV Hikvision | `rtsp://user:pass@IP:554/Streaming/Channels/101` |
| CCTV Dahua | `rtsp://user:pass@IP:554/cam/realmonitor?channel=1&subtype=0` |
| File rekaman | `rekaman.mp4` (diputar sesuai FPS asli, seperti CCTV) |

```powershell
python live_cctv.py --source "rtsp://user:pass@192.168.1.10:554/stream1" --watch people motorbike car --imgsz 416 --backend onnx
```
Tombol: `a` otomatis, `0` tanpa, `1` CLAHE, `2` Zero-DCE++, `v` asli/enhanced, `s` snapshot, `q` keluar.
Snapshot & `log_event.csv` tersimpan di `events/YYYYMMDD/`.

Tips kecepatan CPU: `--imgsz 416` atau `320`, `--backend onnx`, `--skip 2`, model `n`.

## Batasan
- Versi online (Hugging Face Spaces) hanya bisa memakai webcam pengunjung dan unggahan file. CCTV di jaringan lokal hanya bisa dibaca aplikasi yang berjalan di jaringan yang sama.
- Inferensi berjalan di CPU (±5–20 FPS, tergantung perangkat & ukuran masukan).
- Model hanya mengenali 12 kelas ExDark.

## Kredit
ExDark: Loh & Chan (2019), BSD-3 · Zero-DCE++: Li, Guo & Loy (2021) · Ultralytics YOLO11 (AGPL-3.0) · OpenCV · Streamlit.
