"""DarkDet — aplikasi deteksi objek dengan citra gelap (CLAHE / Zero-DCE++ / adaptif + YOLOv11).

Jalankan:  streamlit run app.py
"""
import json
import os
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from darkdet import FPSMeter, Pipeline, render  # noqa: E402
from darkdet.config import (APP_DIR, CLASSES, EVENTS_DIR, MODE_LABEL, RESULTS_DIR,  # noqa: E402
                             VARIANT_LABEL, policy_for)
from darkdet.detector import backend_available  # noqa: E402
from darkdet.events import EventLogger, Recorder  # noqa: E402
from darkdet.stream import VideoStream, mask_url  # noqa: E402
from darkdet.video_io import BrowserVideoWriter  # noqa: E402
import importlib  # noqa: E402

import darkdet.ui as _ui  # noqa: E402

importlib.reload(_ui)  # gaya tampilan selalu versi terbaru tanpa restart server
hero_html, inject_css = _ui.hero_html, _ui.inject_css

st.set_page_config(page_title='DarkDet — Deteksi Objek dengan Citra Gelap', page_icon='🌙', layout='wide')
SAMPLES = APP_DIR / 'samples'
SHORT = {'raw': 'Tanpa', 'clahe': 'CLAHE', 'zerodce': 'Zero-DCE++', 'auto': 'Otomatis'}


@st.cache_resource(show_spinner='Memuat model...')
def get_pipeline():
    return Pipeline()


@st.cache_resource
def webrtc_shared():
    # pengaturan yang dibaca thread WebRTC (tidak bisa membaca st.session_state)
    return {'meter': FPSMeter()}


def to_rgb(img):
    return img[:, :, ::-1]


def decode_upload(f):
    return cv2.imdecode(np.frombuffer(f.getvalue(), np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)


TURN_KEYS = ('HF_TOKEN', 'CLOUDFLARE_TURN_KEY_ID', 'CLOUDFLARE_TURN_KEY_API_TOKEN', 'TWILIO_ACCOUNT_SID',
             'TWILIO_AUTH_TOKEN', 'TURN_URL', 'TURN_USER', 'TURN_PASS')


def turn_configured():
    # secrets Streamlit Cloud (atau variabel lingkungan) -> os.environ, agar terbaca streamlit-webrtc
    try:
        for k in TURN_KEYS:
            if k in st.secrets and not os.environ.get(k):
                os.environ[k] = str(st.secrets[k])
    except Exception:
        pass  # tidak ada secrets.toml (mis. dijalankan lokal)
    return any(os.environ.get(k) for k in ('HF_TOKEN', 'CLOUDFLARE_TURN_KEY_ID', 'TWILIO_ACCOUNT_SID', 'TURN_URL'))


STUN = [{'urls': ['stun:stun.l.google.com:19302']}]


@st.cache_data(ttl=3600, show_spinner=False)
def cloudflare_ice(key_id, secret):
    # kredensial TURN sementara (2 jam) dari Cloudflare Realtime
    import json
    import urllib.parse
    import urllib.request
    req = urllib.request.Request(
        f'https://rtc.live.cloudflare.com/v1/turn/keys/{urllib.parse.quote(key_id, safe="")}'
        '/credentials/generate-ice-servers',
        data=json.dumps({'ttl': 7200}).encode(), method='POST',
        headers={'Authorization': f'Bearer {secret}', 'Content-Type': 'application/json',
                 'User-Agent': 'darkdet'})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read())['iceServers']


def ice_servers():
    """STUN Google + TURN (perantara) bila dikonfigurasi lewat secrets:
    CLOUDFLARE_TURN_KEY_ID/CLOUDFLARE_TURN_KEY_API_TOKEN, TURN_URL/TURN_USER/TURN_PASS, atau HF_TOKEN/Twilio."""
    turn_configured()
    if os.environ.get('TURN_URL'):
        return STUN + [{'urls': [u.strip() for u in os.environ['TURN_URL'].split(',')],
                        'username': os.environ.get('TURN_USER', ''), 'credential': os.environ.get('TURN_PASS', '')}]
    kid, sec = os.environ.get('CLOUDFLARE_TURN_KEY_ID'), os.environ.get('CLOUDFLARE_TURN_KEY_API_TOKEN')
    if kid and sec:
        try:
            ice = cloudflare_ice(kid.strip(), sec.strip())
            return ice if isinstance(ice, list) else [ice]
        except Exception as e:
            st.warning(f'Gagal mengambil kredensial TURN Cloudflare ({type(e).__name__}: {e}). Cek isi Secrets.')
    try:
        from streamlit_webrtc import get_available_ice_servers
        return get_available_ice_servers()
    except Exception:
        return STUN


def counts_text(counts):
    return ', '.join(f'{k} ×{v}' for k, v in sorted(counts.items())) or 'tidak ada objek'


pipe = get_pipeline()
S = pipe.summary
inject_css(st)

# ---------------- Sidebar ----------------
with st.sidebar:
    st.title('🌙 DarkDet')
    st.caption('Deteksi objek dengan citra gelap · CLAHE / Zero-DCE++ + YOLOv11 · UAS Visi Komputer 2303040047')
    if pipe.detector.fallback:
        st.warning('Bobot hasil pelatihan belum dipasang. Sementara memakai **YOLOv11n pralatih COCO** '
                   '(12 kelas ExDark tetap terdeteksi).')
        with st.expander('🛠️ Cara memasang model hasil uji', expanded=True):
            st.markdown(
                '1. Buka notebook `notebook/UAS_VisiKom_CLAHE_vs_ZeroDCE.ipynb` di '
                '[Google Colab](https://colab.research.google.com).\n'
                '2. **Runtime → Change runtime type → T4 GPU**.\n'
                '3. Unggah `ExDark.zip` & `ExDark_Annno.zip` ke Drive: `MyDrive/UAS_VisiKom_2303040047/` (disarankan).\n'
                '4. **Runtime → Run all** (±3–4 jam). Kalau terputus, *Run all* lagi: pelatihan dilanjutkan.\n'
                '5. Unduh `uas_bundle.zip` dari folder Drive tersebut, lalu unggah di bawah ini.')
            bundle = st.file_uploader('Unggah uas_bundle.zip', type=['zip'], key='bundle_zip')
            if bundle is not None and st.button('Pasang model', type='primary', use_container_width=True):
                from darkdet.bundle import install_bundle
                try:
                    with st.spinner('Memasang bundel...'):
                        got = install_bundle(bundle)
                    get_pipeline.clear()
                    st.success('Terpasang: ' + ', '.join(got) + '. Memuat ulang...')
                    time.sleep(1)
                    st.rerun()
                except Exception as e:
                    st.error(f'Gagal memasang: {e}')
            st.caption('Atau lewat terminal: `python tools/install_bundle.py uas_bundle.zip`')
        variants = ['yolo11n']
    else:
        variants = pipe.detector.trained
        st.success('Model hasil uji: ' + ', '.join(variants))
    variant = st.selectbox('Model detektor', variants, format_func=lambda v: VARIANT_LABEL.get(v, v))
    mode = st.radio('Enhancement', ['auto', 'raw', 'clahe', 'zerodce'], format_func=MODE_LABEL.get,
                    help='Otomatis memilih enhancement dari kecerahan citra, memakai aturan yang dipelajari dari data validasi.')
    if mode == 'auto':
        edges, names = S['auto']['bin_edges'], S['auto']['bin_names']
        pol = policy_for(S, variant)
        rng = ['0'] + [f'{e:.0f}' for e in edges]
        rng2 = [f'{e:.0f}' for e in edges] + ['255']
        st.caption('Aturan otomatis (kecerahan L):\n' + '\n'.join(
            f'- {n} ({a}–{b}) → {MODE_LABEL[p]}' for n, a, b, p in zip(names, rng, rng2, pol)))
    conf = st.slider('Ambang confidence', 0.05, 0.90, 0.30, 0.05)
    imgsz = st.select_slider('Ukuran masukan YOLO', [320, 416, 512, 640], value=640,
                             help='Lebih kecil = lebih cepat di CPU, tetapi objek kecil bisa terlewat.')
    backends = ['pytorch'] + [b for b in ('onnx', 'openvino') if backend_available(b)]
    backend = st.selectbox('Backend inferensi', backends, help='ONNX/OpenVINO biasanya lebih cepat di CPU '
                           '(model diekspor otomatis saat pertama dipakai).')
    view = st.radio('Tampilkan deteksi di atas', ['enhanced', 'original'],
                    format_func={'enhanced': 'Citra hasil enhancement', 'original': 'Citra asli'}.get, horizontal=True)

P = dict(variant=variant, mode=mode, conf=conf, imgsz=imgsz, backend=backend)

st.markdown(hero_html(APP_DIR / 'assets' / 'hero.jpg',
                      'Saat ini memakai model sementara YOLOv11n (COCO).' if pipe.detector.fallback
                      else 'Memakai model YOLOv11 hasil pelatihan pada ExDark.'), unsafe_allow_html=True)

tab_img, tab_vid, tab_live, tab_web, tab_res, tab_about = st.tabs(
    ['📷 Gambar', '🎞️ Video', '📡 Live', '🌐 Webcam (browser)', '📊 Hasil uji', 'ℹ️ Tentang'])

# ---------------- Tab Gambar ----------------
with tab_img:
    st.subheader('Deteksi pada gambar')
    c1, c2 = st.container(border=True).columns([2, 1])
    ups = c1.file_uploader('Unggah gambar gelap', type=['jpg', 'jpeg', 'png', 'bmp', 'webp'], accept_multiple_files=True)
    samples = sorted(SAMPLES.glob('*.jpg')) if SAMPLES.exists() else []
    pick = c2.multiselect('…atau pilih contoh citra ExDark', [p.name for p in samples])
    compare = c2.toggle('Bandingkan semua mode enhancement', value=False)
    items = [(f.name, decode_upload(f)) for f in ups or []] + [(n, cv2.imread(str(SAMPLES / n))) for n in pick]
    for name, img in items:
        if img is None:
            st.error(f'{name}: gagal dibaca'); continue
        card = st.container(border=True)
        card.markdown(f'#### {name}')
        if compare:
            cols = card.columns(4)
            for col, m in zip(cols, ['raw', 'clahe', 'zerodce', 'auto']):
                r = pipe.process(img, **{**P, 'mode': m})
                col.image(to_rgb(render(r, view, hud=False)), use_container_width=True,
                          caption=f"{MODE_LABEL[m]}{' → ' + MODE_LABEL[r['used']] if m == 'auto' else ''} · "
                                  f"{len(r['names'])} objek · {r['t_enh'] + r['t_det']:.0f} ms")
                col.caption(counts_text(r['counts']))
        else:
            r = pipe.process(img, **P)
            cols = card.columns(3)
            cols[0].image(to_rgb(r['original']), caption='Citra asli', use_container_width=True)
            cols[1].image(to_rgb(r['enhanced']), use_container_width=True,
                          caption=f"Hasil enhancement: {MODE_LABEL[r['used']]}")
            out = render(r, view, hud=False)
            cols[2].image(to_rgb(out), caption=f"Deteksi YOLOv11: {len(r['names'])} objek", use_container_width=True)
            m = card.columns(5)
            m[0].metric('Kecerahan L', f"{r['brightness']:.0f}", r['level'], delta_color='off')
            m[1].metric('Enhancement', SHORT[r['used']])
            m[2].metric('t enhance', f"{r['t_enh']:.0f} ms")
            m[3].metric('t deteksi', f"{r['t_det']:.0f} ms")
            m[4].metric('FPS', f"{1000 / max(1e-6, r['t_enh'] + r['t_det']):.1f}")
            card.caption('Objek: ' + counts_text(r['counts']))
            card.download_button('Unduh hasil deteksi', cv2.imencode('.jpg', out)[1].tobytes(),
                               file_name=f'darkdet_{Path(name).stem}.jpg', mime='image/jpeg', key=f'dl_{name}')
    if not items:
        st.info('Unggah gambar atau pilih contoh untuk mulai.')

# ---------------- Tab Video ----------------
with tab_vid:
    st.subheader('Proses file video')
    vbox = st.container(border=True)
    vf = vbox.file_uploader('Unggah video (mp4/avi/mov/mkv)', type=['mp4', 'avi', 'mov', 'mkv'])
    c1, c2 = vbox.columns(2)
    skip = c1.number_input('Proses 1 dari N frame', 1, 10, 1)
    max_sec = c2.number_input('Durasi maksimum diproses (detik)', 5, 600, 60)
    if vf is not None and st.button('Proses video', type='primary'):
        tmp_in = Path(tempfile.gettempdir()) / f'darkdet_in_{vf.name}'
        tmp_in.write_bytes(vf.getvalue())
        cap = cv2.VideoCapture(str(tmp_in))
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 25
        total = int(min(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1e9, fps_in * max_sec))
        out_path = Path(tempfile.gettempdir()) / f'darkdet_out_{Path(vf.name).stem}.mp4'
        writer = BrowserVideoWriter(out_path, fps=fps_in / skip)
        bar, preview = st.progress(0.0, 'Memproses...'), st.empty()
        rows, i, t0, r = [], 0, time.time(), None
        while i < total:
            ok, frame = cap.read()
            if not ok:
                break
            if i % skip == 0:
                r = pipe.process(frame, **P)
                out = render(r, view, hud=True, fps=None)
                writer.write(out)
                rows.append(dict(frame=i, detik=i / fps_in, objek=len(r['names']), kecerahan=r['brightness'],
                                 enhancement=r['used'], t_ms=r['t_enh'] + r['t_det'], **r['counts']))
                if len(rows) % 10 == 1:
                    preview.image(to_rgb(out), caption=f'Pratinjau frame {i}', use_container_width=True)
            i += 1
            bar.progress(min(1.0, i / max(1, total)), f'frame {i}/{total}')
        cap.release(); writer.close(); bar.empty(); preview.empty()
        df = pd.DataFrame(rows).fillna(0)
        el = time.time() - t0
        st.success(f'{len(df)} frame diproses dalam {el:.1f} s ({len(df) / max(el, 1e-6):.1f} FPS rata-rata).')
        if writer.browser_playable:
            st.video(str(out_path))
        else:
            st.info('Video disimpan dengan codec mp4v; unduh dan putar dengan VLC.')
        st.download_button('Unduh video hasil', out_path.read_bytes(), file_name=out_path.name, mime='video/mp4')
        if len(df):
            g1, g2 = st.columns(2)
            g1.markdown('**Jumlah objek per frame**'); g1.line_chart(df.set_index('detik')['objek'])
            g2.markdown('**Kecerahan per frame (L)**'); g2.line_chart(df.set_index('detik')['kecerahan'])
            cls_cols = [c for c in CLASSES if c in df]
            if cls_cols:
                st.markdown('**Jumlah maksimum objek per kelas dalam satu frame**')
                st.bar_chart(df[cls_cols].max())

# ---------------- Tab Live ----------------
with tab_live:
    st.subheader('Pemantauan live: webcam, kamera HP, atau CCTV (RTSP)')
    st.caption('Video dibaca di server tempat aplikasi berjalan. Untuk CCTV di jaringan lokal, jalankan aplikasi '
               'di PC/laptop yang satu jaringan dengan CCTV. Di versi online, gunakan tab **Webcam (browser)**. '
               'Tips CPU lemah: ukuran masukan 320–416, backend ONNX, dan proses 1 dari 2 frame.')
    c1, c2, c3 = st.container(border=True).columns([1.3, 1.3, 1])
    stype = c1.radio('Sumber video', ['Webcam laptop', 'Kamera HP (IP Webcam / DroidCam)', 'CCTV / IP camera (RTSP)',
                                       'File video (simulasi CCTV)'])
    if stype == 'Webcam laptop':
        source = str(c2.number_input('Indeks webcam', 0, 9, 0))
    elif stype.startswith('Kamera HP'):
        source = c2.text_input('URL stream HP', 'http://192.168.1.5:8080/video',
                               help='Aplikasi Android "IP Webcam": http://IP-HP:8080/video · DroidCam: http://IP-HP:4747/video')
    elif stype.startswith('CCTV'):
        source = c2.text_input('URL RTSP', 'rtsp://user:password@192.168.1.10:554/stream1', type='password',
                               help='Contoh Hikvision: rtsp://user:pass@IP:554/Streaming/Channels/101 · '
                                    'Dahua: rtsp://user:pass@IP:554/cam/realmonitor?channel=1&subtype=0')
    else:
        vids = sorted(SAMPLES.glob('*.mp4')) if SAMPLES.exists() else []
        upv = c2.file_uploader('Unggah video', type=['mp4', 'avi', 'mov', 'mkv'], key='live_vid')
        if upv is not None:
            p = Path(tempfile.gettempdir()) / f'darkdet_live_{upv.name}'
            if not p.exists():
                p.write_bytes(upv.getvalue())
            source = str(p)
        elif vids:
            source = str(SAMPLES / c2.selectbox('Contoh video', [v.name for v in vids]))
        else:
            source = ''
    watch = c3.multiselect('Kelas yang dipantau (memicu event)', CLASSES, default=['people'])
    cooldown = c3.slider('Jeda antar event (detik)', 1, 60, 5)
    lskip = c3.number_input('Proses 1 dari N frame', 1, 10, 1, key='lskip')
    record = c3.toggle('Rekam hasil ke mp4', value=False)

    if 'live_on' not in st.session_state:
        st.session_state.live_on = False

    def _start():
        st.session_state.live_on = True

    def _stop():
        st.session_state.live_on = False

    b1, b2, _ = st.columns([1, 1, 4])
    b1.button('▶ Mulai', on_click=_start, type='primary', disabled=st.session_state.live_on or not source)
    b2.button('■ Berhenti', on_click=_stop, disabled=not st.session_state.live_on)

    # bersihkan stream lama bila dihentikan / sumber berganti
    old = st.session_state.get('stream')
    if old is not None and (not st.session_state.live_on or st.session_state.get('stream_src') != source):
        old.stop(); st.session_state.stream = None
    rec_old = st.session_state.get('recorder')
    if rec_old is not None and (not st.session_state.live_on or not record):
        st.session_state.last_record = str(rec_old.close()); st.session_state.recorder = None

    if st.session_state.get('last_record') and not st.session_state.live_on:
        p = Path(st.session_state.last_record)
        if p.exists():
            st.download_button('Unduh rekaman terakhir', p.read_bytes(), file_name=p.name, mime='video/mp4')

    left, right = st.columns([3, 1.2])
    frame_ph = left.empty()
    with right:
        m_fps, m_obj, m_lvl = st.empty(), st.empty(), st.empty()
        alert_ph, ev_ph = st.empty(), st.empty()

    if st.session_state.live_on:
        stream = st.session_state.get('stream')
        if stream is None:
            stream = VideoStream(source)
            with st.spinner(f'Membuka {mask_url(source)} ...'):
                ok = stream.start()
            if not ok:
                st.error(stream.error or 'Gagal membuka sumber video.')
                st.session_state.live_on = False
                st.stop()
            st.session_state.stream, st.session_state.stream_src = stream, source
        key = (source, tuple(watch), cooldown)
        if st.session_state.get('logger_key') != key:
            st.session_state.logger = EventLogger(watch, cooldown, source=mask_url(source))
            st.session_state.logger_key = key
        logger = st.session_state.logger
        if record and st.session_state.get('recorder') is None:
            st.session_state.recorder = Recorder(EVENTS_DIR / f"rekaman_{time.strftime('%Y%m%d_%H%M%S')}.mp4",
                                                 fps=min(stream.fps_in, 15))
        recorder = st.session_state.get('recorder')
        meter, last_id, n, r = FPSMeter(), -1, 0, None
        dark_frames, stat_counts = 0, Counter()
        while st.session_state.live_on:
            ok, frame, fid = stream.read()
            if not ok and stream.error:
                st.error(stream.error); st.session_state.live_on = False; break
            if frame is None or fid == last_id:
                time.sleep(0.005); continue
            last_id, n = fid, n + 1
            if r is None or n % lskip == 0:
                r = pipe.process(frame, **P)
            found, new = logger.update(r, render(r, view, hud=False))
            alert = ', '.join(f'{k} ({len(v)})' for k, v in found.items()) + ' terdeteksi' if found else None
            out = render(r, view, hud=True, fps=meter.tick(), alert=alert, source=mask_url(source))
            if recorder is not None:
                recorder.write(out)
            frame_ph.image(to_rgb(out), use_container_width=True, output_format='JPEG')
            dark_frames += r['level'] in ('Sangat gelap', 'Gelap')
            stat_counts.update(r['counts'])
            if n % 5 == 0:
                m_fps.metric('FPS pipeline', f'{meter.fps:.1f}', f"enh {r['t_enh']:.0f} ms · det {r['t_det']:.0f} ms",
                             delta_color='off')
                m_obj.metric('Objek di frame', len(r['names']), counts_text(r['counts']), delta_color='off')
                m_lvl.metric('Frame gelap', f'{100 * dark_frames / n:.0f}%',
                             f"L={r['brightness']:.0f} → {MODE_LABEL[r['used']]}", delta_color='off')
                if alert:
                    alert_ph.error(f'🚨 {alert}')
                else:
                    alert_ph.empty()
                if logger.history:
                    ev_ph.dataframe(pd.DataFrame(logger.history)[['waktu', 'kelas', 'jumlah', 'conf_maks', 'enhancement']]
                                    .iloc[::-1].head(8), hide_index=True, use_container_width=True)
    else:
        frame_ph.info('Pilih sumber video lalu tekan **Mulai**. Snapshot & log event disimpan di folder `events/`.')
    log_csvs = sorted(EVENTS_DIR.glob('*/log_event.csv'))
    if log_csvs:
        with st.expander(f'Riwayat event ({log_csvs[-1].parent.name})'):
            df = pd.read_csv(log_csvs[-1])
            st.dataframe(df.iloc[::-1], hide_index=True, use_container_width=True)
            snaps = [Path(p) for p in df['snapshot'].tail(6)[::-1] if Path(p).exists()]
            if snaps:
                st.image([str(p) for p in snaps], width=180, caption=[p.stem for p in snaps])

# ---------------- Tab Webcam browser (WebRTC) ----------------
with tab_web:
    st.subheader('Live webcam langsung dari browser')
    st.caption('Kamera perangkat Anda dikirim ke server lewat WebRTC, diproses (enhancement + YOLOv11), lalu dikirim balik.')
    if not turn_configured():
        st.info('Server perantara (TURN) belum diatur, jadi live webcam bisa gagal tersambung '
                '(*Connection is taking longer than expected*) di jaringan seluler/kampus. '
                'Sementara itu, pakai **📸 Ambil foto** di bawah.')
    shared = webrtc_shared()
    shared.update(P=P, view=view)
    try:
        import av
        from streamlit_webrtc import WebRtcMode, webrtc_streamer

        def video_frame_callback(frame):
            img = frame.to_ndarray(format='bgr24')
            r = pipe.process(img, **shared['P'])
            out = render(r, shared['view'], hud=True, fps=shared['meter'].tick())
            return av.VideoFrame.from_ndarray(out, format='bgr24')

        webrtc_streamer(key='darkdet-webrtc', mode=WebRtcMode.SENDRECV, video_frame_callback=video_frame_callback,
                        media_stream_constraints={'video': True, 'audio': False}, async_processing=True,
                        rtc_configuration={'iceServers': ice_servers()})
    except ImportError as e:
        st.warning(f'Komponen webcam browser tidak bisa dimuat ({e}).')
    if st.toggle('📸 Ambil foto dengan kamera (cadangan bila WebRTC gagal)', value=False):
        shot = st.camera_input('Ambil foto')
        if shot is not None:
            r = pipe.process(decode_upload(shot), **P)
            st.image(to_rgb(render(r, view, hud=True)), use_container_width=True)

# ---------------- Tab Hasil uji ----------------
with tab_res:
    st.subheader('Hasil eksperimen: CLAHE vs Zero-DCE++ sebagai preprocessing YOLOv11 (ExDark)')
    if not S.get('_loaded'):
        st.info('Hasil uji belum dipasang. Jalankan notebook di Colab, unduh `uas_bundle.zip`, lalu '
                '`python tools/install_bundle.py uas_bundle.zip`.')
    else:
        if S.get('quick_test'):
            st.warning('Hasil ini berasal dari mode QUICK_TEST (bukan eksperimen penuh).')
        lab = {'raw': 'A. Tanpa enhancement', 'clahe': 'B. CLAHE', 'zerodce': 'C. Zero-DCE++', 'auto': 'D. Adaptif'}
        ov = pd.DataFrame(S['overall'])
        ad = pd.DataFrame(S['adaptive'])
        sp = pd.DataFrame(S['speed'])
        tbl = pd.concat([ov[['model', 'key', 'Precision', 'Recall', 'F1', 'mAP50', 'mAP50_95']],
                         ad[ad.key == 'auto'].rename(columns={'P': 'Precision', 'R': 'Recall'})
                         [['model', 'key', 'Precision', 'Recall', 'F1', 'mAP50', 'mAP50_95']]])
        tbl = tbl.merge(sp[['model', 'key', 'total_ms', 'FPS']], on=['model', 'key'], how='left')
        tbl.insert(1, 'skenario', tbl.key.map(lab)); tbl = tbl.drop(columns='key')
        st.markdown('**Ringkasan data uji** (mAP dari Ultralytics; baris Adaptif dari evaluasi per citra; FPS di GPU T4)')
        st.dataframe(tbl.style.format(precision=4, subset=['Precision', 'Recall', 'F1', 'mAP50', 'mAP50_95'])
                     .format(precision=1, subset=['total_ms', 'FPS']).highlight_max(subset=['mAP50_95'], color='#cfe3f7'),
                     hide_index=True, use_container_width=True)
        c = S['clahe']
        st.caption(f"Parameter CLAHE hasil grid search: clipLimit={c['clipLimit']}, tileGridSize={c['tileGridSize']}×{c['tileGridSize']} · "
                   f"split: {S.get('split_counts')}")
        txt = RESULTS_DIR / 'kesimpulan_otomatis.txt'
        if txt.exists():
            with st.expander('Kesimpulan otomatis dari notebook'):
                st.text(txt.read_text(encoding='utf-8'))
        figs = [('02_contoh_enhancement.png', 'Contoh enhancement & histogram'), ('04_map_keseluruhan.png', 'mAP keseluruhan'),
                ('06_delta_per_kondisi_cahaya.png', 'Δ mAP per kondisi cahaya'), ('06b_map_per_kecerahan.png', 'mAP per tingkat kecerahan'),
                ('05_ap_per_kelas.png', 'AP per kelas'), ('08_tradeoff.png', 'Trade-off akurasi–kecepatan'),
                ('03_kurva_pelatihan.png', 'Kurva pelatihan'), ('07_confusion_matrix.png', 'Confusion matrix'),
                ('07b_korelasi_iqa_map.png', 'Korelasi kualitas citra vs mAP'), ('11_contoh_berhasil.png', 'Contoh berhasil'),
                ('12_contoh_belum_optimal.png', 'Contoh belum optimal'), ('13_enhancement_membantu.png', 'Enhancement membantu'),
                ('10_peta_aktivasi.png', 'Peta aktivasi YOLOv11'), ('01_eda.png', 'EDA dataset')]
        for fname, title in figs:
            p = RESULTS_DIR / 'gambar' / fname
            if p.exists():
                with st.expander(title, expanded=fname in ('04_map_keseluruhan.png', '06b_map_per_kecerahan.png')):
                    st.image(str(p), use_container_width=True)

# ---------------- Tab Tentang ----------------
with tab_about:
    st.markdown("""
## 🌙 DarkDet
#### Melihat lebih jelas saat cahaya tidak bersahabat

Kamera dan model deteksi objek bekerja sangat baik di siang hari, tetapi sering "kebingungan" ketika gambar gelap:
objek tenggelam dalam bayangan, kontras rendah, dan noise di mana-mana. Akibatnya orang, kendaraan, atau benda
penting bisa luput terdeteksi.

**DarkDet** hadir untuk mengatasi masalah itu. Aplikasi ini **mencerahkan citra gelap terlebih dahulu, lalu
mendeteksi objek di dalamnya** menggunakan YOLOv11, salah satu detektor objek generasi terbaru. Hasilnya: objek
yang sebelumnya samar kini bisa dikenali, lengkap dengan kotak penanda, nama kelas, dan tingkat keyakinannya.
""")
    st.markdown('#### Bagaimana DarkDet bekerja?')
    s1, s2, s3, s4 = st.columns(4)
    s1.markdown('**1. Membaca citra**\n\nFoto, video, atau tayangan kamera diperkecil ke ukuran yang efisien (640 px).')
    s2.markdown('**2. Mengukur kegelapan**\n\nDarkDet menghitung seberapa gelap citra dari kanal kecerahan (L).')
    s3.markdown('**3. Mencerahkan**\n\nCitra diperbaiki dengan **CLAHE** atau **Zero-DCE++**, atau dibiarkan bila sudah cukup terang.')
    s4.markdown('**4. Mendeteksi**\n\n**YOLOv11** yang dilatih pada citra gelap menandai objek beserta kelas dan skornya.')
    st.markdown("""
#### Dua cara mencerahkan citra
| | **CLAHE** | **Zero-DCE++** |
|---|---|---|
| Pendekatan | Pengolahan citra klasik: meratakan histogram per blok kecil | Deep learning: jaringan CNN mungil memperkirakan kurva pencerahan per piksel |
| Kelebihan | Sangat ringan dan cepat, tanpa pelatihan | Pencerahan lebih natural pada citra yang sangat gelap |
| Diterapkan pada | Kanal kecerahan (L) ruang warna LAB, sehingga warna asli terjaga | Seluruh citra RGB, dengan bobot pralatih resmi |

#### ✨ Mode Otomatis: pintar memilih sendiri
Tidak semua citra butuh perlakuan yang sama. Pada **Mode Otomatis**, DarkDet mengelompokkan citra ke dalam empat
tingkat kecerahan (*sangat gelap, gelap, redup, cukup terang*) lalu memilih metode yang terbukti paling akurat untuk
tingkat tersebut berdasarkan hasil pengujian pada dataset ExDark. Citra yang sudah cukup terang tidak diproses ulang,
sehingga deteksi tetap cepat.

#### Apa saja yang bisa dideteksi?
12 jenis objek dari dataset **ExDark**: 🚲 *bicycle* · ⛵ *boat* · 🍾 *bottle* · 🚌 *bus* · 🚗 *car* · 🐱 *cat* ·
🪑 *chair* · ☕ *cup* · 🐶 *dog* · 🏍️ *motorbike* · 🧍 *people* · 🍽️ *table*.

#### Fitur aplikasi
- **Gambar**: unggah foto gelap dan bandingkan hasil keempat mode secara berdampingan.
- **Video**: proses rekaman video menjadi video baru yang sudah diberi tanda deteksi.
- **Live** dan **Webcam**: deteksi langsung dari kamera secara real-time.
- **Hasil uji**: lihat bukti ilmiahnya berupa tabel dan grafik perbandingan akurasi serta kecepatan.

#### Keterbatasan
- Model hanya mengenali 12 kelas objek ExDark.
- Di laptop tanpa GPU, kecepatan berkisar ±2–20 FPS tergantung perangkat dan ukuran masukan.
- Citra yang benar-benar hitam (hampir tanpa informasi) tetap sulit diperbaiki oleh metode apa pun.

---
**Tentang penelitian.** DarkDet adalah implementasi penelitian UAS Visi Komputer *“Perbandingan CLAHE dan Zero-DCE
sebagai Preprocessing YOLOv11 untuk Deteksi Objek Gelap”* oleh **Afika Adek Saras Trianingsih (2303040047)**,
Teknik Informatika, Universitas Muhammadiyah Purwokerto. Dosen pengampu: Elindra Ambar Pambudi, S.T., M.Kom.

**Kredit:** ExDark (Loh & Chan, 2019) · Zero-DCE++ (Li, Guo & Loy, 2021) · Ultralytics YOLO11 · OpenCV · Streamlit.
""")
