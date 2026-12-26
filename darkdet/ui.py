"""Tampilan DarkDet: tema terang, kaca buram, kartu membulat, dan hero before/after."""
import base64
from functools import lru_cache
from pathlib import Path

INDIGO = '#2b2a7a'
INK = '#1d1d2b'
BG = '#e9e7e3'

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
html, body, p, li, label, h1, h2, h3, h4, h5, h6, input, textarea, td, th,
[data-testid="stMarkdownContainer"], [data-testid="stMetricValue"] {{ font-family: 'Outfit', 'Segoe UI', sans-serif; }}
[data-testid="stIconMaterial"], .material-symbols-rounded {{ font-family: 'Material Symbols Rounded' !important; }}
code, pre, .stCode * {{ font-family: ui-monospace, Consolas, monospace !important; }}

/* latar abu hangat bertekstur lembut */
[data-testid="stAppViewContainer"] {{
  background: radial-gradient(1200px 600px at 15% -10%, #f6f5f2 0%, transparent 60%),
              radial-gradient(900px 500px at 110% 10%, #dcdae6 0%, transparent 55%), {BG};
}}
[data-testid="stHeader"] {{ background: transparent; }}

/* kanvas utama = satu panel putih besar membulat */
[data-testid="stMainBlockContainer"], .block-container {{
  background: rgba(255,255,255,.78);
  backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
  border: 1px solid rgba(255,255,255,.9);
  border-radius: 32px;
  box-shadow: 0 30px 80px -30px rgba(43,42,122,.28), 0 2px 6px rgba(0,0,0,.04);
  margin-top: 2.2rem; margin-bottom: 2rem;
  padding: 1.4rem 1.8rem 2.2rem 1.8rem !important;
  max-width: 1280px;
}}

/* jarak antara sidebar dan panel utama */
[data-testid="stMain"] {{ padding-left: 36px; padding-right: 28px; }}

/* sidebar = panel putih lurus, menempel di kiri */
[data-testid="stSidebar"] {{
  background: rgba(255,255,255,.92); border-right: 1px solid #e3e1ea;
  box-shadow: 8px 0 30px -24px rgba(43,42,122,.35);
}}
[data-testid="stSidebar"] > div:first-child {{ background: transparent; margin: 0; border-radius: 0; }}
[data-testid="stSidebar"] h1 {{ font-weight: 600; letter-spacing: -.5px; color: {INK}; }}

/* tab = navigasi pil */
[role="tablist"] {{
  gap: 6px !important; background: #f1f0ee; padding: 6px; border-radius: 999px; border: none !important;
  width: fit-content; max-width: 100%; overflow-x: auto; margin: 4px 0 18px 0; box-shadow: none !important;
}}
[role="tablist"]::after, [role="tablist"]::before, [role="tab"]::after, [role="tab"]::before {{ display: none !important; }}
[role="tab"] {{
  border-radius: 999px !important; padding: 8px 18px !important; height: auto !important; border: none !important;
  background: transparent; color: #55546a; font-weight: 500; transition: all .2s ease; box-shadow: none !important;
}}
[role="tab"]:hover {{ background: rgba(255,255,255,.9); color: {INK}; }}
[role="tab"][aria-selected="true"] {{
  background: {INDIGO} !important; color: #fff !important; box-shadow: 0 8px 18px -8px rgba(43,42,122,.7) !important;
}}
[role="tab"][aria-selected="true"] * {{ color: #fff !important; }}
[role="tab"] > span:last-child:empty, [data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {{ display: none; }}

/* kartu kaca (st.container(border=True)) */
[data-testid="stVerticalBlockBorderWrapper"], div[data-testid="stVerticalBlock"][class*="border"] {{
  background: rgba(255,255,255,.62);
  backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
  border: 1px solid rgba(255,255,255,.95) !important;
  border-radius: 24px !important;
  box-shadow: 0 14px 40px -22px rgba(43,42,122,.35);
}}
[data-testid="stExpander"] details {{
  border-radius: 20px; border: 1px solid #ecebf3; background: rgba(255,255,255,.7);
}}

/* metrik bergaya angka besar tipis */
[data-testid="stMetric"] {{
  background: #f6f5f9; border-radius: 20px; padding: 14px 16px;
}}
[data-testid="stMetricValue"] {{ font-weight: 600; letter-spacing: -1px; color: {INK}; }}
[data-testid="stMetricLabel"] p {{ color: #6b6a80; font-size: .85rem; }}

/* media tidak boleh melebihi lebar layar; video/gambar tegak dibatasi tingginya */
[data-testid="stMain"] {{ overflow-x: hidden; }}
[data-testid="stImage"] img, [data-testid="stImageContainer"] img {{
  max-width: 100% !important; height: auto !important; max-height: 70vh; object-fit: contain;
}}
[data-testid="stVideo"], video {{ max-width: 100% !important; max-height: 70vh; border-radius: 18px; background: #000; }}
[data-testid="stImage"], [data-testid="stImageContainer"] {{ max-width: 100% !important; }}

/* gambar & tombol */
[data-testid="stImage"] img, [data-testid="stImageContainer"] img {{ border-radius: 18px; }}
.stButton > button, .stDownloadButton > button, [data-testid="stBaseButton-secondary"],
[data-testid="stBaseButton-primary"] {{ border-radius: 999px !important; padding: .45rem 1.3rem; font-weight: 500; }}
[data-testid="stBaseButton-primary"] {{ background: {INDIGO}; border-color: {INDIGO}; }}
[data-testid="stFileUploaderDropzone"] {{ border-radius: 20px; background: #f6f5f9; border: 1.5px dashed #c9c7dc; }}
[data-testid="stAlert"] {{ border-radius: 18px; }}
h1, h2, h3, h4 {{ letter-spacing: -.4px; color: {INK}; }}

/* ---------------- hero ---------------- */
.dd-hero {{
  position: relative; height: 470px; border-radius: 28px; overflow: hidden; margin: 2px 0 10px 0;
  background-size: cover; background-position: center;
  box-shadow: inset 0 0 0 1px rgba(255,255,255,.25);
  font-family: 'Outfit', sans-serif;
}}
.dd-hero .pill {{
  position: absolute; top: 18px; padding: 10px 20px; border-radius: 999px;
  background: rgba(255,255,255,.92); color: {INK}; font-size: .9rem; font-weight: 500;
  box-shadow: 0 8px 22px -12px rgba(0,0,0,.5);
}}
.dd-hero .pill.l {{ left: 18px; }} .dd-hero .pill.r {{ right: 18px; }}
.dd-hero .pill b {{ color: #f0a23b; margin-right: 6px; }}
.dd-hero .bar {{
  position: absolute; top: 14px; left: 50%; transform: translateX(-50%);
  display: flex; gap: 28px; padding: 10px 26px; border-radius: 999px;
  background: rgba(255,255,255,.9); box-shadow: 0 8px 22px -12px rgba(0,0,0,.5);
}}
.dd-hero .bar div {{ font-size: .72rem; color: #7b7a90; line-height: 1.15; }}
.dd-hero .bar div b {{ display: block; color: {INK}; font-size: .9rem; font-weight: 600; }}
.dd-hero .title {{
  position: absolute; top: 86px; left: 34px; width: 46%; text-align: left;
  font-size: clamp(2rem, 4.3vw, 3.9rem); font-weight: 500; line-height: 1.02;
  color: rgba(255,255,255,.9); letter-spacing: -1.5px; text-shadow: 0 4px 30px rgba(0,0,0,.45);
}}
.dd-hero .sub {{
  position: absolute; top: calc(98px + 2.1 * clamp(2rem, 4.3vw, 3.9rem)); left: 36px; width: 40%; text-align: left;
  color: rgba(255,255,255,.82); font-size: .98rem; font-weight: 300; line-height: 1.4;
}}
.dd-hero .card {{
  position: absolute; bottom: 16px; left: 16px; width: 300px; padding: 18px 20px;
  background: rgba(255,255,255,.95); border-radius: 24px; color: {INK};
  box-shadow: 0 18px 40px -20px rgba(0,0,0,.6);
}}
.dd-hero .card h4 {{ margin: 0 0 4px 0; font-size: 1.05rem; font-weight: 600; color: {INK}; padding: 0; }}
.dd-hero .card p {{ margin: 0; font-size: .78rem; color: #6b6a80; line-height: 1.35; }}
.dd-hero .card .big {{ font-size: 2.4rem; font-weight: 600; letter-spacing: -1.5px; line-height: 1; margin-top: 10px; }}
.dd-hero .card .big small {{ font-size: .8rem; font-weight: 400; color: #6b6a80; letter-spacing: 0; margin-left: 6px; }}
.dd-hero .glass {{
  position: absolute; bottom: 16px; right: 16px; width: 290px; padding: 18px 20px;
  background: rgba(255,255,255,.22); backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);
  border: 1px solid rgba(255,255,255,.45); border-radius: 24px; color: #fff;
}}
.dd-hero .glass h4 {{ margin: 0 0 6px 0; font-size: 1.05rem; font-weight: 600; color: #fff; padding: 0; }}
.dd-hero .glass p {{ margin: 0 0 10px 0; font-size: .78rem; line-height: 1.4; color: rgba(255,255,255,.9); }}
.dd-hero .chip {{
  display: inline-block; margin: 0 6px 4px 0; padding: 4px 10px; border-radius: 999px;
  background: rgba(255,255,255,.9); color: {INK}; font-size: .72rem; font-weight: 500;
}}
.dd-hero .logo {{
  position: absolute; bottom: 22px; left: 50%; transform: translateX(-50%);
  width: 64px; height: 64px; border-radius: 50%; background: {INDIGO}; color: #fff;
  display: flex; align-items: center; justify-content: center; font-size: 1.7rem;
  box-shadow: 0 12px 30px -10px rgba(43,42,122,.9); border: 3px solid rgba(255,255,255,.85);
}}
@media (max-width: 900px) {{
  [data-testid="stMain"] {{ padding-left: 8px; padding-right: 8px; }}
  [data-testid="stMainBlockContainer"], .block-container {{ border-radius: 22px; padding: 1rem .9rem 1.6rem !important; margin-top: 3.2rem; }}
  /* hero di HP: teks mengalir biasa (tidak absolut) agar tidak saling menumpuk */
  .dd-hero {{ height: auto; min-height: 0; padding: 62px 20px 26px; border-radius: 22px; }}
  .dd-hero .card, .dd-hero .glass, .dd-hero .bar, .dd-hero .logo {{ display: none; }}
  .dd-hero::after {{ content: ''; position: absolute; inset: 0; background: linear-gradient(90deg, rgba(0,0,0,.62), rgba(0,0,0,.15)); }}
  .dd-hero .title, .dd-hero .sub {{ position: relative; z-index: 1; top: auto; left: auto; width: 100%; max-width: 30rem; }}
  .dd-hero .pill {{ z-index: 2; }}
  .dd-hero .title {{ font-size: clamp(1.9rem, 8.5vw, 2.6rem); letter-spacing: -1px; }}
  .dd-hero .sub {{ margin-top: 12px; font-size: .92rem; }}
  .dd-hero .pill {{ top: 14px; padding: 6px 12px; font-size: .74rem; white-space: nowrap; }}
  .dd-hero .pill.l {{ left: 12px; }} .dd-hero .pill.r {{ right: 12px; }}
  [role="tab"] {{ padding: 7px 13px !important; }}
}}
</style>
"""


def inject_css(st):
    st.markdown(CSS, unsafe_allow_html=True)


@lru_cache(maxsize=4)
def _b64(path):
    return base64.b64encode(Path(path).read_bytes()).decode()


def hero_html(img_path, model_note):
    bg = f"background-image:url('data:image/jpeg;base64,{_b64(str(img_path))}');" if Path(img_path).exists() else \
        f'background: linear-gradient(135deg, #0e0d1f, {INDIGO});'
    return f"""
<div class="dd-hero" style="{bg}">
  <div class="pill l"><b>↙</b>Citra asli (gelap)</div>
  <div class="bar">
    <div>Dataset<b>ExDark</b></div>
    <div>Enhancement<b>CLAHE · Zero-DCE++</b></div>
    <div>Detektor<b>YOLOv11</b></div>
  </div>
  <div class="pill r">Hasil DarkDet<b style="margin:0 0 0 6px">↗</b></div>
  <div class="title">Lihat di Balik<br>Gelap</div>
  <div class="sub">Cerahkan citra gelap, lalu temukan objek yang tersembunyi di dalamnya.</div>
  <div class="card">
    <h4>Deteksi Objek di Citra Gelap</h4>
    <p>Diuji pada 7.363 citra cahaya rendah ExDark (10 kondisi cahaya).</p>
    <div class="big">12<small>kelas objek</small></div>
  </div>
  <div class="logo">🌙</div>
  <div class="glass">
    <h4>✨ Mode Otomatis</h4>
    <p>DarkDet menilai seberapa gelap citra, lalu memilih metode pencerahan yang paling akurat untuk tingkat
       kegelapan tersebut. {model_note}</p>
    <span class="chip">Tanpa</span><span class="chip">CLAHE</span><span class="chip">Zero-DCE++</span>
  </div>
</div>
"""
