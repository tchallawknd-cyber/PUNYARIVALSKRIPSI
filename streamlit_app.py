"""Karhutla Toxic Guard - versi Streamlit (Multinomial Naive Bayes).

Menjalankan: streamlit run streamlit_app.py
Hanya membaca model siap pakai di folder models/. Pelabelan manual dan latih ulang
tetap memakai versi Flask (app.py) karena penyimpanan Streamlit Cloud tidak permanen.
"""
from __future__ import annotations

import io
import os
import re

import pandas as pd
import streamlit as st

from filter_dan_prelabel import filter_dataset
from ml.modeling import DEFAULT_MODEL_DIR, MNBClassifierService
from scrape_komentar_youtube import extract_video_id, fetch_via_downloader, fetch_via_youtube_api

st.set_page_config(page_title="Karhutla Toxic Guard", page_icon="🔥", layout="wide")

PRESETS = {
    "Serangan personal": "Ferry dungu sang provokator",
    "Kemarahan isu karhutla": "Memang biadab., mari kita terus angkat dan usut soal karhutla",
    "Kesaksian relawan Kalteng": "Main ke Kalteng bang, di sinilah titik api terbanyak sekalimantan, kami sebagai relawan udah mulai kelelahan memadamkan api siang malam",
    "Negasi (gak bodoh)": "Komentar warga Kalimantan ini gak bodoh dan jangan diabaikan oleh pemerintah",
}
COMMENT_COLS = ("komentar_asli", "komentar", "comment", "text", "isi_komentar", "isi", "content", "ulasan")
CM_TEXT = {
    "tp": "Komentar toxic yang berhasil ditangkap model.",
    "fn": "Komentar toxic yang lolos dan dianggap aman. Sebisa mungkin ditekan.",
    "fp": "Komentar aman (misalnya kritik pedas soal asap) yang ikut ditandai toxic.",
    "tn": "Komentar aman yang dikenali dengan benar.",
}

st.markdown(
    """
    <style>
      [data-testid="stSidebar"] { background: #0f2a20; }
      [data-testid="stSidebar"] * { color: #dfe8e1 !important; }
      .verdict { padding: 18px 22px; border-radius: 12px; font-size: 26px; font-weight: 700; margin-bottom: 14px; }
      .verdict.toxic { background: #fdefe9; color: #c2330b; border: 1px solid #f4c2ad; }
      .verdict.safe { background: #e9f5ec; color: #23774a; border: 1px solid #b3dbc1; }
      .verdict.neutral { background: #f4f6f2; color: #5e6b63; border: 1px solid #dce2d9; }
      .verdict small { display: block; font-size: 13px; font-weight: 500; opacity: .8; }
      .chip { display: inline-block; padding: 4px 10px; margin: 0 6px 6px 0; border-radius: 6px;
              font: 600 13px monospace; border: 1px solid; }
      .chip.t { color: #c2330b; background: #fdefe9; border-color: #f4c2ad; }
      .chip.s { color: #23774a; background: #e9f5ec; border-color: #b3dbc1; }
      .chip.n { color: #5e6b63; background: #f4f6f2; border-color: #dce2d9; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Memuat model MNB...")
def load_classifier() -> MNBClassifierService:
    clf = MNBClassifierService(model_dir=DEFAULT_MODEL_DIR)
    if clf.get_report() is None:
        st.error("Berkas model tidak ditemukan. Pastikan folder `models/` ikut diunggah.")
        st.stop()
    return clf


def pct(x: float) -> str:
    return f"{x * 100:.1f}".replace(".", ",") + "%"


def read_upload(file, text_col: str) -> tuple[list[dict], str]:
    name = file.name.lower()
    if name.endswith(".xlsx"):
        df = pd.read_excel(file, dtype=str).fillna("")
    else:
        raw = file.getvalue()
        for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                df = pd.read_csv(io.StringIO(raw.decode(enc)), sep=None, engine="python", dtype=str).fillna("")
                break
            except UnicodeDecodeError:
                continue
        else:
            raise ValueError("Pengodean berkas tidak dapat dibaca.")
    lower = {c.lower().strip(): c for c in df.columns}
    col = lower.get(text_col.lower().strip()) if text_col.strip() else next((lower[c] for c in COMMENT_COLS if c in lower), None)
    if not col:
        raise ValueError(f"Kolom komentar tidak ditemukan. Kolom yang ada: {', '.join(map(str, df.columns))}")
    author = next((lower[c] for c in ("author", "penulis", "username", "akun", "user", "nama") if c in lower), None)
    rows = [
        {"no": i, "author": r[author] if author else "", "komentar_asli": str(r[col]).strip(),
         "published_at": "", "like_count": 0}
        for i, (_, r) in enumerate(df.iterrows(), start=1)
    ]
    return rows, col


def to_frame(records: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Penulis": [r.get("author", "") for r in records],
            "Komentar": [r.get("komentar_asli", "") for r in records],
            "Prediksi": ["Toxic" if r["pred_label"] == "toxic" else "Non-Toxic" for r in records],
            "P(Toxic)": [r["prob_toxic"] for r in records],
        }
    )


clf = load_classifier()
report = clf.get_report()
cfg, ds = report["config"], report["dataset"]
active = report["scenarios"][cfg["active_scenario"]]

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## 🔥 Karhutla Toxic Guard")
    st.caption("Multinomial Naive Bayes")
    page = st.radio("Menu", ["Uji Komentar", "Klasifikasi Massal", "Evaluasi Model"], label_visibility="collapsed")
    st.divider()
    st.caption("**Studi Kasus Skripsi**  \nKanal: Ferry Irwandi  \nVideo: -W8l4tLeLwY  \nTema: Isu Karhutla Indonesia")

# ---------- Ringkasan ----------
k1, k2, k3 = st.columns(3)
k1.metric("Total data bersih", f"{ds['total_used']:,}".replace(",", "."))
k2.metric("Toxic / Aman", f"{ds['toxic_count']} / {ds['non_toxic_count']:,}".replace(",", "."))
k3.metric("Recall toxic", pct(active["recall_toxic"]), f"F1 {pct(active['f1_toxic'])}", delta_color="off")
st.divider()

# ---------- Halaman 1: Uji Komentar ----------
if page == "Uji Komentar":
    st.title("Uji satu komentar")
    st.write("Tempel komentar YouTube untuk melihat keputusan model, tahapan prapemrosesan, dan kata yang paling memengaruhi hasil.")
    st.session_state.setdefault("single_text", PRESETS["Serangan personal"])

    left, right = st.columns(2, gap="large")
    with left:
        st.text_area("Teks komentar YouTube", key="single_text", height=190)
        st.caption("Coba contoh nyata dari komentar video karhutla:")
        cols = st.columns(2)
        for i, (label, text) in enumerate(PRESETS.items()):
            if cols[i % 2].button(label, width="stretch"):
                st.session_state.single_text = text
                st.rerun()

    res = clf.predict_single(st.session_state.single_text)
    with right:
        if res.get("empty_tokens"):
            st.markdown('<div class="verdict neutral">Tidak ada token bermakna<small>Dianggap Non-Toxic</small></div>', unsafe_allow_html=True)
        elif res["label"] == "toxic":
            st.markdown(f'<div class="verdict toxic">TOXIC ({pct(res["prob_toxic"])})<small>Selisih log-likelihood {res["log_diff"]:+.3f}</small></div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="verdict safe">NON-TOXIC ({pct(res["prob_non_toxic"])})<small>Selisih log-likelihood {res["log_diff"]:+.3f}</small></div>', unsafe_allow_html=True)

        st.write(f"**Toxic** · P(Toxic | X) = {pct(res['prob_toxic'])}")
        st.progress(min(1.0, float(res["prob_toxic"])))
        st.write(f"**Non-toxic** · P(Non-Toxic | X) = {pct(res['prob_non_toxic'])}")
        st.progress(min(1.0, float(res["prob_non_toxic"])))

        prep = res["preprocess"]
        st.markdown("**Tahapan prapemrosesan**")
        st.markdown(
            f"1. Pembersihan & case folding: `{prep.get('cleaned') or '(kosong)'}`  \n"
            f"2. Normalisasi slang: `{' '.join(prep.get('normalized_tokens') or []) or '(kosong)'}`  \n"
            f"3. Token akhir ke TF-IDF: `{prep.get('final_text') or '(kosong)'}`"
        )

        st.markdown("**Pengaruh tiap kata** (log-odds, positif mendorong ke Toxic)")
        chips = []
        for tk in res.get("token_contributions") or []:
            if not tk["in_vocab"]:
                chips.append(f'<span class="chip n">{tk["token"]} (OOV)</span>')
            else:
                lo = tk["log_odds"]
                cls = "t" if lo > 0.15 else ("s" if lo < -0.15 else "n")
                chips.append(f'<span class="chip {cls}">{tk["token"]} ({lo:+.2f})</span>')
        st.markdown("".join(chips) or "_Tidak ada fitur kata yang dievaluasi._", unsafe_allow_html=True)

# ---------- Halaman 2: Klasifikasi Massal ----------
elif page == "Klasifikasi Massal":
    st.title("Klasifikasi massal")
    st.write("Unggah berkas komentar atau ambil langsung dari video YouTube, lalu klasifikasikan dengan model aktif.")
    mode = st.radio("Sumber data", ["Unggah CSV / Excel", "Ambil dari YouTube"], horizontal=True)
    apply_filter = st.checkbox("Terapkan penyaringan Tahap 1 (hapus spam, tautan, emoji murni, duplikat)", value=True)

    rows, raw_count, info = None, 0, ""
    if mode == "Unggah CSV / Excel":
        up = st.file_uploader("Berkas komentar (.csv atau .xlsx)", type=["csv", "xlsx", "txt"])
        col_name = st.text_input("Nama kolom komentar (opsional, otomatis terdeteksi)", placeholder="komentar_asli")
        if up and st.button("Proses & klasifikasikan", type="primary"):
            try:
                rows, used_col = read_upload(up, col_name)
                info = f"Kolom komentar: `{used_col}`"
            except Exception as exc:
                st.error(str(exc))
    else:
        url = st.text_input("Tautan atau ID video YouTube", value="https://www.youtube.com/watch?v=-W8l4tLeLwY")
        limit = st.selectbox("Batas komentar", [100, 300, 1000], index=1)
        if st.button("Ambil & klasifikasikan", type="primary"):
            try:
                try:
                    vid = extract_video_id(url.strip())
                except ValueError:
                    m = re.search(r"youtube\.com/(?:shorts|live)/([A-Za-z0-9_-]{11})", url)
                    vid = m.group(1) if m else (url.strip() if re.fullmatch(r"[A-Za-z0-9_-]{11}", url.strip()) else None)
                    if not vid:
                        raise ValueError("ID video YouTube tidak dikenali.")
                key = os.environ.get("YOUTUBE_API_KEY") or st.secrets.get("YOUTUBE_API_KEY", "")
                with st.spinner("Mengambil komentar..."):
                    rows = fetch_via_youtube_api(vid, api_key=key, limit=limit) if key else fetch_via_downloader(vid, limit=limit)
                for i, r in enumerate(rows, start=1):
                    r["no"] = i
                info = f"Video `{vid}`"
            except Exception as exc:
                st.error(f"Gagal mengambil komentar (YouTube kadang memblokir server cloud): {exc}")

    if rows is not None:
        raw_count = len(rows)
        if apply_filter:
            rows, _dropped = filter_dataset(rows)
        else:
            rows = [r for r in rows if r.get("komentar_asli")]
        st.session_state.batch = clf.predict_batch(rows, text_key="komentar_asli")
        st.session_state.batch_info = f"{info} · {raw_count} mentah → {len(rows)} diproses"

    if st.session_state.get("batch"):
        df = to_frame(st.session_state.batch)
        tox = int((df["Prediksi"] == "Toxic").sum())
        st.success(st.session_state.batch_info)
        a, b, c = st.columns(3)
        a.metric("Diproses", len(df))
        b.metric("Toxic", tox)
        c.metric("Non-Toxic", len(df) - tox)
        view = st.radio("Tampilkan", ["Semua", "Toxic", "Non-Toxic"], horizontal=True)
        shown = df if view == "Semua" else df[df["Prediksi"] == view]
        st.dataframe(
            shown, width="stretch", hide_index=True, height=420,
            column_config={"P(Toxic)": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)},
        )
        st.download_button("Unduh hasil (.csv)", df.to_csv(index=False).encode("utf-8-sig"), "hasil_klasifikasi.csv", "text/csv")

# ---------- Halaman 3: Evaluasi ----------
else:
    st.title("Evaluasi model")
    st.write("Perbandingan pada data uji terstratifikasi antara MNB Standar dan MNB + TF-IDF + SMOTE.")
    keys = list(report["scenarios"])
    names = {k: report["scenarios"][k]["title"] for k in keys}
    sel = st.radio("Skenario", keys, index=keys.index(cfg["active_scenario"]), format_func=names.get, horizontal=True)
    sc = report["scenarios"][sel]
    cm = sc["confusion_matrix"]

    m = st.columns(4)
    m[0].metric("Akurasi", pct(sc["accuracy"]))
    m[1].metric("Presisi toxic", pct(sc["precision_toxic"]))
    m[2].metric("Recall toxic", pct(sc["recall_toxic"]))
    m[3].metric("F1 toxic", pct(sc["f1_toxic"]))

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.subheader(f"Confusion matrix ({cm['total_test']} data uji)")
        st.dataframe(
            pd.DataFrame(
                [[cm["tp"], cm["fn"]], [cm["fp"], cm["tn"]]],
                index=["Aktual: Toxic", "Aktual: Non-Toxic"],
                columns=["Prediksi: Toxic", "Prediksi: Non-Toxic"],
            ),
            width="stretch",
        )
        for k, label in (("tp", "True Positive"), ("fn", "False Negative"), ("fp", "False Positive"), ("tn", "True Negative")):
            st.caption(f"**{label} ({k.upper()})**: {CM_TEXT[k]}")
    with c2:
        st.subheader("Perbandingan skenario")
        st.dataframe(
            pd.DataFrame(
                [
                    {"Skenario": s["title"], "Sampel latih": s["train_samples"], "Akurasi": pct(s["accuracy"]),
                     "Recall toxic": pct(s["recall_toxic"]), "F1 toxic": pct(s["f1_toxic"]), "Macro F1": pct(s["macro_f1"])}
                    for s in report["scenarios"].values()
                ]
            ),
            width="stretch", hide_index=True,
        )

    t1, t2 = st.columns(2, gap="large")
    tf = report.get("top_features", {})
    for col, key, title in ((t1, "top_toxic", "Fitur penciri Toxic terkuat"), (t2, "top_non_toxic", "Fitur penciri Non-Toxic terkuat")):
        with col:
            st.subheader(title)
            items = tf.get(key) or []
            if items:
                st.dataframe(
                    pd.DataFrame(items).rename(columns={"feature": "Fitur", "log_odds": "Log-odds", "doc_freq": "Frekuensi dok."}),
                    width="stretch", hide_index=True,
                )
            else:
                st.caption("Tidak ada data.")
