"""
Tahap 1: Data Filtering & Pre-Flagging Komentar YouTube
Input : dataset_mentah_raw.csv (disalin otomatis dari hasil scraping)
Output:
  1. dataset_tahap1_filtered.xlsx (3 sheet: Rekap Penyaringan & Label, Dataset Bersih, Arsip Terbuang)
  2. dataset_tahap1_filtered.csv  (data bersih siap pelabelan & pemodelan)
"""

import csv
import os
import re
import shutil
import unicodedata

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PYCACHE_CSV = os.path.join(BASE_DIR, "__pycache__", "dataset_komentar_karhutla_ferry_irwandi.csv")
PYCACHE_XLSX = os.path.join(BASE_DIR, "__pycache__", "dataset_komentar_karhutla_ferry_irwandi.xlsx")

RAW_CSV = os.path.join(BASE_DIR, "dataset_mentah_raw.csv")
RAW_XLSX = os.path.join(BASE_DIR, "dataset_mentah_raw.xlsx")

OUT_XLSX = os.path.join(BASE_DIR, "dataset_tahap1_filtered.xlsx")
OUT_CSV = os.path.join(BASE_DIR, "dataset_tahap1_filtered.csv")

RE_YT_EMOJI = re.compile(r":[a-z0-9_+-]+:", re.I)
RE_MENTION = re.compile(r"@[A-Za-z0-9_.-]+")
RE_URL = re.compile(
    r"(https?://\S+|www\.\S+|youtu\.be/\S+|youtube\.com/\S+|t\.me/\S+|wa\.me/\S+|bit\.ly/\S+)",
    re.I,
)
RE_SPAM = re.compile(
    r"\b(slot\s*gacor|maxwin|situs\s*gacor|judol|judi\s*online|togel\s*online|scatter\s*hitam|subscribe\s*back|sub\s*back)\b",
    re.I,
)
RE_LETTERS = re.compile(r"[A-Za-z]+")

# Kamus kata/pola pemicu kandidat toxic khas kolom komentar YouTube Indonesia (termasuk variasi sensor/singkatan)
TOXIC_PATTERNS = [
    r"\b(t[o0]l[o0]+l+|tlol)\b",
    r"\b(g[o0]bl[o0]+[kg]+|gblk)\b",
    r"\b(bodoh|bdoh|beg[o0]+k*|dungu|idiot|stupid|stpid|oon|blo'?on|pekok|peaa+)\b",
    r"\b(anj[i1e]+n+[gk]+|anjg|anying|asyu|asu+)\b",
    r"\b(bab[i1]+|monyet|kunyuk|bangsat|bngst|bgst|bangk[ae@]+i*|bajingan|keparat|bedebah|sialan|brengsek|biadab|setan|iblis|dajjal)\b",
    r"\b(tai+k*|tahi|tae+k+)\b",
    r"\b(kampungan|norak|sampah|busuk|najis|menjijikkan|penjilat|jongos|kacung|cebong|kadrun|kampret|fuf+af+a+)\b",
    r"\b(k[o0]nt[o0]*l+|knt+l+|memek|mmk|ngent[o0]t|ngntt|peju|jembut|janc[uo]+k|cuk|cok|pantek|puki|pelacur|lonte|jablay|penyefong|nyepong|sepong|cebok\w*)\b",
    r"\b(bacot|bct|cocot|mulut\s*sampah|otak\s*udang|otak\s*kosong|gak\s*punya\s*otak|ga\s*punya\s*otak|biji\s*otaknya)\b",
    r"\b(munafik|hipokrit|pengkhianat|penipu|pembohong|tukang\s*tipu)\b",
    r"\b(gembrot|pincang|muka\s*lu|muka\s*loe|ludahin|tua\s*bangk\w*)\b",
    r"\b(mati\s*aja|mampus|modar+|bakar\s*hidup|ngebunuh|bunuh\s*aja)\b",
]
RE_TOXIC_LIST = [(pat, re.compile(pat, re.I)) for pat in TOXIC_PATTERNS]

REASON_1 = "1. Komentar Pemilik Kanal"
REASON_2 = "2. Kosong atau Duplikat"
REASON_3 = "3. Non-Teks (Emoji/Angka/Simbol)"
REASON_4 = "4. Spam atau Memuat Tautan"
REASON_5 = "5. Komentar 1 Kata Tanpa Konteks"
ALL_REASONS = [REASON_1, REASON_2, REASON_3, REASON_4, REASON_5]


def ensure_raw_backup() -> str:
    if not os.path.exists(RAW_CSV) and os.path.exists(PYCACHE_CSV):
        shutil.copy2(PYCACHE_CSV, RAW_CSV)
    if not os.path.exists(RAW_XLSX) and os.path.exists(PYCACHE_XLSX):
        shutil.copy2(PYCACHE_XLSX, RAW_XLSX)
    if os.path.exists(RAW_CSV):
        return RAW_CSV
    raise FileNotFoundError("File dataset mentah tidak ditemukan.")


def normalize_text(text: str) -> str:
    # Normalisasi NFKC mengubah huruf Unicode bergaya (mis. bold-italic math) kembali ke huruf Latin standar
    t = unicodedata.normalize("NFKC", text or "")
    t = t.replace("\u200b", " ").replace("\xa0", " ")
    t = re.sub(r"[ \t]+", " ", t).strip()
    return t


def parse_likes(val: str) -> int:
    s = unicodedata.normalize("NFKC", str(val or "")).strip().lower()
    if not s:
        return 0
    s_clean = s.replace(",", ".")
    m = re.match(r"^([0-9]+(?:\.[0-9]+)?)\s*(rb|k|jt|m)?$", s_clean)
    if m:
        num = float(m.group(1))
        unit = m.group(2)
        if unit in ("rb", "k"):
            return int(round(num * 1000))
        if unit in ("jt", "m"):
            return int(round(num * 1_000_000))
        return int(round(num))
    digits = re.sub(r"[^0-9]", "", s)
    return int(digits) if digits else 0


def find_toxic_triggers(text: str) -> list[str]:
    cleaned = RE_MENTION.sub(" ", text)
    cleaned = RE_YT_EMOJI.sub(" ", cleaned)
    hits = []
    for _, rx in RE_TOXIC_LIST:
        for m in rx.finditer(cleaned):
            word = m.group(0).lower()
            if word not in hits:
                hits.append(word)
    return hits


def filter_dataset(raw_rows: list[dict]) -> tuple[list[dict], list[dict]]:
    clean_rows = []
    dropped_rows = []
    seen_norm = set()

    for r in raw_rows:
        raw_no = int(r.get("no") or 0)
        author = (r.get("author") or "").strip()
        orig = r.get("komentar_asli") or ""
        norm = normalize_text(orig)

        # Aturan 1: Pemilik kanal
        if author.lower() == "@ferryirwandi":
            dropped_rows.append({**r, "komentar_norm": norm, "alasan": REASON_1})
            continue

        # Aturan 2a: Kosong
        if not norm:
            dropped_rows.append({**r, "komentar_norm": norm, "alasan": REASON_2})
            continue

        # Aturan 4: Spam / URL (dicek sebelum hitung kata supaya URL tidak dihitung sebagai kata)
        if RE_URL.search(norm) or RE_SPAM.search(norm):
            dropped_rows.append({**r, "komentar_norm": norm, "alasan": REASON_4})
            continue

        # Bersihkan @mention dan :yt-emoji: untuk cek kandungan huruf & duplikat substansi
        body = RE_MENTION.sub(" ", norm)
        body = RE_YT_EMOJI.sub(" ", body)
        words = [w for w in RE_LETTERS.findall(body) if len(w) >= 2]

        # Aturan 3: Non-teks (hanya emoji, angka, tanda baca)
        if not words:
            dropped_rows.append({**r, "komentar_norm": norm, "alasan": REASON_3})
            continue

        # Aturan 2b: Duplikat substansi teks
        dedup_key = re.sub(r"\s+", " ", body.lower()).strip()
        if dedup_key in seen_norm:
            dropped_rows.append({**r, "komentar_norm": norm, "alasan": REASON_2})
            continue

        triggers = find_toxic_triggers(norm)

        # Aturan 5: Komentar 1 kata generik tanpa indikasi toxic (mis. "hallo", "mantap", "amin", "dihhh")
        if len(words) == 1 and not triggers:
            dropped_rows.append({**r, "komentar_norm": norm, "alasan": REASON_5})
            continue

        seen_norm.add(dedup_key)
        clean_rows.append({
            "no_mentah": raw_no,
            "video_id": r.get("video_id", ""),
            "comment_id": r.get("comment_id", ""),
            "author": author,
            "published_at": r.get("published_at", ""),
            "like_count": parse_likes(r.get("like_count")),
            "is_reply": r.get("is_reply", ""),
            "komentar_asli": norm,
            "saran_awal": "kandidat_toxic" if triggers else "kandidat_non_toxic",
            "label": "",
            "kata_pemicu": ", ".join(triggers),
        })

    return clean_rows, dropped_rows


def write_outputs(clean_rows: list[dict], dropped_rows: list[dict]) -> None:
    # 1. Simpan CSV bersih
    csv_cols = [
        "no",
        "no_mentah",
        "video_id",
        "comment_id",
        "author",
        "published_at",
        "like_count",
        "is_reply",
        "komentar_asli",
        "saran_awal",
        "label",
        "kata_pemicu",
    ]
    with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_cols)
        writer.writeheader()
        for idx, r in enumerate(clean_rows, start=1):
            writer.writerow({"no": idx, **r})

    # 2. Simpan Workbook Excel 3 Sheet dengan Rumus Dinamis
    wb = Workbook()
    font_name = "Times New Roman"
    thin = Side(border_style="thin", color="CBD5E1")
    border_all = Border(left=thin, right=thin, top=thin, bottom=thin)

    navy_fill = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    sub_fill = PatternFill(start_color="E2E8F0", end_color="E2E8F0", fill_type="solid")
    input_fill = PatternFill(start_color="FEF9C3", end_color="FEF9C3", fill_type="solid")
    tox_fill = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")
    ok_fill = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")

    f_title = Font(name=font_name, size=14, bold=True, color="1B365D")
    f_sec = Font(name=font_name, size=12, bold=True, color="1B365D")
    f_hdr = Font(name=font_name, size=11, bold=True, color="FFFFFF")
    f_bold = Font(name=font_name, size=11, bold=True, color="000000")
    f_reg = Font(name=font_name, size=11, color="000000")
    f_note = Font(name=font_name, size=10, italic=True, color="334155")

    n_clean = len(clean_rows)
    n_drop = len(dropped_rows)
    clean_end = max(2, n_clean + 1)
    drop_end = max(2, n_drop + 1)

    # --- SHEET 1: Rekap Penyaringan & Label ---
    ws1 = wb.active
    ws1.title = "Rekap Penyaringan & Label"

    ws1["A1"] = "REKAPITULASI TAHAP 1 (DATA FILTERING) & PROGRES PELABELAN"
    ws1["A1"].font = f_title
    ws1["A2"] = "Sumber data: Komentar video YouTube Ferry Irwandi (-W8l4tLeLwY) | Seluruh angka dihitung otomatis dengan rumus Excel."
    ws1["A2"].font = f_note

    ws1["A4"] = "A. Tabel Rekapitulasi Penyaringan Data (Siap Dikutip ke Bab III / Bab IV)"
    ws1["A4"].font = f_sec

    headers_a = ["Tahap / Kriteria Penyaringan", "Status", "Jumlah Baris", "Persentase"]
    for col_i, h in enumerate(headers_a, start=1):
        c = ws1.cell(row=5, column=col_i, value=h)
        c.fill = navy_fill
        c.font = f_hdr
        c.alignment = Alignment(horizontal="center", vertical="center")
        c.border = border_all

    # Row 6: Total raw
    ws1.cell(row=6, column=1, value="Data mentah hasil scraping").font = f_bold
    ws1.cell(row=6, column=2, value="Data Awal").font = f_reg
    c_raw = ws1.cell(
        row=6,
        column=3,
        value=f"=COUNTA('Dataset Bersih'!A2:A{clean_end})+COUNTA('Arsip Terbuang'!A2:A{drop_end})",
    )
    c_raw.font = f_bold
    c_raw.number_format = "#,##0"
    c_raw_pct = ws1.cell(row=6, column=4, value="=IF(C6=0,0,C6/C6)")
    c_raw_pct.font = f_bold
    c_raw_pct.number_format = "0.0%"

    # Rows 7..11: 5 filter reasons
    for idx, reason in enumerate(ALL_REASONS, start=7):
        ws1.cell(row=idx, column=1, value=f"Dihapus: {reason}").font = f_reg
        ws1.cell(row=idx, column=2, value="Dibuang").font = f_reg
        c_cnt = ws1.cell(
            row=idx,
            column=3,
            value=f"=COUNTIF('Arsip Terbuang'!$E$2:$E${drop_end},\"{reason}\")",
        )
        c_cnt.font = f_reg
        c_cnt.number_format = "#,##0"
        c_pct = ws1.cell(row=idx, column=4, value=f"=IF($C$6=0,0,C{idx}/$C$6)")
        c_pct.font = f_reg
        c_pct.number_format = "0.0%"

    # Row 12: Total dropped
    ws1.cell(row=12, column=1, value="Total data tereliminasi pada tahap filtering").font = f_bold
    ws1.cell(row=12, column=2, value="Subtotal Dibuang").font = f_bold
    c_sub = ws1.cell(row=12, column=3, value="=SUM(C7:C11)")
    c_sub.font = f_bold
    c_sub.number_format = "#,##0"
    c_sub_pct = ws1.cell(row=12, column=4, value="=IF($C$6=0,0,C12/$C$6)")
    c_sub_pct.font = f_bold
    c_sub_pct.number_format = "0.0%"

    # Row 13: Clean total
    ws1.cell(row=13, column=1, value="Total data bersih siap pelabelan").font = f_bold
    ws1.cell(row=13, column=2, value="Lolos Filtering").font = f_bold
    c_cln = ws1.cell(row=13, column=3, value="=C6-C12")
    c_cln.font = f_bold
    c_cln.number_format = "#,##0"
    c_cln_pct = ws1.cell(row=13, column=4, value="=IF($C$6=0,0,C13/$C$6)")
    c_cln_pct.font = f_bold
    c_cln_pct.number_format = "0.0%"

    for r_i in range(6, 14):
        for c_i in range(1, 5):
            cell = ws1.cell(row=r_i, column=c_i)
            cell.border = border_all
            if r_i in (6, 12, 13):
                cell.fill = sub_fill
            if c_i == 2:
                cell.alignment = Alignment(horizontal="center")

    # Section B: Labeling Progress
    ws1["A15"] = "B. Pemantauan Progres Pelabelan Manual pada Sheet 'Dataset Bersih'"
    ws1["A15"].font = f_sec

    headers_b = ["Kategori / Status Label", "Keterangan", "Jumlah Baris", "Persentase"]
    for col_i, h in enumerate(headers_b, start=1):
        c = ws1.cell(row=16, column=col_i, value=h)
        c.fill = navy_fill
        c.font = f_hdr
        c.alignment = Alignment(horizontal="center", vertical="center")
        c.border = border_all

    b_rows = [
        (
            "Saran awal: kandidat_toxic",
            "Terdeteksi kamus kata kasar (bantu cek cepat)",
            f"=COUNTIF('Dataset Bersih'!$I$2:$I${clean_end},\"kandidat_toxic\")",
        ),
        (
            "Saran awal: kandidat_non_toxic",
            "Tidak terdeteksi kata kasar di kamus awal",
            f"=COUNTIF('Dataset Bersih'!$I$2:$I${clean_end},\"kandidat_non_toxic\")",
        ),
        (
            "Label final: toxic",
            "Sudah diverifikasi peneliti sebagai toxic",
            f"=COUNTIF('Dataset Bersih'!$J$2:$J${clean_end},\"toxic\")",
        ),
        (
            "Label final: non_toxic",
            "Sudah diverifikasi peneliti sebagai non_toxic",
            f"=COUNTIF('Dataset Bersih'!$J$2:$J${clean_end},\"non_toxic\")",
        ),
        (
            "Belum dilabeli (kosong)",
            "Kolom J (label) masih kosong",
            f"=COUNTBLANK('Dataset Bersih'!$J$2:$J${clean_end})",
        ),
    ]
    for offset, (kat, ket, formula) in enumerate(b_rows):
        r_i = 17 + offset
        ws1.cell(row=r_i, column=1, value=kat).font = f_bold if "Label final" in kat else f_reg
        ws1.cell(row=r_i, column=2, value=ket).font = f_reg
        c_v = ws1.cell(row=r_i, column=3, value=formula)
        c_v.font = f_bold if "Label final" in kat else f_reg
        c_v.number_format = "#,##0"
        c_p = ws1.cell(row=r_i, column=4, value=f"=IF($C$13=0,0,C{r_i}/$C$13)")
        c_p.font = f_bold if "Label final" in kat else f_reg
        c_p.number_format = "0.0%"
        for c_i in range(1, 5):
            ws1.cell(row=r_i, column=c_i).border = border_all

    ws1["A23"] = "Panduan Pengisian (Legend):"
    ws1["A23"].font = f_sec
    notes = [
        "1. Buka tab 'Dataset Bersih'. Sel berwarna KUNING MUDA pada Kolom J (label) adalah sel input yang wajib diisi manual ('toxic' atau 'non_toxic' lewat dropdown).",
        "2. Gunakan filter pada Kolom I (saran_awal = kandidat_toxic) dan lihat Kolom K (kata_pemicu) untuk memverifikasi komentar toxic terlebih dahulu dengan cepat.",
        "3. Hati-hati terhadap komentar kritik keras yang tidak memuat makian/serangan personal: beri label 'non_toxic'. Sebaliknya, sarkasme/hinaan halus tetap beri label 'toxic'.",
        "4. Tab 'Arsip Terbuang' menyimpan seluruh baris yang dihapus beserta alasannya sebagai bukti transparansi data saat bimbingan atau sidang.",
    ]
    for i, nt in enumerate(notes, start=24):
        ws1.cell(row=i, column=1, value=nt).font = f_note

    ws1.column_dimensions["A"].width = 46
    ws1.column_dimensions["B"].width = 44
    ws1.column_dimensions["C"].width = 16
    ws1.column_dimensions["D"].width = 14

    # --- SHEET 2: Dataset Bersih ---
    ws2 = wb.create_sheet(title="Dataset Bersih")
    headers_2 = [
        "no",
        "no_mentah",
        "video_id",
        "author",
        "published_at",
        "like_count",
        "is_reply",
        "komentar_asli",
        "saran_awal",
        "label",
        "kata_pemicu",
    ]
    ws2.append(headers_2)
    for cell in ws2[1]:
        cell.fill = navy_fill
        cell.font = f_hdr
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = border_all

    for idx, r in enumerate(clean_rows, start=1):
        row_num = idx + 1
        vals = [
            idx,
            r["no_mentah"],
            r["video_id"],
            r["author"],
            r["published_at"],
            r["like_count"],
            r["is_reply"],
            r["komentar_asli"],
            r["saran_awal"],
            r["label"],
            r["kata_pemicu"],
        ]
        ws2.append(vals)
        is_tox = r["saran_awal"] == "kandidat_toxic"
        for c_i in range(1, 12):
            cell = ws2.cell(row=row_num, column=c_i)
            cell.font = f_reg
            cell.border = border_all
            if c_i in (1, 2, 6, 7, 9, 10):
                cell.alignment = Alignment(horizontal="center", vertical="top")
            else:
                cell.alignment = Alignment(
                    horizontal="left", vertical="top", wrap_text=(c_i == 8)
                )
            if c_i == 10:
                cell.fill = input_fill
            elif c_i in (9, 11) and is_tox:
                cell.fill = tox_fill
            else:
                cell.fill = ok_fill

    # Dropdown validasi data untuk kolom J (label)
    dv = DataValidation(type="list", formula1='"toxic,non_toxic"', allow_blank=True)
    dv.error = "Pilih nilai 'toxic' atau 'non_toxic'"
    dv.errorTitle = "Label Tidak Valid"
    ws2.add_data_validation(dv)
    dv.add(f"J2:J{clean_end}")

    widths_2 = [7, 11, 14, 22, 20, 11, 10, 72, 20, 15, 24]
    for i, w in enumerate(widths_2, start=1):
        ws2.column_dimensions[get_column_letter(i)].width = w
    ws2.freeze_panes = "A2"
    ws2.auto_filter.ref = f"A1:K{clean_end}"

    # --- SHEET 3: Arsip Terbuang ---
    ws3 = wb.create_sheet(title="Arsip Terbuang")
    headers_3 = ["no_urut", "no_mentah", "author", "komentar_asli", "alasan_filter"]
    ws3.append(headers_3)
    for cell in ws3[1]:
        cell.fill = navy_fill
        cell.font = f_hdr
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = border_all

    for idx, r in enumerate(dropped_rows, start=1):
        row_num = idx + 1
        ws3.append([
            idx,
            int(r.get("no") or 0),
            r.get("author", ""),
            r.get("komentar_asli", ""),
            r["alasan"],
        ])
        for c_i in range(1, 6):
            cell = ws3.cell(row=row_num, column=c_i)
            cell.font = f_reg
            cell.border = border_all
            cell.alignment = Alignment(
                horizontal="center" if c_i in (1, 2) else "left",
                vertical="top",
                wrap_text=(c_i == 4),
            )

    widths_3 = [9, 11, 22, 70, 34]
    for i, w in enumerate(widths_3, start=1):
        ws3.column_dimensions[get_column_letter(i)].width = w
    ws3.freeze_panes = "A2"
    ws3.auto_filter.ref = f"A1:E{drop_end}"

    wb.save(OUT_XLSX)


def main() -> None:
    src_csv = ensure_raw_backup()
    with open(src_csv, encoding="utf-8-sig") as f:
        raw_rows = list(csv.DictReader(f))

    clean_rows, dropped_rows = filter_dataset(raw_rows)
    write_outputs(clean_rows, dropped_rows)

    reason_counts = {k: 0 for k in ALL_REASONS}
    for d in dropped_rows:
        reason_counts[d["alasan"]] += 1

    tox_cand = sum(1 for c in clean_rows if c["saran_awal"] == "kandidat_toxic")
    non_cand = len(clean_rows) - tox_cand

    print(f"Data mentah          : {len(raw_rows)}")
    for k, v in reason_counts.items():
        print(f"  - {k:<34}: -{v}")
    print(f"Total dibuang        : -{len(dropped_rows)}")
    print(f"Data bersih          : {len(clean_rows)}")
    print(f"  * kandidat_toxic    : {tox_cand}")
    print(f"  * kandidat_non_toxic: {non_cand}")
    print(f"\nTersimpan di:\n  - {OUT_XLSX}\n  - {OUT_CSV}")


if __name__ == "__main__":
    main()
