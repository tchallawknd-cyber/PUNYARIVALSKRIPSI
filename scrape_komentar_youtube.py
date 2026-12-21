"""
Skrip Pengambilan Komentar YouTube untuk Skripsi
Judul : Klasifikasi Komentar Toxic pada Konten YouTube Bertema Karhutla
        Menggunakan Multinomial Naive Bayes (Studi Kasus: Kanal Ferry Irwandi)
Output: Excel (.xlsx) dan CSV (.csv) siap tahap pelabelan (toxic / non_toxic).

Cara pakai:
1) Install dependensi:
   pip install openpyxl youtube-comment-downloader requests

2) Jalankan (tanpa API key - langsung jalan):
   python scrape_komentar_youtube.py

   Atau dengan YouTube Data API v3 resmi (disarankan untuk Bab III):
   $env:YOUTUBE_API_KEY="ISI_API_KEY_ANDA"
   python scrape_komentar_youtube.py
"""

import csv
import os
import sys
from urllib.parse import parse_qs, urlparse

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

# Daftar video YouTube kanal Ferry Irwandi bertema karhutla (bisa tambah link lain di list ini)
VIDEO_URLS = [
    "https://www.youtube.com/watch?v=-W8l4tLeLwY",
]

# Batas maksimal komentar per video (set None jika ingin mengambil semua komentar)
MAX_COMMENTS_PER_VIDEO = 3000

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_XLSX = os.path.join(OUT_DIR, "dataset_komentar_karhutla_ferry_irwandi.xlsx")
OUT_CSV = os.path.join(OUT_DIR, "dataset_komentar_karhutla_ferry_irwandi.csv")

COLUMNS = [
    "no",
    "video_id",
    "comment_id",
    "author",
    "published_at",
    "like_count",
    "is_reply",
    "komentar_asli",
    "label",
]


def extract_video_id(url: str) -> str:
    parsed = urlparse(url)
    if parsed.hostname in ("youtu.be",):
        return parsed.path.lstrip("/")
    qs = parse_qs(parsed.query)
    if "v" in qs:
        return qs["v"][0]
    raise ValueError(f"Video ID tidak ditemukan pada URL: {url}")


def fetch_via_youtube_api(video_id: str, api_key: str, limit: int | None) -> list[dict]:
    import requests

    rows = []
    page_token = None
    url = "https://www.googleapis.com/youtube/v3/commentThreads"

    while True:
        params = {
            "part": "snippet,replies",
            "videoId": video_id,
            "maxResults": 100,
            "textFormat": "plainText",
            "key": api_key,
        }
        if page_token:
            params["pageToken"] = page_token

        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()

        for item in data.get("items", []):
            top = item["snippet"]["topLevelComment"]
            s = top["snippet"]
            rows.append({
                "video_id": video_id,
                "comment_id": top["id"],
                "author": s.get("authorDisplayName", ""),
                "published_at": s.get("publishedAt", ""),
                "like_count": s.get("likeCount", 0),
                "is_reply": False,
                "komentar_asli": s.get("textDisplay", "").strip(),
            })
            if limit and len(rows) >= limit:
                return rows

            for rep in item.get("replies", {}).get("comments", []):
                rs = rep["snippet"]
                rows.append({
                    "video_id": video_id,
                    "comment_id": rep["id"],
                    "author": rs.get("authorDisplayName", ""),
                    "published_at": rs.get("publishedAt", ""),
                    "like_count": rs.get("likeCount", 0),
                    "is_reply": True,
                    "komentar_asli": rs.get("textDisplay", "").strip(),
                })
                if limit and len(rows) >= limit:
                    return rows

        print(f"  [API v3] {video_id}: terkumpul {len(rows)} komentar...", flush=True)
        page_token = data.get("nextPageToken")
        if not page_token:
            break

    return rows


def fetch_via_downloader(video_id: str, limit: int | None) -> list[dict]:
    from youtube_comment_downloader import SORT_BY_RECENT, YoutubeCommentDownloader

    downloader = YoutubeCommentDownloader()
    rows = []
    for c in downloader.get_comments(video_id, sort_by=SORT_BY_RECENT):
        rows.append({
            "video_id": video_id,
            "comment_id": c.get("cid", ""),
            "author": c.get("author", ""),
            "published_at": c.get("time", ""),
            "like_count": c.get("votes", 0),
            "is_reply": bool(c.get("reply", False)),
            "komentar_asli": (c.get("text") or "").strip(),
        })
        if len(rows) % 250 == 0:
            print(f"  [Downloader] {video_id}: terkumpul {len(rows)} komentar...", flush=True)
        if limit and len(rows) >= limit:
            break

    return rows


def save_outputs(rows: list[dict]) -> None:
    # Simpan CSV (UTF-8 with BOM agar langsung terbaca rapi di Microsoft Excel)
    with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for idx, r in enumerate(rows, start=1):
            writer.writerow({"no": idx, **r, "label": ""})

    # Simpan Excel (.xlsx) rapi dengan header tebal dan lebar kolom otomatis
    wb = Workbook()
    ws = wb.active
    ws.title = "Dataset Komentar"
    ws.append(COLUMNS)

    header_fill = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")

    for idx, r in enumerate(rows, start=1):
        ws.append([
            idx,
            r["video_id"],
            r["comment_id"],
            r["author"],
            r["published_at"],
            r["like_count"],
            "Ya" if r["is_reply"] else "Tidak",
            r["komentar_asli"],
            "",
        ])

    widths = {
        "A": 7,
        "B": 15,
        "C": 26,
        "D": 22,
        "E": 22,
        "F": 12,
        "G": 10,
        "H": 75,
        "I": 15,
    }
    for col, w in widths.items():
        ws.column_dimensions[col].width = w

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    wb.save(OUT_XLSX)


def main() -> None:
    api_key = os.environ.get("YOUTUBE_API_KEY", "").strip()
    mode = "YouTube Data API v3" if api_key else "youtube-comment-downloader (tanpa API key)"
    print(f"Mode pengambilan data: {mode}")

    all_rows = []
    seen_ids = set()

    for url in VIDEO_URLS:
        vid = extract_video_id(url)
        print(f"Mengambil komentar dari video: {vid} ...")
        if api_key:
            fetched = fetch_via_youtube_api(vid, api_key, MAX_COMMENTS_PER_VIDEO)
        else:
            fetched = fetch_via_downloader(vid, MAX_COMMENTS_PER_VIDEO)

        for r in fetched:
            cid = r["comment_id"]
            if cid and cid in seen_ids:
                continue
            if cid:
                seen_ids.add(cid)
            if r["komentar_asli"]:
                all_rows.append(r)

    if not all_rows:
        print("Tidak ada komentar yang berhasil diambil.", file=sys.stderr)
        sys.exit(1)

    save_outputs(all_rows)
    print(f"\nSelesai! Total {len(all_rows)} komentar unik tersimpan:")
    print(f"  - Excel: {OUT_XLSX}")
    print(f"  - CSV  : {OUT_CSV}")


if __name__ == "__main__":
    main()
