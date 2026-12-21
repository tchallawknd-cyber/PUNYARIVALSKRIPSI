"""
Server web Flask localhost untuk Klasifikasi Komentar Toxic pada Konten YouTube
Bertema Karhutla Menggunakan Multinomial Naive Bayes (Studi Kasus: Kanal Ferry Irwandi).
"""

from __future__ import annotations

from collections import OrderedDict
import csv
import io
import os
import re
import threading
import uuid
from flask import Flask, jsonify, render_template, request, send_file
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill

from filter_dan_prelabel import filter_dataset
from ml.dataset_store import DatasetStore
from ml.modeling import DEFAULT_MODEL_DIR, MNBClassifierService, train_and_evaluate
from scrape_komentar_youtube import (
    extract_video_id,
    fetch_via_downloader,
    fetch_via_youtube_api,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV_PATH = os.path.join(BASE_DIR, "dataset_tahap1_filtered.csv")
DEFAULT_XLSX_PATH = os.path.join(BASE_DIR, "dataset_tahap1_filtered.xlsx")

COMMENT_COL_CANDIDATES = (
    "komentar_asli",
    "komentar",
    "comment",
    "text",
    "isi_komentar",
    "isi",
    "content",
    "ulasan",
)
AUTHOR_COL_CANDIDATES = ("author", "penulis", "username", "akun", "user", "nama")
LIKE_COL_CANDIDATES = ("like_count", "likes", "like", "suka", "votes")


def _parse_video_id(url_or_id: str) -> str:
    s = (url_or_id or "").strip()
    if not s:
        raise ValueError("URL atau ID video YouTube tidak boleh kosong.")
    try:
        return extract_video_id(s)
    except ValueError:
        m = re.search(r"youtube\.com/(?:shorts|live)/([A-Za-z0-9_-]{11})", s)
        if m:
            return m.group(1)
        if re.fullmatch(r"[A-Za-z0-9_-]{11}", s):
            return s
        raise ValueError(f"ID video YouTube tidak dikenali dari masukan: {s}")


def _decode_csv_bytes(raw_bytes: bytes) -> tuple[list[str], list[dict]]:
    text: str | None = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise ValueError("Pengodean berkas CSV tidak dapat dibaca.")

    sample = text[:4096]
    delimiter = ","
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        delimiter = dialect.delimiter
    except csv.Error:
        first_line = sample.splitlines()[0] if sample.splitlines() else ""
        if first_line.count(";") > first_line.count(","):
            delimiter = ";"

    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    headers = [h.strip() for h in (reader.fieldnames or []) if h and h.strip()]
    if not headers:
        raise ValueError("Berkas CSV tidak memiliki baris judul kolom (header).")

    rows: list[dict] = []
    for raw in reader:
        cleaned = {(k.strip() if k else ""): (v if v is not None else "") for k, v in raw.items() if k}
        rows.append(cleaned)
    return headers, rows


def _read_xlsx_bytes(raw_bytes: bytes) -> tuple[list[str], list[dict]]:
    wb = load_workbook(io.BytesIO(raw_bytes), read_only=True, data_only=True)
    ws = wb["Dataset Bersih"] if "Dataset Bersih" in wb.sheetnames else wb.active
    it = ws.iter_rows(values_only=True)
    first = next(it, None)
    if not first:
        wb.close()
        raise ValueError("Berkas Excel kosong.")
    headers = [str(h).strip() if h is not None else f"col_{i}" for i, h in enumerate(first)]
    rows: list[dict] = []
    for vals in it:
        if not vals or all(v is None or str(v).strip() == "" for v in vals):
            continue
        row = {headers[i]: ("" if i >= len(vals) or vals[i] is None else str(vals[i])) for i in range(len(headers))}
        rows.append(row)
    wb.close()
    return headers, rows


def _pick_column(headers: list[str], candidates: tuple[str, ...], explicit: str | None = None) -> str | None:
    lower_map = {h.lower(): h for h in headers}
    if explicit and explicit.strip():
        return lower_map.get(explicit.strip().lower())
    for c in candidates:
        if c in lower_map:
            return lower_map[c]
    return None


DATASET_EXPORT_COLS = [
    "no", "no_mentah", "video_id", "comment_id", "author", "published_at",
    "like_count", "is_reply", "komentar_asli", "saran_awal", "label",
    "kata_pemicu", "pred_label", "prob_toxic", "prob_non_toxic",
]
BATCH_EXPORT_COLS = [
    "no", "author", "published_at", "like_count", "komentar_asli",
    "pred_label", "prob_toxic", "prob_non_toxic",
]


def _build_export_csv(rows: list[dict], is_dataset: bool = False) -> bytes:
    cols = DATASET_EXPORT_COLS if is_dataset else BATCH_EXPORT_COLS
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    for idx, r in enumerate(rows, start=1):
        out_row = {}
        for col in cols:
            if col == "no":
                out_row[col] = r.get("no", idx)
            elif col == "like_count":
                out_row[col] = r.get("like_count", 0)
            else:
                out_row[col] = r.get(col, "")
        writer.writerow(out_row)
    return buf.getvalue().encode("utf-8-sig")


def _build_export_xlsx(rows: list[dict], is_dataset: bool = False) -> bytes:
    wb = Workbook()
    ws = wb.active
    ws.title = "Dataset & Prediksi MNB" if is_dataset else "Hasil Klasifikasi MNB"
    cols = DATASET_EXPORT_COLS if is_dataset else BATCH_EXPORT_COLS
    ws.append(cols)

    hdr_fill = PatternFill(start_color="1E40AF", end_color="1E40AF", fill_type="solid")
    hdr_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    tox_fill = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")
    safe_fill = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")

    for cell in ws[1]:
        cell.fill = hdr_fill
        cell.font = hdr_font
        cell.alignment = Alignment(horizontal="center", vertical="center")

    pred_col_idx = cols.index("pred_label") + 1
    for idx, r in enumerate(rows, start=1):
        row_num = idx + 1
        pred = r.get("pred_label", "")
        for col_i, col_name in enumerate(cols, start=1):
            if col_name == "no":
                val = r.get("no", idx)
            elif col_name == "like_count":
                val = r.get("like_count", 0)
            else:
                val = r.get(col_name, "")
            c = ws.cell(row=row_num, column=col_i)
            c.value = val
            if isinstance(val, str):
                c.data_type = "s"
        pred_cell = ws.cell(row=row_num, column=pred_col_idx)
        if pred == "toxic":
            pred_cell.fill = tox_fill
        elif pred == "non_toxic":
            pred_cell.fill = safe_fill

    ws.freeze_panes = "A2"
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


def create_app(
    csv_path: str = DEFAULT_CSV_PATH,
    xlsx_path: str = DEFAULT_XLSX_PATH,
    model_dir: str = DEFAULT_MODEL_DIR,
) -> Flask:
    app = Flask(
        __name__,
        template_folder=os.path.join(BASE_DIR, "templates"),
        static_folder=os.path.join(BASE_DIR, "static"),
    )
    app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB

    store = DatasetStore(csv_path=csv_path, xlsx_path=xlsx_path)
    classifier = MNBClassifierService(model_dir=model_dir)
    classifier.load_or_train(store)

    batch_jobs: OrderedDict[str, list[dict]] = OrderedDict()
    jobs_lock = threading.Lock()
    train_lock = threading.Lock()

    def _save_job(records: list[dict]) -> str:
        job_id = uuid.uuid4().hex[:10]
        with jobs_lock:
            batch_jobs[job_id] = records
            while len(batch_jobs) > 10:
                batch_jobs.popitem(last=False)
        return job_id

    def _read_json_object() -> tuple[dict | None, tuple | None]:
        if not request.data:
            return {}, None
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return None, (jsonify({"error": "Isi permintaan JSON harus berupa objek {...}."}), 400)
        return body, None

    @app.errorhandler(413)
    def handle_too_large(_err):
        return jsonify({"error": "Ukuran berkas unggahan melebihi batas maksimum 25 MB."}), 413

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/summary")
    def api_summary():
        return jsonify({
            "dataset": store.get_summary(),
            "evaluation": classifier.get_report(),
        })

    @app.post("/api/predict")
    def api_predict():
        body, err = _read_json_object()
        if err:
            return err
        text = str(body.get("text") or "")
        result = classifier.predict_single(text)
        return jsonify(result)

    @app.get("/api/dataset")
    def api_dataset():
        filter_mode = request.args.get("filter", "all")
        search = request.args.get("search", "")
        try:
            page = int(request.args.get("page", "1"))
            per_page = int(request.args.get("per_page", "25"))
        except ValueError:
            return jsonify({"error": "Parameter halaman tidak valid."}), 400

        page_data = store.query_rows(
            filter_mode=filter_mode,
            search=search,
            page=page,
            per_page=per_page,
        )
        enriched = classifier.predict_batch(page_data["rows"], text_key="komentar_asli")
        page_data["rows"] = enriched
        page_data["summary"] = store.get_summary()
        return jsonify(page_data)

    @app.post("/api/label")
    def api_label():
        body, err = _read_json_object()
        if err:
            return err
        raw_updates = body.get("updates")
        if not isinstance(raw_updates, list) or not raw_updates:
            return jsonify({"error": "Daftar pembaruan label tidak boleh kosong."}), 400
        sync_excel = bool(body.get("sync_excel", True))
        try:
            pairs = [(int(item["no"]), str(item.get("label") or "")) for item in raw_updates]
            res = store.update_labels(pairs, sync_excel=sync_excel)
            res["summary"] = store.get_summary()
            return jsonify(res)
        except (KeyError, TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

    @app.post("/api/sync-excel")
    def api_sync_excel():
        res = store.sync_to_excel()
        res["summary"] = store.get_summary()
        return jsonify(res)

    @app.post("/api/train")
    def api_train():
        body, err = _read_json_object()
        if err:
            return err
        label_mode = str(body.get("label_mode") or "mixed")
        active_scenario = str(body.get("active_scenario") or "smote")
        use_stopwords = bool(body.get("use_stopwords", True))
        use_stemming = bool(body.get("use_stemming", False))
        try:
            test_size = float(body.get("test_size", 0.2))
            alpha_opt = float(body.get("alpha_opt", 0.2))
            with train_lock:
                report = train_and_evaluate(
                    store.get_all_rows(),
                    label_mode=label_mode,
                    test_size=test_size,
                    alpha_opt=alpha_opt,
                    use_stopwords=use_stopwords,
                    use_stemming=use_stemming,
                    active_scenario=active_scenario,
                    model_dir=model_dir,
                )
                classifier.reload()
            return jsonify({
                "evaluation": report,
                "dataset": store.get_summary(),
            })
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    @app.post("/api/batch/csv")
    def api_batch_csv():
        uploaded = request.files.get("file")
        if uploaded is None or not uploaded.filename:
            return jsonify({"error": "Pilih berkas CSV atau Excel terlebih dahulu."}), 400

        fname = uploaded.filename.lower()
        raw_bytes = uploaded.read()
        if not raw_bytes:
            return jsonify({"error": "Berkas yang diunggah kosong."}), 400

        try:
            if fname.endswith(".xlsx"):
                headers, raw_rows = _read_xlsx_bytes(raw_bytes)
            elif fname.endswith(".csv") or fname.endswith(".txt"):
                headers, raw_rows = _decode_csv_bytes(raw_bytes)
            else:
                return jsonify({"error": "Format berkas harus .csv atau .xlsx."}), 400
        except Exception as exc:
            return jsonify({"error": f"Gagal membaca berkas: {exc}"}), 400

        explicit_col = request.form.get("text_column")
        text_col = _pick_column(headers, COMMENT_COL_CANDIDATES, explicit=explicit_col)
        if not text_col:
            return jsonify({
                "error": (
                    "Kolom komentar tidak ditemukan secara otomatis. "
                    f"Kolom yang terdeteksi: {', '.join(headers)}. "
                    "Pastikan ada kolom bernama 'komentar_asli', 'komentar', 'comment', atau 'text'."
                ),
                "columns": headers,
            }), 400

        author_col = _pick_column(headers, AUTHOR_COL_CANDIDATES)
        like_col = _pick_column(headers, LIKE_COL_CANDIDATES)
        apply_filter = str(request.form.get("apply_stage1_filter", "true")).lower() in ("true", "1", "yes", "on")

        standardized: list[dict] = []
        for idx, r in enumerate(raw_rows, start=1):
            standardized.append({
                "no": idx,
                "video_id": r.get("video_id", ""),
                "comment_id": r.get("comment_id", ""),
                "author": r.get(author_col, "") if author_col else "",
                "published_at": r.get("published_at", ""),
                "like_count": r.get(like_col, 0) if like_col else 0,
                "is_reply": r.get("is_reply", False),
                "komentar_asli": str(r.get(text_col, "")).strip(),
            })

        raw_count = len(standardized)
        if apply_filter:
            clean_rows, dropped_rows = filter_dataset(standardized)
            dropped_count = len(dropped_rows)
            for idx, cr in enumerate(clean_rows, start=1):
                cr["no"] = idx
            target_rows = clean_rows
        else:
            dropped_count = 0
            target_rows = [r for r in standardized if r["komentar_asli"]]

        predicted = classifier.predict_batch(target_rows, text_key="komentar_asli")
        tox_cnt = sum(1 for r in predicted if r["pred_label"] == "toxic")
        non_cnt = len(predicted) - tox_cnt
        job_id = _save_job(predicted)

        return jsonify({
            "job_id": job_id,
            "filename": uploaded.filename,
            "text_column": text_col,
            "raw_count": raw_count,
            "dropped_count": dropped_count,
            "total_processed": len(predicted),
            "toxic_count": tox_cnt,
            "non_toxic_count": non_cnt,
            "preview_rows": predicted[:200],
        })

    @app.post("/api/batch/youtube")
    def api_batch_youtube():
        body, err = _read_json_object()
        if err:
            return err
        url = str(body.get("url") or "").strip()
        apply_filter = bool(body.get("apply_stage1_filter", True))
        try:
            limit = max(10, min(5000, int(body.get("limit") or 300)))
            video_id = _parse_video_id(url)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        api_key = os.environ.get("YOUTUBE_API_KEY", "").strip()
        try:
            if api_key:
                fetched = fetch_via_youtube_api(video_id, api_key=api_key, limit=limit)
                source_method = "YouTube Data API v3"
            else:
                fetched = fetch_via_downloader(video_id, limit=limit)
                source_method = "youtube-comment-downloader"
        except Exception as exc:
            return jsonify({
                "error": f"Gagal mengambil komentar dari YouTube (periksa koneksi internet atau URL video): {exc}"
            }), 502

        for idx, r in enumerate(fetched, start=1):
            r["no"] = idx

        raw_count = len(fetched)
        if apply_filter:
            clean_rows, dropped_rows = filter_dataset(fetched)
            dropped_count = len(dropped_rows)
            for idx, cr in enumerate(clean_rows, start=1):
                cr["no"] = idx
            target_rows = clean_rows
        else:
            dropped_count = 0
            target_rows = fetched

        predicted = classifier.predict_batch(target_rows, text_key="komentar_asli")
        tox_cnt = sum(1 for r in predicted if r["pred_label"] == "toxic")
        non_cnt = len(predicted) - tox_cnt
        job_id = _save_job(predicted)

        return jsonify({
            "job_id": job_id,
            "video_id": video_id,
            "source_method": source_method,
            "raw_count": raw_count,
            "dropped_count": dropped_count,
            "total_processed": len(predicted),
            "toxic_count": tox_cnt,
            "non_toxic_count": non_cnt,
            "preview_rows": predicted[:200],
        })

    @app.get("/api/export/<job_id>")
    def api_export(job_id: str):
        fmt = (request.args.get("fmt") or "xlsx").lower()
        is_ds = job_id == "dataset"
        if is_ds:
            records = classifier.predict_batch(store.get_all_rows(), text_key="komentar_asli")
            base_name = "dataset_karhutla_mnb"
        else:
            with jobs_lock:
                records = batch_jobs.get(job_id)
            if records is None:
                return jsonify({"error": "Sesi hasil batch tidak ditemukan atau sudah kedaluwarsa. Jalankan ulang klasifikasi batch."}), 404
            base_name = f"hasil_klasifikasi_mnb_{job_id}"

        if fmt == "csv":
            data_bytes = _build_export_csv(records, is_dataset=is_ds)
            return send_file(
                io.BytesIO(data_bytes),
                mimetype="text/csv; charset=utf-8",
                as_attachment=True,
                download_name=f"{base_name}.csv",
            )

        data_bytes = _build_export_xlsx(records, is_dataset=is_ds)
        return send_file(
            io.BytesIO(data_bytes),
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            as_attachment=True,
            download_name=f"{base_name}.xlsx",
        )

    return app


if __name__ == "__main__":
    flask_app = create_app()
    print("Server Klasifikasi Toxic Karhutla (MNB) aktif di http://127.0.0.1:5000")
    flask_app.run(host="127.0.0.1", port=5000, debug=False)
