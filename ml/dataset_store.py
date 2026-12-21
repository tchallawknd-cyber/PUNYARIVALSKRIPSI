"""
Modul penyimpanan dan pembacaan dataset komentar YouTube bersih.
Menyinkronkan perubahan kolom `label` secara atomik ke berkas CSV dan Kolom J
lembar 'Dataset Bersih' pada berkas Excel 3 sheet tanpa merusak rumus rekapitulasi.
"""

from __future__ import annotations

import csv
import math
import os
import threading
from openpyxl import load_workbook

VALID_LABELS: frozenset[str] = frozenset({"toxic", "non_toxic", ""})

CSV_COLUMNS: list[str] = [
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


class DatasetStore:
    def __init__(self, csv_path: str, xlsx_path: str) -> None:
        self.csv_path = csv_path
        self.xlsx_path = xlsx_path
        self._pending_marker = self.xlsx_path + ".pending_sync"
        self._lock = threading.RLock()
        self._excel_pending_sync = os.path.exists(self._pending_marker)
        self._fieldnames: list[str] = list(CSV_COLUMNS)
        self._rows: list[dict] = []
        self._by_no: dict[int, dict] = {}
        self._load()

    def _set_pending_sync(self, pending: bool) -> None:
        self._excel_pending_sync = pending
        try:
            if pending:
                with open(self._pending_marker, "w", encoding="utf-8") as f:
                    f.write("pending")
            elif os.path.exists(self._pending_marker):
                os.remove(self._pending_marker)
        except OSError:
            pass

    def _load(self) -> None:
        with self._lock:
            if not os.path.exists(self.csv_path):
                raise FileNotFoundError(f"Berkas dataset CSV tidak ditemukan: {self.csv_path}")

            with open(self.csv_path, "r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames:
                    self._fieldnames = list(reader.fieldnames)
                rows = []
                by_no: dict[int, dict] = {}
                for raw in reader:
                    no_val = int(raw.get("no") or 0)
                    lbl = (raw.get("label") or "").strip().lower()
                    if lbl not in VALID_LABELS:
                        lbl = ""
                    row = dict(raw)
                    row["no"] = no_val
                    row["like_count"] = int(float(raw.get("like_count") or 0))
                    row["label"] = lbl
                    rows.append(row)
                    by_no[no_val] = row

            # Ambil label dari Excel hanya bila tidak ada sinkronisasi CSV->Excel yang tertunda
            excel_hydrated = False
            if os.path.exists(self.xlsx_path) and not self._excel_pending_sync:
                wb = None
                try:
                    wb = load_workbook(self.xlsx_path, read_only=True, data_only=False)
                    if "Dataset Bersih" in wb.sheetnames:
                        ws = wb["Dataset Bersih"]
                        for xl_row in ws.iter_rows(min_row=2, values_only=True):
                            if not xl_row or xl_row[0] is None:
                                continue
                            no_xl = int(xl_row[0])
                            lbl_xl = str(xl_row[9] or "").strip().lower() if len(xl_row) > 9 else ""
                            if lbl_xl in ("toxic", "non_toxic") and no_xl in by_no and not by_no[no_xl]["label"]:
                                by_no[no_xl]["label"] = lbl_xl
                                excel_hydrated = True
                except OSError:
                    pass
                finally:
                    if wb is not None:
                        wb.close()

            self._rows = rows
            self._by_no = by_no
            if excel_hydrated:
                self._write_csv_atomic()

    def _write_csv_atomic(self) -> None:
        tmp_path = self.csv_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self._fieldnames)
            writer.writeheader()
            for r in self._rows:
                writer.writerow(r)
        os.replace(tmp_path, self.csv_path)

    def _write_excel_labels(self, target_map: dict[int, str]) -> tuple[bool, str | None]:
        if not os.path.exists(self.xlsx_path):
            return False, "Berkas Excel dataset tidak ditemukan."

        tmp_xlsx = self.xlsx_path + ".tmp.xlsx"
        wb = None
        try:
            wb = load_workbook(self.xlsx_path)
            if "Dataset Bersih" in wb.sheetnames:
                ws = wb["Dataset Bersih"]
                for row_idx in range(2, ws.max_row + 1):
                    cell_no = ws.cell(row=row_idx, column=1).value
                    if cell_no is None:
                        continue
                    try:
                        no_int = int(cell_no)
                    except (TypeError, ValueError):
                        continue
                    if no_int in target_map:
                        val = target_map[no_int]
                        ws.cell(row=row_idx, column=10).value = val if val else None
            wb.save(tmp_xlsx)
            wb.close()
            wb = None
            os.replace(tmp_xlsx, self.xlsx_path)
            self._set_pending_sync(False)
            return True, None
        except (PermissionError, OSError):
            if wb is not None:
                try:
                    wb.close()
                except Exception:
                    pass
            if os.path.exists(tmp_xlsx):
                try:
                    os.remove(tmp_xlsx)
                except OSError:
                    pass
            self._set_pending_sync(True)
            return (
                False,
                "Label tersimpan aman di CSV, tetapi berkas Excel sedang terkunci (kemungkinan sedang dibuka di Microsoft Excel). Tutup Excel lalu klik Sinkronkan Excel.",
            )

    def get_all_rows(self) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._rows]

    def get_summary(self) -> dict:
        with self._lock:
            total = len(self._rows)
            k_tox = sum(1 for r in self._rows if r.get("saran_awal") == "kandidat_toxic")
            k_non = total - k_tox
            m_tox = sum(1 for r in self._rows if r.get("label") == "toxic")
            m_non = sum(1 for r in self._rows if r.get("label") == "non_toxic")
            unlabeled = total - (m_tox + m_non)
            return {
                "total_clean": total,
                "kandidat_toxic": k_tox,
                "kandidat_non_toxic": k_non,
                "manual_toxic": m_tox,
                "manual_non_toxic": m_non,
                "manual_total": m_tox + m_non,
                "unlabeled": unlabeled,
                "excel_pending_sync": self._excel_pending_sync,
            }

    def query_rows(
        self,
        filter_mode: str = "all",
        search: str = "",
        page: int = 1,
        per_page: int = 25,
    ) -> dict:
        q = (search or "").strip().lower()
        page = max(1, int(page))
        per_page = max(1, min(200, int(per_page)))

        with self._lock:
            matched: list[dict] = []
            for r in self._rows:
                lbl = r.get("label") or ""
                saran = r.get("saran_awal") or ""
                if filter_mode == "unlabeled" and lbl != "":
                    continue
                if filter_mode == "labeled" and lbl == "":
                    continue
                if filter_mode == "kandidat_toxic" and saran != "kandidat_toxic":
                    continue
                if filter_mode == "kandidat_non_toxic" and saran != "kandidat_non_toxic":
                    continue
                if filter_mode == "manual_toxic" and lbl != "toxic":
                    continue
                if filter_mode == "manual_non_toxic" and lbl != "non_toxic":
                    continue

                if q:
                    haystack = f"{r.get('author', '')} {r.get('komentar_asli', '')} {r.get('kata_pemicu', '')}".lower()
                    if q not in haystack:
                        continue
                matched.append(dict(r))

            total_filtered = len(matched)
            total_pages = max(1, math.ceil(total_filtered / per_page))
            if page > total_pages:
                page = total_pages
            start = (page - 1) * per_page
            end = start + per_page
            return {
                "rows": matched[start:end],
                "total_filtered": total_filtered,
                "page": page,
                "per_page": per_page,
                "total_pages": total_pages,
            }

    def update_labels(self, updates: list[tuple[int, str]], sync_excel: bool = True) -> dict:
        cleaned_updates: dict[int, str] = {}
        for no_val, lbl in updates:
            norm_lbl = (lbl or "").strip().lower()
            if norm_lbl not in VALID_LABELS:
                raise ValueError(f"Nilai label tidak sah: '{lbl}'. Gunakan 'toxic', 'non_toxic', atau kosong.")
            cleaned_updates[int(no_val)] = norm_lbl

        with self._lock:
            changed_count = 0
            for no_int, norm_lbl in cleaned_updates.items():
                target = self._by_no.get(no_int)
                if target is not None:
                    target["label"] = norm_lbl
                    changed_count += 1

            self._write_csv_atomic()

            if sync_excel:
                payload_map = (
                    {r["no"]: r["label"] for r in self._rows}
                    if self._excel_pending_sync
                    else cleaned_updates
                )
                synced, warn = self._write_excel_labels(payload_map)
            else:
                self._set_pending_sync(True)
                synced, warn = False, None

            return {
                "updated": changed_count,
                "saved_csv": True,
                "synced_excel": synced,
                "warning": warn,
            }

    def sync_to_excel(self) -> dict:
        with self._lock:
            full_map = {r["no"]: r["label"] for r in self._rows}
            synced, warn = self._write_excel_labels(full_map)
            return {
                "synced_excel": synced,
                "warning": warn,
            }
