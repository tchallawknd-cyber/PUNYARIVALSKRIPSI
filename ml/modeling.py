
"""
Modul pelatihan, evaluasi komparatif, dan layanan inferensi Multinomial Naive Bayes.
Membandingkan skenario MNB Standar (tanpa penyeimbangan) dengan MNB + TF-IDF + SMOTE
tanpa kebocoran data uji, serta mengekstrak kontribusi log-odds tiap token.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from ml.dataset_store import DatasetStore
from ml.preprocessing import preprocess_corpus, preprocess_text
from ml.smote_tfidf import smote_oversample

DEFAULT_MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")


def _resolve_labels(rows: list[dict], label_mode: str) -> tuple[list[str], np.ndarray, dict]:
    texts: list[str] = []
    labels: list[int] = []
    manual_used = 0
    fallback_used = 0

    for r in rows:
        txt = (r.get("komentar_asli") or "").strip()
        if not txt:
            continue
        manual_lbl = (r.get("label") or "").strip().lower()
        saran = (r.get("saran_awal") or "").strip().lower()

        if manual_lbl in ("toxic", "non_toxic"):
            texts.append(txt)
            labels.append(1 if manual_lbl == "toxic" else 0)
            manual_used += 1
        elif label_mode == "mixed":
            texts.append(txt)
            labels.append(1 if saran == "kandidat_toxic" else 0)
            fallback_used += 1

    y = np.asarray(labels, dtype=np.int32)
    n_tox = int(np.sum(y == 1))
    n_non = int(np.sum(y == 0))

    if label_mode == "manual_only" and (n_tox < 10 or n_non < 10):
        raise ValueError(
            f"Mode Hanya Label Manual membutuhkan minimal 10 komentar berlabel 'toxic' dan 10 'non_toxic'. "
            f"Saat ini baru terisi {n_tox} toxic dan {n_non} non_toxic."
        )
    if n_tox < 2 or n_non < 2:
        raise ValueError("Dataset tidak memiliki cukup sampel pada kedua kelas untuk dibagi ke data latih dan uji.")

    stats = {
        "label_mode": label_mode,
        "total_used": len(texts),
        "toxic_count": n_tox,
        "non_toxic_count": n_non,
        "manual_used": manual_used,
        "fallback_used": fallback_used,
    }
    return texts, y, stats


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    macro_f1 = float(np.mean(f1))
    return {
        "confusion_matrix": {
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
            "total_test": int(len(y_true)),
        },
        "accuracy": round(acc, 4),
        "precision_toxic": round(float(prec[1]), 4),
        "recall_toxic": round(float(rec[1]), 4),
        "f1_toxic": round(float(f1[1]), 4),
        "precision_non_toxic": round(float(prec[0]), 4),
        "recall_non_toxic": round(float(rec[0]), 4),
        "f1_non_toxic": round(float(f1[0]), 4),
        "macro_f1": round(macro_f1, 4),
    }


def _extract_top_features(
    vectorizer: TfidfVectorizer,
    clf: MultinomialNB,
    X_train_orig,
    y_train_orig: np.ndarray,
    top_n: int = 12,
) -> dict:
    feature_names = vectorizer.get_feature_names_out()
    log_odds = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]

    tox_mask = y_train_orig == 1
    non_mask = y_train_orig == 0
    df_tox = np.asarray((X_train_orig[tox_mask] > 0).sum(axis=0)).ravel()
    df_non = np.asarray((X_train_orig[non_mask] > 0).sum(axis=0)).ravel()

    min_df_threshold = 3 if len(y_train_orig) >= 100 else 1

    tox_candidates = [
        {
            "feature": str(feature_names[i]),
            "log_odds": round(float(log_odds[i]), 3),
            "doc_freq": int(df_tox[i]),
        }
        for i in range(len(feature_names))
        if df_tox[i] >= min_df_threshold and log_odds[i] > 0
    ]
    tox_candidates.sort(key=lambda d: (d["log_odds"], d["doc_freq"]), reverse=True)

    non_candidates = [
        {
            "feature": str(feature_names[i]),
            "log_odds": round(float(-log_odds[i]), 3),
            "doc_freq": int(df_non[i]),
        }
        for i in range(len(feature_names))
        if df_non[i] >= min_df_threshold and log_odds[i] < 0
    ]
    non_candidates.sort(key=lambda d: (d["log_odds"], d["doc_freq"]), reverse=True)

    return {
        "top_toxic": tox_candidates[:top_n],
        "top_non_toxic": non_candidates[:top_n],
    }


def train_and_evaluate(
    rows: list[dict],
    label_mode: str = "mixed",
    test_size: float = 0.2,
    alpha_opt: float = 0.2,
    use_stopwords: bool = True,
    use_stemming: bool = False,
    active_scenario: str = "smote",
    model_dir: str = DEFAULT_MODEL_DIR,
) -> dict:
    if label_mode not in ("mixed", "manual_only"):
        raise ValueError("label_mode harus bernilai 'mixed' atau 'manual_only'.")
    test_size = float(test_size)
    if not (0.05 <= test_size <= 0.5):
        raise ValueError("Rasio data uji (test_size) harus berada di antara 0.05 dan 0.50.")
    alpha_opt = max(0.01, min(5.0, float(alpha_opt)))

    raw_texts, y, label_stats = _resolve_labels(rows, label_mode=label_mode)
    processed_texts = preprocess_corpus(raw_texts, use_stopwords=use_stopwords, use_stemming=use_stemming)

    X_train_txt, X_test_txt, y_train, y_test = train_test_split(
        processed_texts,
        y,
        test_size=test_size,
        stratify=y,
        random_state=42,
    )

    min_df_val = 2 if len(X_train_txt) >= 40 else 1
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=min_df_val, sublinear_tf=True)
    X_train_tfidf = vectorizer.fit_transform(X_train_txt)
    X_test_tfidf = vectorizer.transform(X_test_txt)

    # Skenario 1: MNB Standar (alpha = 1.0, tanpa SMOTE)
    clf_std = MultinomialNB(alpha=1.0)
    clf_std.fit(X_train_tfidf, y_train)
    pred_std = clf_std.predict(X_test_tfidf)
    metrics_std = _compute_metrics(y_test, pred_std)
    metrics_std["title"] = "MNB Standar (alpha=1,0, Tanpa SMOTE)"
    metrics_std["alpha"] = 1.0
    metrics_std["train_samples"] = int(X_train_tfidf.shape[0])

    # Skenario 2: MNB + TF-IDF + SMOTE pada data latih saja
    X_train_smote, y_train_smote = smote_oversample(X_train_tfidf, y_train, k_neighbors=5, random_state=42)
    clf_smote = MultinomialNB(alpha=alpha_opt)
    clf_smote.fit(X_train_smote, y_train_smote)
    pred_smote = clf_smote.predict(X_test_tfidf)
    metrics_smote = _compute_metrics(y_test, pred_smote)
    metrics_smote["title"] = f"MNB + TF-IDF & SMOTE (alpha={alpha_opt:.2f})"
    metrics_smote["alpha"] = round(alpha_opt, 3)
    metrics_smote["train_samples"] = int(X_train_smote.shape[0])

    chosen_key = active_scenario if active_scenario in ("standard", "smote") else "smote"
    chosen_clf = clf_smote if chosen_key == "smote" else clf_std

    top_features = _extract_top_features(vectorizer, chosen_clf, X_train_tfidf, y_train, top_n=12)

    config = {
        "label_mode": label_mode,
        "test_size": round(test_size, 2),
        "alpha_opt": round(alpha_opt, 3),
        "use_stopwords": bool(use_stopwords),
        "use_stemming": bool(use_stemming),
        "active_scenario": chosen_key,
        "vocab_size": int(len(vectorizer.vocabulary_)),
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    report = {
        "config": config,
        "dataset": label_stats,
        "scenarios": {
            "standard": metrics_std,
            "smote": metrics_smote,
        },
        "top_features": top_features,
    }

    os.makedirs(model_dir, exist_ok=True)
    bundle_path = os.path.join(model_dir, "mnb_active.joblib")
    report_path = os.path.join(model_dir, "evaluation_report.json")
    tmp_bundle = bundle_path + ".tmp"
    tmp_report = report_path + ".tmp"

    joblib.dump(
        {
            "vectorizer": vectorizer,
            "classifier": chosen_clf,
            "classifier_standard": clf_std,
            "classifier_smote": clf_smote,
            "config": config,
        },
        tmp_bundle,
    )
    with open(tmp_report, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    os.replace(tmp_bundle, bundle_path)
    os.replace(tmp_report, report_path)

    return report


class MNBClassifierService:
    def __init__(self, model_dir: str = DEFAULT_MODEL_DIR) -> None:
        self.model_dir = model_dir
        self._lock = threading.RLock()
        self._bundle: dict | None = None
        self._report: dict | None = None
        self.reload()

    def reload(self) -> bool:
        bundle_path = os.path.join(self.model_dir, "mnb_active.joblib")
        report_path = os.path.join(self.model_dir, "evaluation_report.json")
        with self._lock:
            if os.path.exists(bundle_path) and os.path.exists(report_path):
                self._bundle = joblib.load(bundle_path)
                with open(report_path, "r", encoding="utf-8") as f:
                    self._report = json.load(f)
                return True
            return False

    def load_or_train(self, store: DatasetStore) -> dict:
        with self._lock:
            if self._bundle is not None and self._report is not None:
                return self._report
            report = train_and_evaluate(store.get_all_rows(), label_mode="mixed", model_dir=self.model_dir)
            self.reload()
            return report

    def get_report(self) -> dict | None:
        with self._lock:
            return self._report

    def predict_single(self, text: str) -> dict:
        with self._lock:
            if self._bundle is None:
                raise RuntimeError("Model MNB belum dimuat.")
            cfg = self._bundle["config"]
            vec: TfidfVectorizer = self._bundle["vectorizer"]
            clf: MultinomialNB = self._bundle["classifier"]

        prep = preprocess_text(
            text or "",
            use_stopwords=cfg["use_stopwords"],
            use_stemming=cfg["use_stemming"],
        )
        if not prep["final_tokens"]:
            return {
                "label": "non_toxic",
                "prob_toxic": 0.0,
                "prob_non_toxic": 1.0,
                "log_diff": 0.0,
                "empty_tokens": True,
                "explanation": "Tidak ada token kata bermakna yang tersisa setelah pembersihan URL, mention, simbol, atau stopword, sehingga diklasifikasikan sebagai non_toxic.",
                "preprocess": prep,
                "token_contributions": [],
            }

        X_vec = vec.transform([prep["final_text"]])
        proba = clf.predict_proba(X_vec)[0]
        pred_cls = int(clf.predict(X_vec)[0])
        jll = clf._joint_log_likelihood(X_vec)[0]
        prob_non = float(proba[0])
        prob_tox = float(proba[1])
        log_diff = float(jll[1] - jll[0])
        pred_label = "toxic" if pred_cls == 1 else "non_toxic"

        vocab = vec.vocabulary_
        log_prob_tox = clf.feature_log_prob_[1]
        log_prob_non = clf.feature_log_prob_[0]

        seen: set[str] = set()
        contributions: list[dict] = []
        # Kumpulkan unigram berurutan + bigram yang aktif di matriks TF-IDF
        candidate_terms = list(prep["final_tokens"])
        toks = prep["final_tokens"]
        for i in range(len(toks) - 1):
            bg = f"{toks[i]} {toks[i + 1]}"
            if bg in vocab:
                candidate_terms.append(bg)

        for term in candidate_terms:
            if term in seen:
                continue
            seen.add(term)
            idx = vocab.get(term)
            if idx is not None:
                lo = float(log_prob_tox[idx] - log_prob_non[idx])
                tw = float(X_vec[0, idx])
                contributions.append({
                    "token": term,
                    "in_vocab": True,
                    "log_odds": round(lo, 3),
                    "tfidf": round(tw, 3),
                    "impact": round(lo * tw, 3),
                })
            else:
                contributions.append({
                    "token": term,
                    "in_vocab": False,
                    "log_odds": 0.0,
                    "tfidf": 0.0,
                    "impact": 0.0,
                })

        return {
            "label": pred_label,
            "prob_toxic": round(prob_tox, 4),
            "prob_non_toxic": round(prob_non, 4),
            "log_diff": round(log_diff, 3),
            "empty_tokens": False,
            "preprocess": prep,
            "token_contributions": contributions,
        }

    def predict_batch(self, records: list[dict], text_key: str = "komentar_asli") -> list[dict]:
        with self._lock:
            if self._bundle is None:
                raise RuntimeError("Model MNB belum dimuat.")
            cfg = self._bundle["config"]
            vec: TfidfVectorizer = self._bundle["vectorizer"]
            clf: MultinomialNB = self._bundle["classifier"]

        if not records:
            return []

        preps = [
            preprocess_text(
                str(r.get(text_key) or ""),
                use_stopwords=cfg["use_stopwords"],
                use_stemming=cfg["use_stemming"],
            )
            for r in records
        ]
        final_texts = [p["final_text"] for p in preps]
        X_mat = vec.transform(final_texts)
        probas = clf.predict_proba(X_mat)
        preds = clf.predict(X_mat)

        results: list[dict] = []
        for rec, prep, pr, pred_cls in zip(records, preps, probas, preds):
            out = dict(rec)
            if not prep["final_tokens"]:
                out["pred_label"] = "non_toxic"
                out["prob_toxic"] = 0.0
                out["prob_non_toxic"] = 1.0
                out["empty_tokens"] = True
            else:
                p_non = float(pr[0])
                p_tox = float(pr[1])
                out["pred_label"] = "toxic" if int(pred_cls) == 1 else "non_toxic"
                out["prob_toxic"] = round(p_tox, 4)
                out["prob_non_toxic"] = round(p_non, 4)
                out["empty_tokens"] = False
            out["komentar_bersih"] = prep["final_text"]
            results.append(out)
        return results
