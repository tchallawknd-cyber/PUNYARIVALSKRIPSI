"""
Implementasi SMOTE (Synthetic Minority Over-sampling Technique) deterministik
pada matriks fitur TF-IDF menggunakan NearestNeighbors dari scikit-learn.
Dirancang khusus untuk dijalankan HANYA pada data latih (mencegah data leakage).
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix, vstack
from sklearn.neighbors import NearestNeighbors


def smote_oversample(
    X_train_sparse: csr_matrix,
    y_train: np.ndarray,
    k_neighbors: int = 5,
    random_state: int = 42,
) -> tuple[csr_matrix, np.ndarray]:
    X_csr = csr_matrix(X_train_sparse)
    y_arr = np.asarray(y_train)

    classes, counts = np.unique(y_arr, return_counts=True)
    if len(classes) < 2:
        return X_csr, y_arr

    max_count = int(np.max(counts))
    rng = np.random.default_rng(random_state)

    X_blocks = [X_csr]
    y_blocks = [y_arr]

    for cls, cnt in zip(classes, counts):
        cnt_int = int(cnt)
        if cnt_int <= 1 or cnt_int >= max_count:
            continue

        n_need = max_count - cnt_int
        k = min(int(k_neighbors), cnt_int - 1)
        X_min = X_csr[y_arr == cls]

        nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean")
        nn.fit(X_min)
        _, indices = nn.kneighbors(X_min, return_distance=True)

        X_min_dense = X_min.toarray()
        synth_rows = np.empty((n_need, X_csr.shape[1]), dtype=np.float64)

        for i in range(n_need):
            base_idx = int(rng.integers(0, cnt_int))
            row_neighbors = [int(idx) for idx in indices[base_idx] if int(idx) != base_idx]
            if not row_neighbors:
                nn_idx = base_idx
            else:
                nn_idx = row_neighbors[int(rng.integers(0, len(row_neighbors)))]
            lam = float(rng.random())
            vec = X_min_dense[base_idx] + lam * (X_min_dense[nn_idx] - X_min_dense[base_idx])
            synth_rows[i] = np.maximum(vec, 0.0)

        X_blocks.append(csr_matrix(synth_rows))
        y_blocks.append(np.full(n_need, cls, dtype=y_arr.dtype))

    X_balanced = vstack(X_blocks, format="csr")
    y_balanced = np.concatenate(y_blocks)
    return X_balanced, y_balanced
