# code by xyanua - github.com/imxyanua
"""k-NN, chuẩn hóa, chia tập và đánh giá — tự cài, không dùng sklearn."""
import numpy as np


def euclidean_distances(X_train, x):
    return np.sqrt(np.sum((X_train - x) ** 2, axis=1))


def manhattan_distances(X_train, x):
    return np.sum(np.abs(X_train - x), axis=1)


def cosine_distances(X_train, x):
    """1 - cosine similarity; vector gần như 0 được coi là khoảng cách 1."""
    x_norm = np.linalg.norm(x)
    train_norm = np.linalg.norm(X_train, axis=1)
    denom = train_norm * x_norm
    sims = np.zeros(len(X_train), dtype=np.float64)
    ok = denom > 1e-12
    if ok.any():
        sims[ok] = (X_train[ok] @ x) / denom[ok]
    return 1.0 - sims


def chi_square_distances(X_train, x):
    """χ² trên các bin không âm (histogram); ε tránh chia 0."""
    diff = X_train - x
    denom = X_train + x + 1e-8
    return 0.5 * np.sum((diff ** 2) / denom, axis=1)


DISTANCES = {
    "euclidean": euclidean_distances,
    "manhattan": manhattan_distances,
    "cosine": cosine_distances,
    "chi_square": chi_square_distances,
}

VOTES = ("uniform", "distance")


def standardize_fit(X, skip_mask=None):
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    if skip_mask is not None and np.any(skip_mask):
        mean = np.array(mean, dtype=np.float64, copy=True)
        std = np.array(std, dtype=np.float64, copy=True)
        # Giữ nguyên cột histogram: (x - 0) / 1 = x
        mean[skip_mask] = 0.0
        std[skip_mask] = 1.0
    return mean, std


def standardize_apply(X, mean, std):
    return (X - mean) / std


def stratified_split(y, test_ratio=0.2, seed=42):
    rng = np.random.RandomState(seed)
    train_idx = []
    test_idx = []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n_test = max(1, int(round(len(idx) * test_ratio)))
        test_idx.extend(idx[:n_test])
        train_idx.extend(idx[n_test:])
    return np.array(train_idx, dtype=int), np.array(test_idx, dtype=int)


def _majority_vote(neighbor_labels, neighbor_dists):
    best_label = neighbor_labels[0]
    best_count = -1
    best_dist = np.inf
    for lab in np.unique(neighbor_labels):
        mask = neighbor_labels == lab
        count = int(np.sum(mask))
        mean_d = float(np.mean(neighbor_dists[mask]))
        if count > best_count or (count == best_count and mean_d < best_dist):
            best_label = lab
            best_count = count
            best_dist = mean_d
    return best_label


def _distance_vote(neighbor_labels, neighbor_dists, eps=1e-8):
    """Mỗi láng giềng góp 1/(d+ε); hòa thì chọn lớp có khoảng cách trung bình nhỏ hơn."""
    weights = 1.0 / (neighbor_dists + eps)
    best_label = neighbor_labels[0]
    best_weight = -1.0
    best_dist = np.inf
    for lab in np.unique(neighbor_labels):
        mask = neighbor_labels == lab
        weight = float(np.sum(weights[mask]))
        mean_d = float(np.mean(neighbor_dists[mask]))
        if weight > best_weight or (weight == best_weight and mean_d < best_dist):
            best_label = lab
            best_weight = weight
            best_dist = mean_d
    return best_label


def knn_vote_scores(neighbor_labels, neighbor_dists, classes, vote="distance", eps=1e-8):
    """Điểm bỏ phiếu từng lớp, tổng = 1. Không gồm luật phá hòa; nhãn thắng vẫn do knn_predict_one."""
    if vote not in VOTES:
        raise ValueError(f"Cách vote không hỗ trợ: {vote}")
    labels = np.asarray(neighbor_labels)
    dists = np.asarray(neighbor_dists, dtype=np.float64)
    scores = np.zeros(len(classes), dtype=np.float64)
    weights = np.ones(len(labels), dtype=np.float64) if vote == "uniform" else 1.0 / (dists + eps)
    index = {str(cls): i for i, cls in enumerate(classes)}
    for lab, weight in zip(labels, weights):
        i = index.get(str(lab))
        if i is not None:
            scores[i] += float(weight)
    total = float(scores.sum())
    if total > 0:
        scores /= total
    return scores


def pairwise_distances(X_train, x, metric="euclidean", hist_mask=None):
    """Khoảng cách từ x tới mọi hàng X_train. chi_square = χ²(hist) + L1(phần còn lại)."""
    if metric == "chi_square":
        if hist_mask is not None and np.any(hist_mask):
            dists = chi_square_distances(X_train[:, hist_mask], x[hist_mask])
            rest = ~hist_mask
            if np.any(rest):
                dists = dists + manhattan_distances(X_train[:, rest], x[rest])
            return dists
        return manhattan_distances(X_train, x)
    if metric not in DISTANCES:
        raise ValueError(f"Khoảng cách không hỗ trợ: {metric}")
    return DISTANCES[metric](X_train, x)


def knn_predict_one(x, X_train, y_train, k=5, metric="euclidean", vote="uniform", hist_mask=None):
    if k < 1:
        raise ValueError("k phải >= 1")
    if vote not in VOTES:
        raise ValueError(f"Cách vote không hỗ trợ: {vote}")
    if metric not in DISTANCES:
        raise ValueError(f"Khoảng cách không hỗ trợ: {metric}")
    k = min(k, len(X_train))
    dists = pairwise_distances(X_train, x, metric=metric, hist_mask=hist_mask)
    nn = np.argpartition(dists, k - 1)[:k]
    order = np.argsort(dists[nn])
    nn = nn[order]
    labels = y_train[nn]
    neighbor_dists = dists[nn]
    if vote == "distance":
        pred = _distance_vote(labels, neighbor_dists)
    else:
        pred = _majority_vote(labels, neighbor_dists)
    return pred, neighbor_dists, labels, nn


def knn_predict_batch(X, X_train, y_train, k=5, metric="euclidean", vote="uniform", hist_mask=None):
    preds = []
    for x in X:
        pred, _, _, _ = knn_predict_one(
            x, X_train, y_train, k=k, metric=metric, vote=vote, hist_mask=hist_mask
        )
        preds.append(pred)
    return np.array(preds)


def accuracy_score(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_true) == 0:
        return 0.0
    return float(np.mean(y_true == y_pred))


def confusion_matrix(y_true, y_pred, classes):
    index = {cls: i for i, cls in enumerate(classes)}
    matrix = np.zeros((len(classes), len(classes)), dtype=int)
    for t, p in zip(y_true, y_pred):
        if t in index and p in index:
            matrix[index[t], index[p]] += 1
    return matrix


def per_class_metrics(matrix):
    """Precision, recall, F1 theo từng lớp từ ma trận nhầm lẫn (hàng = thực tế)."""
    matrix = np.asarray(matrix, dtype=np.float64)
    tp = np.diag(matrix)
    predicted = matrix.sum(axis=0)
    actual = matrix.sum(axis=1)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return precision, recall, f1
