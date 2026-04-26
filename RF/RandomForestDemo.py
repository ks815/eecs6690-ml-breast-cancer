#!/usr/bin/env python3
# Pure Python Random Forest for Breast Cancer dataset
# No pandas, no numpy, no sklearn

import csv
import math
import random

# ============================================================
# 1. LOAD & CLEAN DATA (pure Python)
# ============================================================

def load_dataset(path):
    rows = []
    with open(path, "r", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            # Detect header row (contains non-digit and not '?')
            is_header = False
            for cell in row:
                cell = cell.strip()
                if cell == "":
                    continue
                if not (cell.isdigit() or cell == "?"):
                    is_header = True
                    break
            if is_header:
                continue

            values = []
            for cell in row:
                cell = cell.strip()
                if cell == "?":
                    values.append(None)
                else:
                    try:
                        values.append(int(cell))
                    except ValueError:
                        values.append(None)
            rows.append(values)

    # Drop rows that contain missing values (None)
    clean_rows = [r for r in rows if None not in r]

    # Expect 11 columns: ID + 9 features + Class
    # Features = columns 1..9, Label = column 10
    X = []
    y = []
    for r in clean_rows:
        if len(r) < 11:
            continue
        features = r[1:10]  # 9 features
        label = r[10]
        X.append(features)
        y.append(label)

    return X, y


# ============================================================
# 2. BASIC STATS HELPERS (mean, variance, F-score)
# ============================================================

def mean(values):
    return sum(values) / len(values) if values else 0.0

def variance(values):
    n = len(values)
    if n <= 1:
        return 0.0
    m = mean(values)
    return sum((v - m) ** 2 for v in values) / (n - 1)

def compute_f_scores(X, y):
    """
    Compute F-score for each feature, as in the paper.
    X: list of feature vectors
    y: list of class labels (2 or 4)
    """
    labels = sorted(set(y))  # should be [2,4]
    if len(labels) != 2:
        raise ValueError("Expected a binary problem with 2 classes")

    pos_label = labels[0]
    neg_label = labels[1]

    n_samples = len(X)
    n_features = len(X[0])

    f_scores = []
    for j in range(n_features):
        all_vals = [x[j] for x in X]
        pos_vals = [x[j] for x, lab in zip(X, y) if lab == pos_label]
        neg_vals = [x[j] for x, lab in zip(X, y) if lab == neg_label]

        m_all = mean(all_vals)
        m_pos = mean(pos_vals)
        m_neg = mean(neg_vals)

        num = (m_pos - m_all) ** 2 + (m_neg - m_all) ** 2
        den = variance(pos_vals) + variance(neg_vals)
        if den == 0:
            f = 0.0
        else:
            f = num / den
        f_scores.append(f)

    return f_scores


# ============================================================
# 3. DECISION TREE + RANDOM FOREST IMPLEMENTATION
# ============================================================

def gini(labels):
    """Gini impurity for a list of labels."""
    n = len(labels)
    if n == 0:
        return 0.0
    counts = {}
    for lab in labels:
        counts[lab] = counts.get(lab, 0) + 1
    impurity = 1.0
    for c in counts.values():
        p = c / n
        impurity -= p ** 2
    return impurity

def best_split(data, feature_indices):
    """
    Find the best feature and threshold to split on, using Gini gain.
    data: list of (x, y) pairs
    feature_indices: list of feature indices we are allowed to split on
    """
    n = len(data)
    if n <= 1:
        return None, None, 0.0

    labels = [lab for _, lab in data]
    parent_impurity = gini(labels)

    best_gain = 0.0
    best_feat = None
    best_thr = None

    for feat in feature_indices:
        # Get sorted unique values for this feature
        values = sorted(set(x[feat] for x, _ in data))
        if len(values) <= 1:
            continue

        # Try thresholds between consecutive values
        thresholds = [(values[i] + values[i + 1]) / 2.0
                      for i in range(len(values) - 1)]
        for thr in thresholds:
            left_labels = []
            right_labels = []
            for x, lab in data:
                if x[feat] <= thr:
                    left_labels.append(lab)
                else:
                    right_labels.append(lab)

            if not left_labels or not right_labels:
                continue

            left_imp = gini(left_labels)
            right_imp = gini(right_labels)
            impurity = (len(left_labels) * left_imp +
                        len(right_labels) * right_imp) / n
            gain = parent_impurity - impurity
            if gain > best_gain:
                best_gain = gain
                best_feat = feat
                best_thr = thr

    return best_feat, best_thr, best_gain

class TreeNode:
    def __init__(self, feature=None, threshold=None,
                 left=None, right=None, prediction=None):
        self.feature = feature      # int or None
        self.threshold = threshold  # float or None
        self.left = left            # TreeNode or None
        self.right = right          # TreeNode or None
        self.prediction = prediction  # class label at leaf or None

class DecisionTree:
    def __init__(self, max_depth=6, min_samples_split=2, max_features=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features  # number of features per split
        self.n_features = None
        self.root = None

    def fit(self, X, y):
        data = list(zip(X, y))
        self.n_features = len(X[0])
        if self.max_features is None:
            self.max_features = self.n_features
        self.root = self._build_tree(data, depth=0)

    def _build_tree(self, data, depth):
        labels = [lab for _, lab in data]
        num_samples = len(labels)
        num_labels = len(set(labels))

        # Stopping conditions
        if (depth >= self.max_depth or
            num_labels == 1 or
            num_samples < self.min_samples_split):
            # Create leaf
            prediction = self._majority_label(labels)
            return TreeNode(prediction=prediction)

        # Choose subset of features for this node
        all_features = list(range(self.n_features))
        if self.max_features < self.n_features:
            feature_indices = random.sample(all_features, self.max_features)
        else:
            feature_indices = all_features

        feat, thr, gain = best_split(data, feature_indices)
        if feat is None or gain <= 0.0:
            prediction = self._majority_label(labels)
            return TreeNode(prediction=prediction)

        left_data = []
        right_data = []
        for x, lab in data:
            if x[feat] <= thr:
                left_data.append((x, lab))
            else:
                right_data.append((x, lab))

        left_child = self._build_tree(left_data, depth + 1)
        right_child = self._build_tree(right_data, depth + 1)

        return TreeNode(feature=feat, threshold=thr,
                        left=left_child, right=right_child)

    def _majority_label(self, labels):
        counts = {}
        for lab in labels:
            counts[lab] = counts.get(lab, 0) + 1
        # Return label with max count (tie-breaker: smallest label)
        best_lab = None
        best_count = -1
        for lab, c in counts.items():
            if c > best_count or (c == best_count and (best_lab is None or lab < best_lab)):
                best_count = c
                best_lab = lab
        return best_lab

    def _predict_one(self, x):
        node = self.root
        while node.prediction is None:
            if x[node.feature] <= node.threshold:
                node = node.left
            else:
                node = node.right
        return node.prediction

    def predict(self, X):
        return [self._predict_one(x) for x in X]

class RandomForest:
    def __init__(self, n_estimators=50, max_depth=6,
                 min_samples_split=2, max_features="sqrt", random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features_mode = max_features
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        random.seed(self.random_state)
        n_samples = len(X)
        n_features = len(X[0])

        # decide how many features per split
        if self.max_features_mode == "sqrt":
            max_features = max(1, int(math.sqrt(n_features)))
        elif self.max_features_mode == "log2":
            max_features = max(1, int(math.log2(n_features)))
        elif isinstance(self.max_features_mode, int):
            max_features = self.max_features_mode
        else:
            max_features = n_features

        self.trees = []
        data = list(zip(X, y))
        for _ in range(self.n_estimators):
            # bootstrap sample
            indices = [random.randrange(0, n_samples) for _ in range(n_samples)]
            sample = [data[i] for i in indices]
            X_boot = [x for x, lab in sample]
            y_boot = [lab for x, lab in sample]

            tree = DecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=max_features
            )
            tree.fit(X_boot, y_boot)
            self.trees.append(tree)

    def predict(self, X):
        all_preds = []
        for tree in self.trees:
            preds = tree.predict(X)
            all_preds.append(preds)
        # transpose: list of predictions per sample
        n_samples = len(X)
        final_preds = []
        for i in range(n_samples):
            votes = {}
            for t in range(len(self.trees)):
                lab = all_preds[t][i]
                votes[lab] = votes.get(lab, 0) + 1
            # majority vote
            best_lab = None
            best_count = -1
            for lab, c in votes.items():
                if c > best_count or (c == best_count and (best_lab is None or lab < best_lab)):
                    best_count = c
                    best_lab = lab
            final_preds.append(best_lab)
        return final_preds


# ============================================================
# 4. TRAIN/TEST SPLIT + METRICS (pure Python)
# ============================================================

def stratified_split(X, y, test_ratio=0.3, seed=42):
    random.seed(seed)
    by_label = {}
    for i, lab in enumerate(y):
        by_label.setdefault(lab, []).append(i)

    train_idx = []
    test_idx = []
    for lab, idxs in by_label.items():
        random.shuffle(idxs)
        n_test = int(round(len(idxs) * test_ratio))
        test_idx.extend(idxs[:n_test])
        train_idx.extend(idxs[n_test:])

    # build sets
    X_train = [X[i] for i in train_idx]
    y_train = [y[i] for i in train_idx]
    X_test = [X[i] for i in test_idx]
    y_test = [y[i] for i in test_idx]
    return X_train, X_test, y_train, y_test

def confusion_matrix_2x2(y_true, y_pred):
    labels = sorted(set(y_true))
    if len(labels) != 2:
        raise ValueError("Expected 2 classes")
    neg = labels[0]
    pos = labels[1]
    TP = TN = FP = FN = 0
    for yt, yp in zip(y_true, y_pred):
        if yt == pos and yp == pos:
            TP += 1
        elif yt == neg and yp == neg:
            TN += 1
        elif yt == neg and yp == pos:
            FP += 1
        elif yt == pos and yp == neg:
            FN += 1
    return [[TN, FP],
            [FN, TP]]

def compute_metrics(cm):
    TN, FP = cm[0][0], cm[0][1]
    FN, TP = cm[1][0], cm[1][1]
    total = TP + TN + FP + FN
    acc = (TP + TN) / total if total > 0 else 0.0
    sens = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    spec = TN / (TN + FP) if (TN + FP) > 0 else 0.0
    ppv = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    npv = TN / (TN + FN) if (TN + FN) > 0 else 0.0
    return acc, sens, spec, ppv, npv


# ============================================================
# 5. MAIN EXPERIMENT
# ============================================================

def main():
    X, y = load_dataset("breast_cancer.csv")
    print(f"Loaded {len(X)} samples with {len(X[0])} features.")

    splits = {
        "50-50": 0.5,
        "70-30": 0.3,
        "80-20": 0.2
    }

    for split_name, test_ratio in splits.items():
        print("\n====================================")
        print(" Split:", split_name)
        print("====================================")

        X_train, X_test, y_train, y_test = stratified_split(
            X, y, test_ratio=test_ratio, seed=42
        )

        # F-score on training set only
        f_scores = compute_f_scores(X_train, y_train)
        # Rank features by F-score (high to low)
        n_features = len(X_train[0])
        ranked = sorted(range(n_features),
                        key=lambda j: f_scores[j],
                        reverse=True)
        # Features are 1-based in paper: +1
        print("Feature ranking (best → worst):", [i + 1 for i in ranked])

        # Models #1 to #9
        for N in range(1, 10):
            selected = ranked[:N]
            # Subset features
            Xtr_sub = [[row[j] for j in selected] for row in X_train]
            Xte_sub = [[row[j] for j in selected] for row in X_test]

            rf = RandomForest(
                n_estimators=50,
                max_depth=6,
                max_features="sqrt",
                random_state=42
            )
            rf.fit(Xtr_sub, y_train)
            y_pred = rf.predict(Xte_sub)

            cm = confusion_matrix_2x2(y_test, y_pred)
            acc, sens, spec, ppv, npv = compute_metrics(cm)

            print(f"Model #{N}: "
                  f"Acc={acc*100:.2f}% | "
                  f"Sens={sens*100:.2f}% | "
                  f"Spec={spec*100:.2f}% | "
                  f"Feat={ [i+1 for i in selected] }")

if __name__ == "__main__":
    main()
