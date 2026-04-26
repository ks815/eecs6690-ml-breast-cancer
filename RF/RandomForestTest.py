import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

# ============================================================
# 0. 设置输出目录，自动创建
# ============================================================

output_dir = "rf_results"
os.makedirs(output_dir, exist_ok=True)


# ============================================================
# 1. LOAD DATA
# ============================================================

df = pd.read_csv("breast_cancer.csv", na_values="?")

# Drop ID col
df = df.drop(columns=df.columns[0])

# Fill missing
df["BareNuclei"] = df["BareNuclei"].fillna(df["BareNuclei"].median())

df = df.apply(pd.to_numeric)

X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

# 2 -> 0 (benign), 4 -> 1 (malignant)
y = np.where(y == 2, 0, 1)


# ============================================================
# 2. F-SCORES
# ============================================================

def compute_f_scores(X, y):
    pos = X[y == 0]
    neg = X[y == 1]

    f_scores = []
    for i in range(X.shape[1]):
        pos_vals = pos[:, i]
        neg_vals = neg[:, i]
        all_vals = X[:, i]

        mean_pos = pos_vals.mean()
        mean_neg = neg_vals.mean()
        mean_all = all_vals.mean()

        numerator = (mean_pos - mean_all)**2 + (mean_neg - mean_all)**2
        denominator = pos_vals.var() + neg_vals.var()
        f_scores.append(numerator / (denominator + 1e-9))

    return np.array(f_scores)


# ============================================================
# 3. METRIC TOOLS
# ============================================================

def compute_metrics(cm):
    TN, FP, FN, TP = cm.ravel()

    acc = (TP + TN) / (TP + TN + FP + FN)
    sensitivity = TP / (TP + FN + 1e-9)
    specificity = TN / (TN + FP + 1e-9)
    ppv = TP / (TP + FP + 1e-9)
    npv = TN / (TN + FN + 1e-9)

    return acc, sensitivity, specificity, ppv, npv


# ============================================================
# 4. RANDOM FOREST MODEL
# ============================================================

def build_rf():
    return RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        max_features="sqrt",
        random_state=42
    )


# ============================================================
# 5. MAIN EXPERIMENT FOR 3 SPLITS
# ============================================================

splits = {
    "50-50": 0.5,
    "70-30": 0.3,
    "80-20": 0.2
}

results = []
best_models = {}

for split_name, test_ratio in splits.items():

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_ratio,
        stratify=y,
        random_state=42
    )

    f_scores = compute_f_scores(X_train, y_train)
    ranked_features = np.argsort(f_scores)[::-1]

    best_acc = -1
    best_info = None

    for N in range(1, 10):
        selected = ranked_features[:N]

        Xtr = X_train[:, selected]
        Xte = X_test[:, selected]

        rf = build_rf()
        rf.fit(Xtr, y_train)
        y_pred = rf.predict(Xte)

        cm = confusion_matrix(y_test, y_pred)
        acc, sen, spe, ppv, npv = compute_metrics(cm)

        results.append({
            "Split": split_name,
            "Model #": N,
            "NumFeatures": N,
            "FeaturesUsed": selected + 1,
            "Accuracy (%)": acc * 100,
            "Sensitivity (%)": sen * 100,
            "Specificity (%)": spe * 100,
            "PPV (%)": ppv * 100,
            "NPV (%)": npv * 100,
            "CM": cm
        })

        # Track best model
        if acc > best_acc:
            best_acc = acc
            best_info = {
                "model": N,
                "features": selected + 1,
                "acc": acc * 100,
                "cm": cm
            }

    best_models[split_name] = best_info


# ============================================================
# 6. SHOW RESULTS TABLE
# ============================================================

results_df = pd.DataFrame(results)
print("\n===== RANDOM FOREST RESULTS TABLE =====\n")
print(results_df)


# ============================================================
# 7. SAVE ACCURACY PLOT
# ============================================================

plt.figure(figsize=(7,5))

for split_name in splits.keys():
    sub = results_df[results_df["Split"] == split_name].sort_values("Model #")
    plt.plot(sub["NumFeatures"], sub["Accuracy (%)"], marker="o", label=split_name)

plt.xlabel("Number of Top F-score Features")
plt.ylabel("Accuracy (%)")
plt.title("Random Forest Accuracy vs Feature Count")
plt.grid(True)
plt.legend()
plt.tight_layout()

save_path = os.path.join(output_dir, "accuracy_vs_features.png")
plt.savefig(save_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"[Saved] {save_path}")


# ============================================================
# 8. SAVE BEST CONFUSION MATRIX HEATMAPS
# ============================================================

for split_name, info in best_models.items():
    cm = info["cm"]

    plt.figure(figsize=(4,3))
    plt.imshow(cm, cmap="Blues")
    plt.colorbar()
    plt.title(f"{split_name}: Best Model #{info['model']} (Acc={info['acc']:.2f}%)")

    plt.xticks([0,1], ["Pred 0 (Benign)", "Pred 1 (Malignant)"])
    plt.yticks([0,1], ["Actual 0", "Actual 1"])

    # Numbers on cells
    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=12)

    plt.tight_layout()

    safe_name = split_name.replace("-", "").replace(" ", "")
    filename = f"cm_{safe_name}_best.png"
    cm_path = os.path.join(output_dir, filename)

    plt.savefig(cm_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[Saved] {cm_path}")
