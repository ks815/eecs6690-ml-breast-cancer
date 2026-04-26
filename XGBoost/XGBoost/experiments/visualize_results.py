import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

with open("experiment_results.json", "r") as f:
    data = json.load(f)

fscores = data["fscores"]
accuracies = data["accuracies"]
model5 = data["model5_metrics"]

splits = ["50-50", "70-30", "80-20"]

# ---------------------------------------------------------
# Accuracy vs Number of Features
# ---------------------------------------------------------
plt.figure(figsize=(12,7))
colors = {"50-50": "blue", "70-30": "green", "80-20": "red"}

for split in splits:
    acc = accuracies[split]
    xs = list(map(int, acc.keys()))
    ys = list(acc.values())
    plt.plot(xs, ys, marker='o', label=f"{split} split", color=colors[split])

plt.title("Classification Accuracy vs. Number of Features", fontsize=16)
plt.xlabel("Number of Features (Model #N)")
plt.ylabel("Accuracy (%)")
plt.grid(True, linestyle="--", alpha=0.4)
plt.legend()
plt.savefig("accuracy_vs_features.png", dpi=300)
plt.close()


# ---------------------------------------------------------
# Confusion Matrices for Model #5
# ---------------------------------------------------------
def plot_cm(cm, title, filename):
    plt.figure(figsize=(7,6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Benign","Malignant"],
                yticklabels=["Benign","Malignant"])
    plt.title(title)
    plt.savefig(filename, dpi=300)
    plt.close()

for split in splits:
    m = model5[split]
    cm = np.array([[m["tn"], m["fp"]],[m["fn"], m["tp"]]])
    plot_cm(cm, f"Confusion Matrix (Model #5, {split})", f"confusion_matrix_{split}.png")


# ---------------------------------------------------------
# F-score ranking
# ---------------------------------------------------------
idx = fscores["80-20"]["indices"]
sc = fscores["80-20"]["scores"]
features = [f"F{i+1}" for i in idx]

plt.figure(figsize=(12,7))
bars = plt.bar(features, sc, color=["#b22222" if i<5 else "#6495ED" for i in range(9)])
plt.title("Feature Importance using F-score")
plt.ylabel("F-score")
plt.grid(axis='y', linestyle="--", alpha=0.4)

for bar, v in zip(bars, sc):
    plt.text(bar.get_x()+bar.get_width()/2, v+0.02, f"{v:.2f}", ha='center')

plt.savefig("fscore_ranking.png", dpi=300)
plt.close()


print("All plots generated.")
