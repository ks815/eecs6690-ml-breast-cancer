"""
Visualization script for experiment results
Generates comprehensive visualizations from experiment log
"""

import re
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Set Chinese font support
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def parse_experiment_log(log_file: str) -> dict:
    """Parse experiment log file and extract metrics"""
    with open(log_file, 'r', encoding='utf-8') as f:
        content = f.read()

    experiments = {}

    # Parse different train-test splits
    split_patterns = {
        '50-50': r'EXPERIMENT: 50-50 Train-Test Split.*?(?=EXPERIMENT:|$)',
        '70-30': r'EXPERIMENT: 70-30 Train-Test Split.*?(?=EXPERIMENT:|$)',
        '80-20': r'EXPERIMENT: 80-20 Train-Test Split.*?(?=EXPERIMENT:|$)'
    }

    for split_name, pattern in split_patterns.items():
        match = re.search(pattern, content, re.DOTALL)
        if match:
            split_content = match.group(0)
            experiments[split_name] = parse_split_section(split_content)

    return experiments

def parse_split_section(section: str) -> list:
    """Parse a single train-test split section"""
    models = []

    # Find all model sections
    model_pattern = r'Model #(\d+):.*?Using top (\d+) feature\(s\).*?Classification Accuracy:\s+([\d.]+)%.*?Sensitivity \(Recall\):\s+([\d.]+)%.*?Specificity:\s+([\d.]+)%.*?Positive Predictive Val:\s+([\d.]+)%.*?Negative Predictive Val:\s+([\d.]+)%.*?TP:\s+(\d+)\s+FP:\s+(\d+).*?FN:\s+(\d+)\s+TN:\s+(\d+)'

    for match in re.finditer(model_pattern, section, re.DOTALL):
        model_data = {
            'model_num': int(match.group(1)),
            'num_features': int(match.group(2)),
            'accuracy': float(match.group(3)),
            'sensitivity': float(match.group(4)),
            'specificity': float(match.group(5)),
            'ppv': float(match.group(6)),
            'npv': float(match.group(7)),
            'tp': int(match.group(8)),
            'fp': int(match.group(9)),
            'fn': int(match.group(10)),
            'tn': int(match.group(11))
        }
        models.append(model_data)

    return models

def plot_accuracy_comparison(experiments: dict, output_dir: Path):
    """Plot accuracy comparison across different splits"""
    fig, ax = plt.subplots(figsize=(12, 6))

    splits = ['50-50', '70-30', '80-20']
    colors = ['#d62728', '#2ca02c', '#1f77b4']
    markers = ['o', 's', '^']

    for split, color, marker in zip(splits, colors, markers):
        if split in experiments:
            models = experiments[split]
            x = [m['num_features'] for m in models]
            y = [m['accuracy'] for m in models]
            ax.plot(x, y, marker=marker, linewidth=2, markersize=8,
                   color=color, label=f'{split} Split', alpha=0.8)

    ax.set_xlabel('Number of Features', fontsize=12, fontweight='bold')
    ax.set_ylabel('Classification Accuracy (%)', fontsize=12, fontweight='bold')
    ax.set_title('Model Performance Comparison\nAcross Different Train-Test Splits',
                fontsize=14, fontweight='bold', pad=20)
    ax.legend(fontsize=11, loc='lower right')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xticks(range(1, 10))
    ax.set_ylim([75, 100])

    plt.tight_layout()
    plt.savefig(output_dir / 'accuracy_comparison.png', dpi=300, bbox_inches='tight')
    print(f"[OK] Saved: {output_dir / 'accuracy_comparison.png'}")
    plt.close()

def plot_metrics_heatmap(experiments: dict, output_dir: Path):
    """Plot heatmap of all metrics for 50-50 split"""
    if '50-50' not in experiments:
        return

    models = experiments['50-50']
    metrics = ['Accuracy', 'Sensitivity', 'Specificity', 'PPV', 'NPV']
    metric_keys = ['accuracy', 'sensitivity', 'specificity', 'ppv', 'npv']

    data = np.array([[m[key] for key in metric_keys] for m in models])

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(data, cmap='RdYlGn', aspect='auto', vmin=40, vmax=100)

    # Set ticks
    ax.set_xticks(np.arange(len(metrics)))
    ax.set_yticks(np.arange(len(models)))
    ax.set_xticklabels(metrics, fontsize=11)
    ax.set_yticklabels([f'Model #{m["model_num"]} ({m["num_features"]} features)'
                        for m in models], fontsize=10)

    # Add text annotations
    for i in range(len(models)):
        for j in range(len(metrics)):
            text = ax.text(j, i, f'{data[i, j]:.1f}',
                          ha="center", va="center", color="black", fontsize=9)

    ax.set_title('Performance Metrics Heatmap (50-50 Split)',
                fontsize=14, fontweight='bold', pad=20)

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Performance (%)', fontsize=11)

    plt.tight_layout()
    plt.savefig(output_dir / 'metrics_heatmap.png', dpi=300, bbox_inches='tight')
    print(f"[OK] Saved: {output_dir / 'metrics_heatmap.png'}")
    plt.close()

def plot_confusion_matrices(experiments: dict, output_dir: Path):
    """Plot confusion matrices for selected models"""
    if '50-50' not in experiments:
        return

    models = experiments['50-50']
    selected_models = [m for m in models if m['model_num'] in [3, 6, 8]]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for idx, model in enumerate(selected_models):
        ax = axes[idx]

        # Create confusion matrix
        cm = np.array([[model['tn'], model['fp']],
                       [model['fn'], model['tp']]])

        im = ax.imshow(cm, cmap='Blues', alpha=0.6)

        # Add text
        for i in range(2):
            for j in range(2):
                text = ax.text(j, i, str(cm[i, j]),
                             ha="center", va="center",
                             color="black", fontsize=24, fontweight='bold')

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(['Benign\n(Predicted)', 'Malignant\n(Predicted)'], fontsize=10)
        ax.set_yticklabels(['Benign\n(Actual)', 'Malignant\n(Actual)'], fontsize=10)

        acc = model['accuracy']
        title = f'Model #{model["model_num"]} ({model["num_features"]} features)\nAccuracy: {acc:.2f}%'
        ax.set_title(title, fontsize=11, fontweight='bold')

        # Add grid
        ax.set_xticks([0.5], minor=True)
        ax.set_yticks([0.5], minor=True)
        ax.grid(which="minor", color="gray", linestyle='-', linewidth=2)

    plt.suptitle('Confusion Matrices Comparison (50-50 Split)',
                fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / 'confusion_matrices.png', dpi=300, bbox_inches='tight')
    print(f"[OK] Saved: {output_dir / 'confusion_matrices.png'}")
    plt.close()

def plot_sensitivity_specificity(experiments: dict, output_dir: Path):
    """Plot sensitivity vs specificity trade-off"""
    fig, ax = plt.subplots(figsize=(10, 8))

    splits = ['50-50', '70-30', '80-20']
    colors = ['#d62728', '#2ca02c', '#1f77b4']
    markers = ['o', 's', '^']

    for split, color, marker in zip(splits, colors, markers):
        if split in experiments:
            models = experiments[split]
            sensitivity = [m['sensitivity'] for m in models]
            specificity = [m['specificity'] for m in models]

            # Plot line
            ax.plot(specificity, sensitivity, marker=marker, linewidth=2,
                   markersize=10, color=color, label=f'{split} Split', alpha=0.7)

            # Add model numbers as annotations
            for m in models:
                if m['model_num'] in [1, 3, 6, 8]:  # Annotate selected models
                    ax.annotate(f'{m["model_num"]}',
                              (m['specificity'], m['sensitivity']),
                              textcoords="offset points", xytext=(5, 5),
                              fontsize=8, alpha=0.7)

    # Add diagonal reference line (perfect balance)
    ax.plot([0, 100], [0, 100], 'k--', alpha=0.3, linewidth=1, label='Perfect Balance')

    ax.set_xlabel('Specificity (%)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Sensitivity (Recall) (%)', fontsize=12, fontweight='bold')
    ax.set_title('Sensitivity vs Specificity Trade-off',
                fontsize=14, fontweight='bold', pad=20)
    ax.legend(fontsize=10, loc='lower left')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xlim([40, 102])
    ax.set_ylim([40, 102])

    plt.tight_layout()
    plt.savefig(output_dir / 'sensitivity_specificity.png', dpi=300, bbox_inches='tight')
    print(f"[OK] Saved: {output_dir / 'sensitivity_specificity.png'}")
    plt.close()

def plot_model_comparison_radar(experiments: dict, output_dir: Path):
    """Create radar chart comparing top models"""
    if '50-50' not in experiments:
        return

    models = experiments['50-50']
    selected_models = [m for m in models if m['model_num'] in [3, 5, 6]]

    categories = ['Accuracy', 'Sensitivity', 'Specificity', 'PPV', 'NPV']
    num_vars = len(categories)

    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))

    colors = ['#d62728', '#2ca02c', '#1f77b4']

    for idx, model in enumerate(selected_models):
        values = [
            model['accuracy'],
            model['sensitivity'],
            model['specificity'],
            model['ppv'],
            model['npv']
        ]
        values += values[:1]

        ax.plot(angles, values, 'o-', linewidth=2, color=colors[idx],
               label=f'Model #{model["model_num"]} ({model["num_features"]} features)',
               markersize=8)
        ax.fill(angles, values, alpha=0.15, color=colors[idx])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=12)
    ax.set_ylim(90, 100)
    ax.set_yticks([92, 94, 96, 98, 100])
    ax.set_yticklabels(['92%', '94%', '96%', '98%', '100%'], fontsize=10)
    ax.grid(True, alpha=0.3)

    ax.set_title('Top Models Performance Comparison (50-50 Split)',
                fontsize=14, fontweight='bold', pad=30)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)

    plt.tight_layout()
    plt.savefig(output_dir / 'model_comparison_radar.png', dpi=300, bbox_inches='tight')
    print(f"[OK] Saved: {output_dir / 'model_comparison_radar.png'}")
    plt.close()

def plot_anomaly_analysis(experiments: dict, output_dir: Path):
    """Highlight the performance drop in Model #8 and #9"""
    if '50-50' not in experiments:
        return

    models = experiments['50-50']

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

    # Plot 1: Accuracy drop
    x = [m['num_features'] for m in models]
    accuracy = [m['accuracy'] for m in models]

    colors = ['#2ca02c' if a > 95 else '#d62728' for a in accuracy]
    bars1 = ax1.bar(x, accuracy, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)

    # Highlight anomalies
    for i, (xi, acc) in enumerate(zip(x, accuracy)):
        if acc < 85:
            ax1.annotate(f'WARNING: {acc:.1f}%', xy=(xi, acc),
                        xytext=(0, -30), textcoords='offset points',
                        ha='center', fontsize=11, fontweight='bold',
                        color='red',
                        bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7),
                        arrowprops=dict(arrowstyle='->', color='red', lw=2))

    ax1.axhline(y=95, color='gray', linestyle='--', alpha=0.5, label='95% Threshold')
    ax1.set_xlabel('Number of Features', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Classification Accuracy (%)', fontsize=12, fontweight='bold')
    ax1.set_title('Model Performance Anomaly Detection (50-50 Split)',
                 fontsize=13, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_ylim([70, 100])
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3, axis='y')

    # Plot 2: Sensitivity vs Specificity imbalance
    sensitivity = [m['sensitivity'] for m in models]
    specificity = [m['specificity'] for m in models]

    x_pos = np.arange(len(x))
    width = 0.35

    bars2 = ax2.bar(x_pos - width/2, sensitivity, width, label='Sensitivity',
                    color='#ff7f0e', alpha=0.8, edgecolor='black')
    bars3 = ax2.bar(x_pos + width/2, specificity, width, label='Specificity',
                    color='#1f77b4', alpha=0.8, edgecolor='black')

    # Highlight imbalanced models
    for i, (sens, spec) in enumerate(zip(sensitivity, specificity)):
        if abs(sens - spec) > 50:
            ax2.annotate(f'Imbalanced!\nΔ={abs(sens-spec):.1f}%',
                        xy=(i, max(sens, spec)),
                        xytext=(0, 10), textcoords='offset points',
                        ha='center', fontsize=9, fontweight='bold',
                        color='red',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))

    ax2.set_xlabel('Model Number', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Performance (%)', fontsize=12, fontweight='bold')
    ax2.set_title('Sensitivity-Specificity Imbalance Analysis',
                 fontsize=13, fontweight='bold')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f'#{i}' for i in x])
    ax2.set_ylim([0, 105])
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(output_dir / 'anomaly_analysis.png', dpi=300, bbox_inches='tight')
    print(f"[OK] Saved: {output_dir / 'anomaly_analysis.png'}")
    plt.close()

def generate_summary_report(experiments: dict, output_dir: Path):
    """Generate text summary report"""
    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append("EXPERIMENT RESULTS SUMMARY")
    report_lines.append("=" * 80)
    report_lines.append("")

    for split_name, models in experiments.items():
        report_lines.append(f"\n{split_name} Train-Test Split:")
        report_lines.append("-" * 80)

        # Find best model
        best_model = max(models, key=lambda m: m['accuracy'])
        report_lines.append(f"Best Model: #{best_model['model_num']} "
                          f"({best_model['num_features']} features)")
        report_lines.append(f"  Accuracy:    {best_model['accuracy']:.2f}%")
        report_lines.append(f"  Sensitivity: {best_model['sensitivity']:.2f}%")
        report_lines.append(f"  Specificity: {best_model['specificity']:.2f}%")
        report_lines.append("")

        # Find anomalies
        anomalies = [m for m in models if m['accuracy'] < 85]
        if anomalies:
            report_lines.append("[WARNING] Performance Anomalies Detected:")
            for m in anomalies:
                report_lines.append(f"  Model #{m['model_num']}: "
                                  f"Accuracy = {m['accuracy']:.2f}% "
                                  f"(Sensitivity: {m['sensitivity']:.2f}%, "
                                  f"Specificity: {m['specificity']:.2f}%)")
        report_lines.append("")

    report_lines.append("=" * 80)

    report_text = "\n".join(report_lines)

    output_file = output_dir / 'summary_report.txt'
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(report_text)

    print(f"[OK] Saved: {output_file}")
    return report_text

def main():
    """Main visualization function"""
    log_file = Path(__file__).parent / 'experiment_log.txt'
    output_dir = Path(__file__).parent.parent / 'results'
    output_dir.mkdir(exist_ok=True)

    print("=" * 80)
    print("GENERATING EXPERIMENT VISUALIZATIONS")
    print("=" * 80)
    print(f"\nReading experiment log: {log_file}")

    # Parse experiment results
    experiments = parse_experiment_log(str(log_file))

    print(f"\nParsed {len(experiments)} experiment configurations")
    for split_name, models in experiments.items():
        print(f"  {split_name}: {len(models)} models")

    print("\nGenerating visualizations...")
    print("-" * 80)

    # Generate all plots
    plot_accuracy_comparison(experiments, output_dir)
    plot_metrics_heatmap(experiments, output_dir)
    plot_confusion_matrices(experiments, output_dir)
    plot_sensitivity_specificity(experiments, output_dir)
    plot_model_comparison_radar(experiments, output_dir)
    plot_anomaly_analysis(experiments, output_dir)

    # Generate summary report
    print("\nGenerating summary report...")
    print("-" * 80)
    report = generate_summary_report(experiments, output_dir)
    print(report)

    print("\n" + "=" * 80)
    print(f"[SUCCESS] ALL VISUALIZATIONS COMPLETED!")
    print(f"Results saved to: {output_dir}")
    print("=" * 80)

if __name__ == '__main__':
    main()
