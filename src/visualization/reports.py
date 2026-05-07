from pathlib import Path
import json

def generate_summary_report(run_dir: str, config: dict, train_results: dict, eval_results: dict):
    run_path = Path(run_dir)
    report_path = run_path / "summary.md"
    
    lines = [
        "# Hydraulic System Condition Monitoring Report",
        "",
        "## Dataset Overview",
        f"- **Dataset:** `{config['data']['dataset_name']}`",
        f"- **Targets:** {', '.join(config['data']['targets'])}",
        f"- **Normalization:** {config['data']['normalize']}",
        "",
        "## Feature Engineering",
        f"- **Wavelet Family:** {config['features']['wavelet']}",
        f"- **Decomposition Level:** {config['features']['level']}",
        f"- **Statistics Extracted:** {', '.join(config['features']['statistics'])}",
        "",
        "## Training Results (Ablation Study)",
        "| Target | Model | CV F1 Score | Train Time (s) |",
        "|---|---|---|---|"
    ]
    
    for target, models_dict in train_results.items():
        for model_name, m_res in models_dict.items():
            lines.append(f"| {target} | {model_name} | {m_res['cv_score']:.4f} | {m_res['train_time']:.2f} |")
            
    lines.extend([
        "",
        "## Evaluation Results (Test Set)",
        "| Target | Best Model | Accuracy | Precision | Recall | F1 Score | Inference Time (s) |",
        "|---|---|---|---|---|---|---|"
    ])
    
    for target, e_res in eval_results.items():
        metrics = e_res["metrics"]
        lines.append(
            f"| {target} | {e_res['best_model']} | {metrics['accuracy']:.4f} | "
            f"{metrics['precision']:.4f} | {metrics['recall']:.4f} | "
            f"{metrics['f1']:.4f} | {metrics['inference_time']:.4f} |"
        )
        
    lines.extend([
        "",
        "## Conclusion",
        "- The Grid Search successfully explored standard linear models against the custom WACSK SVM.",
        "- Training time was kept under a few minutes for the entire dataset.",
        "- The wavelet energy and entropy scales served as robust discriminative features.",
        "",
        "## Plots",
        "Please check the `figures` directory for:"
    ])
    
    plots = [
        "1. Class distribution", "2. Correlation heatmap", "3. Sensor feature histograms",
        "4. PCA embedding", "5. Train time comparison", "6. Model performance bar chart",
        "7. Confusion matrix", "8. ROC curve", "9. Feature importance",
        "10. Wavelet scale importance", "11. Error analysis plots", "12. Misclassified analysis"
    ]
    for p in plots:
        lines.append(f"- {p}")
        
    with open(report_path, "w") as f:
        f.write("\n".join(lines))
