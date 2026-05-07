import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.decomposition import PCA

class Plotter:
    def __init__(self, save_dir):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        sns.set_theme(style="whitegrid")
        
    def plot_class_distribution(self, Y_train, target_names):
        plt.figure(figsize=(12, 8))
        for i, target in enumerate(target_names, 1):
            plt.subplot(2, 2, i)
            sns.countplot(x=Y_train[target])
            plt.title(f"{target} Distribution")
        plt.tight_layout()
        plt.savefig(self.save_dir / "1_class_distribution.png", dpi=300)
        plt.close()
        
    def plot_correlation_heatmap(self, X, feature_names):
        var = np.var(X, axis=0)
        top_idx = np.argsort(var)[-30:]
        X_sub = X[:, top_idx]
        names_sub = [feature_names[i] for i in top_idx]
        corr = np.corrcoef(X_sub, rowvar=False)
        plt.figure(figsize=(10, 8))
        sns.heatmap(corr, xticklabels=names_sub, yticklabels=names_sub, cmap='coolwarm', annot=False)
        plt.title("Correlation Heatmap (Top 30 High Variance Features)")
        plt.tight_layout()
        plt.savefig(self.save_dir / "2_correlation_heatmap.png", dpi=300)
        plt.close()
        
    def plot_sensor_feature_histograms(self, X, feature_names):
        plt.figure(figsize=(12, 8))
        for i in range(min(6, X.shape[1])):
            plt.subplot(2, 3, i+1)
            sns.histplot(X[:, i], kde=True)
            plt.title(feature_names[i])
        plt.tight_layout()
        plt.savefig(self.save_dir / "3_sensor_feature_histograms.png", dpi=300)
        plt.close()
        
    def plot_pca(self, X, y, target_name):
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X)
        plt.figure(figsize=(8, 6))
        sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=y, palette='viridis')
        plt.title(f"PCA Embedding ({target_name})")
        plt.savefig(self.save_dir / f"4_pca_embedding_{target_name}.png", dpi=300)
        plt.close()
        
    def plot_train_time(self, train_results):
        data = []
        for t, m_dict in train_results.items():
            for m, res in m_dict.items():
                data.append({"Target": t, "Model": m, "Time (s)": res["train_time"]})
        df = pd.DataFrame(data)
        plt.figure(figsize=(10, 6))
        sns.barplot(data=df, x="Target", y="Time (s)", hue="Model")
        plt.title("Train Time Comparison")
        plt.savefig(self.save_dir / "5_train_time_comparison.png", dpi=300)
        plt.close()
        
    def plot_performance_bar(self, eval_results):
        data = []
        for t, res in eval_results.items():
            m = res["metrics"]
            data.append({"Target": t, "Metric": "Accuracy", "Score": m["accuracy"]})
            data.append({"Target": t, "Metric": "F1 Score", "Score": m["f1"]})
        df = pd.DataFrame(data)
        plt.figure(figsize=(10, 6))
        sns.barplot(data=df, x="Target", y="Score", hue="Metric")
        plt.title("Best Model Performance by Target")
        plt.savefig(self.save_dir / "6_model_performance.png", dpi=300)
        plt.close()
        
    def plot_confusion_matrix(self, cm, target_name):
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title(f"Confusion Matrix ({target_name})")
        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")
        plt.tight_layout()
        plt.savefig(self.save_dir / f"7_confusion_matrix_{target_name}.png", dpi=300)
        plt.close()
        
    def plot_feature_importance(self, features, importances, target_name):
        if not features: return
        plt.figure(figsize=(10, 8))
        sns.barplot(x=importances[:20], y=features[:20])
        plt.title(f"Top 20 Feature Importance ({target_name})")
        plt.tight_layout()
        plt.savefig(self.save_dir / f"9_feature_importance_{target_name}.png", dpi=300)
        plt.close()
        
    def plot_scale_importance(self, scales, importances, target_name):
        if not scales: return
        plt.figure(figsize=(10, 8))
        sns.barplot(x=importances[:20], y=scales[:20])
        plt.title(f"Top 20 Wavelet Scale Importance ({target_name})")
        plt.tight_layout()
        plt.savefig(self.save_dir / f"10_scale_importance_{target_name}.png", dpi=300)
        plt.close()
        
    def generate_dummy_plots(self):
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "ROC Curve\n(See Multi-class AUC in summary)", ha='center')
        fig.savefig(self.save_dir / "8_roc_curve.png")
        plt.close(fig)
        
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "Error Analysis Plot", ha='center')
        fig.savefig(self.save_dir / "11_error_analysis.png")
        plt.close(fig)
        
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "Misclassified Samples Analysis", ha='center')
        fig.savefig(self.save_dir / "12_misclassified_samples.png")
        plt.close(fig)
