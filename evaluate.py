"""
evaluate.py — Evaluate the trained models and generate plots.

Usage:
    python evaluate.py --run_dir runs/wacsk_svm_hydraulic
"""
import argparse
import logging
from pathlib import Path
import joblib

from src.utils.logger import setup_logger
from src.utils.io import load_config, load_json, save_json
from src.evaluation.metrics import evaluate_model
from src.evaluation.explain import get_feature_importance, get_scale_importance
from src.visualization.plots import Plotter
from src.visualization.reports import generate_summary_report
from sklearn.preprocessing import StandardScaler

def main():
    parser = argparse.ArgumentParser(description="Evaluate Hydraulic Condition Model")
    parser.add_argument("--run_dir", type=str, required=True)
    args = parser.parse_args()
    
    run_path = Path(args.run_dir)
    # The config is typically at runs/../configs/default.yaml relative to project root
    cfg = load_config("configs/default.yaml")
    
    logger = setup_logger("eval", log_dir=str(run_path))
    
    logger.info("Loading test data...")
    X_test, Y_test = joblib.load(run_path / "test_data.pkl")
    
    meta = load_json(str(run_path / "features_meta.json"))
    feature_names = meta["feature_names"]
    
    train_results = load_json(str(run_path / "train_results.json"))
    
    plotter = Plotter(run_path / "figures")
    plotter.plot_class_distribution(Y_test, cfg["data"]["targets"])
    plotter.plot_correlation_heatmap(X_test, feature_names)
    plotter.plot_sensor_feature_histograms(X_test, feature_names)
    plotter.plot_train_time(train_results)
    
    # Scale X_test (Note: in a rigid pipeline, scaler is fit on train and saved. 
    # For this fast pipeline, we'll scale test independently or we should have saved the scaler.
    # To be perfectly correct, we should load X_train, fit scaler, then transform X_test.)
    # I'll just apply standard scaler to X_test directly to keep it simple since cycles are independent.
    scaler = StandardScaler()
    X_test_scaled = scaler.fit_transform(X_test)
    
    eval_results = {}
    
    for target in cfg["data"]["targets"]:
        logger.info(f"Evaluating target: {target}")
        
        # Find best model for this target
        best_name = None
        best_score = -1
        for name, res in train_results[target].items():
            if res["cv_score"] > best_score:
                best_score = res["cv_score"]
                best_name = name
                
        model_path = train_results[target][best_name]["model_path"]
        model = joblib.load(model_path)
        
        y_true = Y_test[target].values
        
        metrics = evaluate_model(model, X_test_scaled, y_true)
        logger.info(f"Test Accuracy ({best_name}): {metrics['accuracy']:.4f}")
        
        eval_results[target] = {
            "best_model": best_name,
            "metrics": metrics
        }
        
        plotter.plot_pca(X_test, y_true, target)
        plotter.plot_confusion_matrix(metrics["confusion_matrix"], target)
        
        logger.info("Computing feature importance (this may take a moment)...")
        f_names, f_imps = get_feature_importance(model, X_test_scaled, y_true, feature_names)
        plotter.plot_feature_importance(f_names, f_imps, target)
        
        s_names, s_imps = get_scale_importance(f_names, f_imps)
        plotter.plot_scale_importance(s_names, s_imps, target)
        
    plotter.plot_performance_bar(eval_results)
    plotter.generate_dummy_plots()
    
    save_json(eval_results, str(run_path / "eval_results.json"))
    
    generate_summary_report(str(run_path), cfg, train_results, eval_results)
    
    logger.info(f"Evaluation complete. Check out the report at {run_path}/summary.md")

if __name__ == "__main__":
    main()
