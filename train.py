"""
train.py — Train hydraulic condition models from config.

Usage:
    python train.py --config configs/default.yaml
"""
import argparse
import sys
import logging
from pathlib import Path
import joblib

from src.utils.logger import setup_logger
from src.utils.io import load_config, save_json
from src.data.download import download_hydraulic_data
from src.data.dataset import prepare_dataset
from src.data.split import split_data
from src.training.search import run_grid_search

def main():
    parser = argparse.ArgumentParser(description="Train Hydraulic Condition Model")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    
    run_dir = Path(cfg["logging"]["save_dir"]) / cfg["training"]["exp_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("hydraulic", log_dir=str(run_dir), level=cfg["logging"]["level"])
    logger.info("Config loaded from %s", args.config)

    # ---- Data ----
    dc = cfg["data"]
    download_hydraulic_data(dc["raw_dir"], dc["dataset_name"])
    
    cache_path = run_dir / "features_cache.pkl"
    if cache_path.exists():
        logger.info("Loading cached features from %s", cache_path)
        X, Y, feature_names, scale_names = joblib.load(cache_path)
    else:
        logger.info("Extracting features from scratch...")
        X, Y, feature_names, scale_names = prepare_dataset(dc["raw_dir"], cfg)
        joblib.dump((X, Y, feature_names, scale_names), cache_path)
    
    # Save feature names for evaluation/explanation
    save_json({"feature_names": feature_names, "scale_names": scale_names}, str(run_dir / "features_meta.json"))
    
    X_train, X_test, Y_train, Y_test = split_data(X, Y, dc["test_ratio"], cfg["project"]["seed"])
    logger.info("Data split: Train %s, Test %s", X_train.shape, X_test.shape)
    
    # We'll save the test sets for evaluate.py
    joblib.dump((X_test, Y_test), run_dir / "test_data.pkl")

    # ---- Train / Search ----
    all_results = {}
    best_models = {}
    
    for target in dc["targets"]:
        logger.info("="*50)
        logger.info(f"Starting Grid Search for Target: {target}")
        logger.info("="*50)
        
        best_model, best_name, target_results = run_grid_search(X_train, Y_train, target, cfg)
        
        all_results[target] = {}
        for name, res in target_results.items():
            # Save each trained model
            model_path = run_dir / f"{target}_{name}.pkl"
            joblib.dump(res["model"], model_path)
            
            all_results[target][name] = {
                "cv_score": res["cv_score"],
                "train_time": res["train_time"],
                "model_path": str(model_path)
            }
            
        best_models[target] = best_name
        
    save_json(all_results, str(run_dir / "train_results.json"))
    
    logger.info("="*50)
    logger.info("Training complete. Outputs saved in %s", run_dir)
    logger.info("Best models selected:")
    for t, m in best_models.items():
        logger.info(f"  {t}: {m}")
        
    print("\nTraining completed successfully.")
    print(f"Run 'python evaluate.py --run_dir {run_dir}' to evaluate the models and generate plots.")


if __name__ == "__main__":
    main()
