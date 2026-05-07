import time
import logging
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import make_scorer, accuracy_score
from sklearn.preprocessing import StandardScaler
from src.models.registry import get_all_models

logger = logging.getLogger(__name__)

def run_grid_search(X_train, Y_train, target_name, config):
    """
    Runs grid search over baselines and WACSK-SVM.
    Returns a dictionary of trained models and their metrics.
    """
    models = get_all_models()
    
    # We will do a small grid search on the wacsk_svm as requested
    param_grid = config["training"].get("param_grid", {
        "C": [0.1, 1, 10, 100],
        "gamma": ["scale", 0.1, 0.01],
        "alpha": [0.2, 0.5, 0.8],
        "degree": [2, 3]
    })
    
    cv_splits = config["data"].get("n_splits", 3)
    
    results = {}
    best_overall_model = None
    best_overall_score = -1
    best_model_name = ""
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    
    y = Y_train[target_name].values
    scorer = make_scorer(accuracy_score)
    
    for name, model in models.items():
        logger.info(f"Training {name} for target {target_name}...")
        start_time = time.time()
        
        if name == "wacsk_svm":
            # Grid search for WACSK-SVM
            gs = GridSearchCV(model, param_grid, cv=cv_splits, scoring=scorer, n_jobs=-1)
            gs.fit(X_scaled, y)
            best_model = gs.best_estimator_
            score = gs.best_score_
            logger.info(f"WACSK-SVM best params: {gs.best_params_}")
        else:
            # Baseline training
            model.fit(X_scaled, y)
            best_model = model
            from sklearn.model_selection import cross_val_score
            cv_scores = cross_val_score(model, X_scaled, y, cv=cv_splits, scoring=scorer, n_jobs=-1)
            score = cv_scores.mean()
            
        train_time = time.time() - start_time
        logger.info(f"{name} trained in {train_time:.2f}s, CV Accuracy: {score:.4f}")
        
        results[name] = {
            "model": best_model,
            "cv_score": score,
            "train_time": train_time
        }
        
        if score > best_overall_score:
            best_overall_score = score
            best_overall_model = best_model
            best_model_name = name
            
    logger.info(f"Best overall model for {target_name}: {best_model_name} (Accuracy: {best_overall_score:.4f})")
    
    return best_overall_model, best_model_name, results
