from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_auc_score
import time
import logging

logger = logging.getLogger(__name__)

def evaluate_model(model, X_test, y_test):
    start = time.time()
    preds = model.predict(X_test)
    inf_time = time.time() - start
    
    acc = accuracy_score(y_test, preds)
    p, r, f, _ = precision_recall_fscore_support(y_test, preds, average='weighted', zero_division=0)
    
    # Try ROC AUC if available
    roc = None
    try:
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_test)
            unique_classes = len(set(y_test))
            if unique_classes == 2:
                # Binary
                if probs.shape[1] == 2:
                    roc = roc_auc_score(y_test, probs[:, 1])
            elif unique_classes > 2:
                # Multi-class
                roc = roc_auc_score(y_test, probs, multi_class='ovr')
    except Exception as e:
        logger.debug(f"ROC AUC failed: {e}")
        
    cm = confusion_matrix(y_test, preds).tolist()
    
    return {
        "accuracy": float(acc),
        "precision": float(p),
        "recall": float(r),
        "f1": float(f),
        "roc_auc": float(roc) if roc is not None else None,
        "inference_time": float(inf_time),
        "confusion_matrix": cm
    }
