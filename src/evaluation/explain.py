from sklearn.inspection import permutation_importance
import numpy as np
import logging

logger = logging.getLogger(__name__)

def get_feature_importance(model, X, y, feature_names):
    """
    Computes permutation importance.
    Since SVM with precomputed/rbf kernels don't have .coef_, we use this agnostic method.
    """
    try:
        result = permutation_importance(model, X, y, n_repeats=3, random_state=42, n_jobs=-1)
        importances = result.importances_mean
        
        indices = np.argsort(importances)[::-1]
        
        # Take top 30 to avoid massive lists in memory/JSON
        top_k = min(30, len(indices))
        indices = indices[:top_k]
        
        sorted_features = [feature_names[i] for i in indices]
        sorted_importances = importances[indices].tolist()
        
        return sorted_features, sorted_importances
    except Exception as e:
        logger.error(f"Failed to compute permutation importance: {e}")
        return [], []

def get_scale_importance(feature_names, importances):
    """
    Aggregates feature importances back to their wavelet scales.
    Example feature name: 'PS1_Detail_4_energy' -> 'PS1_Detail_4'
    """
    scale_dict = {}
    for feat, imp in zip(feature_names, importances):
        # The scale is everything before the last underscore (which is the stat)
        parts = feat.split('_')
        if len(parts) >= 3:
            scale_name = "_".join(parts[:-1])
            scale_dict[scale_name] = scale_dict.get(scale_name, 0) + imp
            
    # Sort scales
    sorted_scales = sorted(scale_dict.items(), key=lambda x: x[1], reverse=True)
    return [x[0] for x in sorted_scales], [x[1] for x in sorted_scales]
