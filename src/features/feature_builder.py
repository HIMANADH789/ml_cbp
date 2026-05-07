import logging
import numpy as np
from src.features.wavelet import extract_wavelet_coeffs
from src.features.statistics import extract_statistics

logger = logging.getLogger(__name__)

def build_features(data_dict: dict, config: dict):
    f_cfg = config.get("features", {})
    wavelet = f_cfg.get("wavelet", "db4")
    level = f_cfg.get("level", 4)
    stats_list = f_cfg.get("statistics", ["energy", "entropy", "mean", "std", "kurtosis"])
    
    sensor_names = list(data_dict.keys())
    if not sensor_names:
        return np.array([]), [], []
        
    n_cycles = data_dict[sensor_names[0]].shape[0]
    X_rows = []
    
    feature_names = []
    scale_names = []
    
    # Build feature names
    for s in sensor_names:
        sample_sig = data_dict[s][0]
        # Ignore NaNs for dummy extraction
        if np.isnan(sample_sig).any():
            sample_sig = np.nan_to_num(sample_sig, nan=0.0)
            
        dummy_coeffs = extract_wavelet_coeffs(sample_sig, wavelet, level)
        for i in range(len(dummy_coeffs)):
            scale_name = f"{s}_Approx" if i == 0 else f"{s}_Detail_{len(dummy_coeffs)-i}"
            scale_names.append(scale_name)
            for stat in stats_list:
                feature_names.append(f"{scale_name}_{stat}")
                
    for i in range(n_cycles):
        row_feats = []
        for s in sensor_names:
            sig = data_dict[s][i]
            if np.isnan(sig).any():
                mean_val = np.nanmean(sig)
                if np.isnan(mean_val): mean_val = 0.0
                sig = np.nan_to_num(sig, nan=mean_val)
                
            coeffs = extract_wavelet_coeffs(sig, wavelet, level)
            feats = extract_statistics(coeffs, stats_list)
            row_feats.append(feats)
        X_rows.append(np.concatenate(row_feats))
        
    X = np.vstack(X_rows)
    return X, feature_names, scale_names
