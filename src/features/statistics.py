import numpy as np
from scipy.stats import kurtosis, entropy
import math

def calc_energy(x):
    return np.sum(x**2) / (len(x) + 1e-8)

def calc_entropy(x):
    p = np.abs(x)
    p_sum = np.sum(p)
    if p_sum == 0 or math.isnan(p_sum):
        return 0
    p = p / p_sum
    # Filter out 0 for log
    p = p[p > 0]
    return entropy(p)

def extract_statistics(coeffs, stats_list=["energy", "entropy", "mean", "std", "kurtosis"]):
    features = []
    
    for c in coeffs:
        c_stats = []
        if "energy" in stats_list:
            c_stats.append(calc_energy(c))
        if "entropy" in stats_list:
            c_stats.append(calc_entropy(c))
        if "mean" in stats_list:
            c_stats.append(np.mean(c))
        if "std" in stats_list:
            c_stats.append(np.std(c))
        if "kurtosis" in stats_list:
            k = kurtosis(c, nan_policy='omit')
            c_stats.append(0 if math.isnan(k) else k)
        features.extend(c_stats)
        
    return np.array(features)
