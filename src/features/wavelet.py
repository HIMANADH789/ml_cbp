import pywt
import numpy as np

def extract_wavelet_coeffs(signal: np.ndarray, wavelet: str = "db4", level: int = 4):
    """
    Performs Discrete Wavelet Transform.
    Returns a list of arrays: [cA_n, cD_n, cD_{n-1}, ..., cD_1]
    """
    max_level = pywt.dwt_max_level(len(signal), wavelet)
    actual_level = min(level, max_level)
    if actual_level == 0:
        return [signal]
    
    coeffs = pywt.wavedec(signal, wavelet, level=actual_level)
    return coeffs
