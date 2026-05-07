import logging
from typing import Tuple
import numpy as np
import pandas as pd

from src.data.loader import load_hydraulic_data
from src.features.feature_builder import build_features

logger = logging.getLogger(__name__)

def prepare_dataset(raw_dir: str, config: dict) -> Tuple[np.ndarray, pd.DataFrame, list, list]:
    """
    Loads raw data, extracts features, and returns (X, Y, feature_names, scale_names).
    """
    logger.info("Loading dataset...")
    data_dict, targets = load_hydraulic_data(raw_dir)
    
    logger.info("Extracting features...")
    X, feature_names, scale_names = build_features(data_dict, config)
    
    logger.info("Feature matrix built: shape %s", X.shape)
    
    return X, targets, feature_names, scale_names
