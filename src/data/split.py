import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from typing import Tuple

def split_data(
    X: np.ndarray, 
    Y: pd.DataFrame, 
    test_ratio: float = 0.3, 
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
    """
    Splits the dataset into training and testing sets.
    """
    # For a multi-target problem with independent targets, standard random split is robust enough,
    # as 2205 cycles provides a decent distribution. 
    # Alternatively, you could stratify on a combined string of labels if classes were highly imbalanced.
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=test_ratio, random_state=random_state
    )
    return X_train, X_test, Y_train, Y_test
