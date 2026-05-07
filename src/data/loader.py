"""
Hydraulic System Data Loader.
Loads sensor text files and target profile labels.
"""
import logging
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

def load_hydraulic_data(raw_dir: str) -> Tuple[Dict[str, np.ndarray], pd.DataFrame]:
    """
    Load the hydraulic condition monitoring dataset from raw_dir.
    
    Returns:
        data_dict: dict mapping sensor name (e.g. 'PS1') to 2D numpy array (Cycles x TimeSteps)
        targets: DataFrame with target variables for each cycle
    """
    raw_path = Path(raw_dir)
    
    profile_path = raw_path / "profile.txt"
    if not profile_path.exists():
        raise FileNotFoundError(f"Target file not found at {profile_path}")
        
    targets = pd.read_csv(profile_path, sep='\t', header=None, 
                          names=["cooler_condition", "valve_condition", "pump_leakage", "accumulator", "stable_flag"])
                          
    sensors_100hz = ["PS1", "PS2", "PS3", "PS4", "PS5", "PS6", "EPS1", "VS1"]
    sensors_10hz = ["FS1", "FS2"]
    sensors_1hz = ["TS1", "TS2", "TS3", "TS4", "CE", "CP", "SE"]
    
    data_dict = {}
    
    for s in sensors_100hz + sensors_10hz + sensors_1hz:
        file_path = raw_path / f"{s}.txt"
        if file_path.exists():
            # Some text files might have varying whitespace or tabs
            try:
                df = pd.read_csv(file_path, sep='\t', header=None)
                data_dict[s] = df.values
            except Exception as e:
                logger.error("Error reading %s: %s", file_path, e)
        else:
            logger.warning("Sensor file %s.txt missing", s)
            
    logger.info("Loaded %d sensors for %d cycles.", len(data_dict), len(targets))
    return data_dict, targets
