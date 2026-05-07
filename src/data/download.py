import os
import subprocess
import logging
import urllib.request
import zipfile
from pathlib import Path

logger = logging.getLogger(__name__)

def download_hydraulic_data(raw_dir: str, dataset_name: str = "arnabbiswas1/hydraulic-system-condition-monitoring"):
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    
    # Check if files already exist
    expected_files = ["profile.txt", "PS1.txt", "FS1.txt", "TS1.txt"]
    if all((raw_path / f).exists() for f in expected_files):
        logger.info("Dataset already exists in %s", raw_dir)
        return

    logger.info("Attempting to download dataset %s via Kaggle API...", dataset_name)
    try:
        subprocess.run([
            "kaggle", "datasets", "download", "-d", dataset_name, "-p", str(raw_dir), "--unzip"
        ], check=True)
        logger.info("Kaggle download and extraction complete.")
        return
    except Exception as e:
        logger.warning("Kaggle API download failed. (e.g. 403 Forbidden or missing kaggle.json).")
        logger.info("Falling back to the UCI Hydraulic dataset mirror...")
        
    uci_url = "https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip"
    zip_path = raw_path / "dataset.zip"
    try:
        urllib.request.urlretrieve(uci_url, zip_path)
        logger.info("Downloaded zip from UCI successfully. Extracting...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(raw_path)
        os.remove(zip_path)
        logger.info("UCI dataset extraction complete.")
    except Exception as e:
        logger.error("Failed UCI fallback download: %s", e)
        raise
