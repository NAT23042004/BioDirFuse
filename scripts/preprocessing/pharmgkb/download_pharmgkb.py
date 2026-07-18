import os
import zipfile

import requests
from loguru import logger


def download_pharmgkb(target_dir="data/pharmgkb/raw"):
    os.makedirs(target_dir, exist_ok=True)
    url = "https://api.pharmgkb.org/v1/download/file/data/relationships.zip"
    zip_path = os.path.join(target_dir, "relationships.zip")

    logger.info(f"Downloading PharmGKB relationships from {url}...")
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        with open(zip_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        logger.success("Download complete.")
    except Exception as e:
        # Raise (not return) so callers/set -e see the failure instead of silently
        # falling through to preprocessing on a stale relationships.tsv from a prior run.
        logger.error(f"Error during download: {e}")
        raise

    logger.info("Extracting relationships.tsv...")
    try:
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extract("relationships.tsv", target_dir)
        os.remove(zip_path)
        logger.success(f"PharmGKB raw data ready in {target_dir}")
    except Exception as e:
        logger.error(f"Error during extraction: {e}")
        raise


if __name__ == "__main__":
    download_pharmgkb()
