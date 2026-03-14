"""Fetch Property Price Register data from official source."""

import requests
import zipfile
import io
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PPR_URL = "https://www.propertypriceregister.ie/website/npsra/ppr/npsra-ppr.nsf/Downloads/PPR-ALL.zip/$FILE/PPR-ALL.zip"
DATA_DIR = Path(__file__).parent.parent / "data"


def fetch_ppr_data(output_dir: Path = DATA_DIR) -> Path:
    """
    Download and extract PPR data from the official source.
    
    Args:
        output_dir: Directory to save the extracted CSV
        
    Returns:
        Path to the extracted CSV file
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Downloading PPR data from {PPR_URL}")
    
    response = requests.get(PPR_URL, timeout=120)
    response.raise_for_status()
    
    logger.info(f"Downloaded {len(response.content) / 1024 / 1024:.1f} MB")
    
    # Extract ZIP contents
    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        # Find the CSV file in the archive
        csv_files = [f for f in zf.namelist() if f.endswith('.csv')]
        if not csv_files:
            raise ValueError("No CSV file found in the ZIP archive")
        
        csv_name = csv_files[0]
        logger.info(f"Extracting {csv_name}")
        
        # Extract to output directory
        zf.extract(csv_name, output_dir)
        
        extracted_path = output_dir / csv_name
        
        # Rename to standard name if needed
        output_path = output_dir / "PPR-ALL.csv"
        if extracted_path != output_path:
            if output_path.exists():
                output_path.unlink()
            extracted_path.rename(output_path)
    
    logger.info(f"PPR data saved to {output_path}")
    return output_path


if __name__ == "__main__":
    fetch_ppr_data()

