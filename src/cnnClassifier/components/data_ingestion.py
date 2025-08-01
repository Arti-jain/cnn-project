import os
import zipfile
import gdown
import shutil # Import shutil for moving and removing directories
# Add this import at the top of data_ingestion.py, with other imports
from pathlib import Path
from cnnClassifier import logger
from cnnClassifier.utils.common import get_size
from cnnClassifier.entity.config_entity import (DataIngestionConfig)


class DataIngestion:
    def __init__(self, config: DataIngestionConfig):
        self.config = config

    def download_file(self)-> str:
        '''
        Fetch data from the url
        '''

        try:
            dataset_url = self.config.source_URL
            zip_download_dir = self.config.local_data_file # This is the path to the downloaded data.zip
            os.makedirs(os.path.dirname(zip_download_dir), exist_ok=True) # Ensure parent dir for data.zip exists
            logger.info(f"Downloading data from {dataset_url} into file {zip_download_dir}")

            file_id = dataset_url.split("/")[-2]
            prefix = 'https://drive.google.com/uc?/export=download&id='
            
            # Check if file already exists and is not empty to avoid re-downloading
            if not os.path.exists(zip_download_dir) or os.path.getsize(zip_download_dir) == 0:
                gdown.download(prefix+file_id,zip_download_dir)
                logger.info(f"Downloaded data from {dataset_url} into file {zip_download_dir}")
            else:
                logger.info(f"File {zip_download_dir} already exists and is not empty. Skipping download.")

        except Exception as e:
            logger.error(f"Error during file download: {e}")
            raise e
        
    def extract_zip_file(self):
        """
        Extracts the zip file into the data directory and fixes nested folder structure.
        """
        zip_file_path = self.config.local_data_file # Path to the downloaded zip file
        unzip_destination_dir = self.config.unzip_dir # e.g., artifacts/data_ingestion

        os.makedirs(unzip_destination_dir, exist_ok=True)
        
        logger.info(f"Extracting {zip_file_path} to {unzip_destination_dir}")
        with zipfile.ZipFile(zip_file_path, 'r') as zip_ref:
            zip_ref.extractall(unzip_destination_dir)
        logger.info(f"Extraction complete for {zip_file_path}")

        # --- NEW LOGIC TO HANDLE NESTED FOLDERS ---
        # The expected direct parent for 'Normal' and 'Tumor'
        # This is typically artifacts/data_ingestion/CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone
        correct_base_data_path = os.path.join(unzip_destination_dir, "CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone")

        # The path where the 'Normal' and 'Tumor' folders are currently located
        # This is artifacts/data_ingestion/CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone/CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone
        nested_data_source_path = os.path.join(correct_base_data_path, "CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone")

        if os.path.isdir(nested_data_source_path) and not os.path.samefile(nested_data_source_path, correct_base_data_path):
            logger.info(f"Detected nested data structure. Moving contents from {nested_data_source_path} to {correct_base_data_path}.")

            # Ensure the target directory for moving exists
            os.makedirs(correct_base_data_path, exist_ok=True)

            # Iterate through items in the nested folder and move them
            for item_name in os.listdir(nested_data_source_path):
                source_item_path = os.path.join(nested_data_source_path, item_name)
                destination_item_path = os.path.join(correct_base_data_path, item_name)
                
                # Check if item_name is one of the class folders we care about
                # This check is important to only move what's intended (e.g., Normal, Tumor)
                if item_name in ['Normal', 'Tumor', 'Cyst', 'Stone']: # Add other class names if applicable
                    if os.path.exists(destination_item_path):
                        # If destination already has a folder of that name, remove it first
                        # (This is important if previous partial runs left empty folders)
                        if os.path.isdir(destination_item_path):
                            shutil.rmtree(destination_item_path)
                        else:
                            os.remove(destination_item_path)
                            
                    shutil.move(source_item_path, correct_base_data_path)
                    logger.info(f"Moved {item_name} from nested path to {correct_base_data_path}")
                else:
                    logger.info(f"Skipping move for {item_name} as it's not a recognized class folder.")

            # Clean up the now-empty nested folder
            if os.path.exists(nested_data_source_path):
                logger.info(f"Removing empty nested folder: {nested_data_source_path}")
                shutil.rmtree(nested_data_source_path)
            else:
                logger.info(f"Nested folder {nested_data_source_path} not found or already removed.")
        else:
            logger.info(f"No nested structure detected or already corrected for {correct_base_data_path}. Assuming correct data structure.")

        # --- END NEW LOGIC ---

        logger.info(f"Data extraction and structure correction complete. Data available at: {correct_base_data_path}")
        logger.info(f"Size of data: {get_size(Path(correct_base_data_path))}")