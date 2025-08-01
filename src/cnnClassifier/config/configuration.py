import os
from cnnClassifier.constants import *
from cnnClassifier.utils.common import read_yaml,create_directories
from cnnClassifier.entity.config_entity import (DataIngestionConfig,
                                                 PrepareBaseModelConfig,
                                                 TrainingConfig)
from pathlib import Path # Good, Path is imported

class ConfigurationManager:
    def __init__(
        self,
        config_filepath = CONFIG_FILE_PATH,
        params_filepath = PARAMS_FILE_PATH):

        self.config = read_yaml(config_filepath)
        self.params = read_yaml(params_filepath)

        create_directories([self.config.artifacts_root])

    def get_data_ingestion_config(self) -> DataIngestionConfig:
        config = self.config.data_ingestion

        create_directories([config.root_dir])

        data_ingestion_config = DataIngestionConfig(
            root_dir=config.root_dir,
            source_URL=config.source_URL,
            local_data_file=config.local_data_file,
            unzip_dir=config.unzip_dir,
            file_id=config.file_id
        )

        return data_ingestion_config

    def get_prepare_base_model_config(self) -> PrepareBaseModelConfig:
        config = self.config.prepare_base_model
        
        create_directories([config.root_dir])

        prepare_base_model_config = PrepareBaseModelConfig(
            root_dir=Path(config.root_dir),
            base_model_path=Path(config.base_model_path),
            updated_base_model_path=Path(config.updated_base_model_path),
            # These params are fine if they are truly defined in params.yaml
            params_image_size=self.params.IMAGE_SIZE,
            params_learning_rate=self.params.LEARNING_RATE,
            params_include_top=self.params.INCLUDE_TOP,
            params_weights=self.params.WEIGHTS,
            params_classes=self.params.CLASSES
        )

        return prepare_base_model_config

    def get_training_config(self) -> TrainingConfig:
        training_config_from_yaml = self.config.training # Get the 'training' section from config.yaml
        
        # This assumes your params.yaml also has these, but better to read from config.yaml's training section
        # if they are defined there, for consistency.
        # However, for params_image_size, params_classes, if they are meant to be global,
        # reading from self.params might be okay if they are duplicated.
        # For simplicity and to fix the current error, I will pull directly from config.training.
        
        # Ensure the training root directory exists
        create_directories([Path(training_config_from_yaml.root_dir)])

        # Determine data paths
        # This assumes your data structure is: unzip_dir/CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone/Normal, Tumor
        # and that config.yaml's training_data and validation_data point to the base folder.
        # If your config.yaml directly provides these, use them.
        # For example, if config.training.training_data is 'artifacts/data_ingestion/CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone/'
        # then you should use that directly.
        # Based on your last config.yaml snippet, you set them directly, so let's use that.

        training_config = TrainingConfig(
            root_dir=Path(training_config_from_yaml.root_dir),
            trained_model_path=Path(training_config_from_yaml.trained_model_path),
            updated_base_model_path=Path(self.config.prepare_base_model.updated_base_model_path), # Access from prepare_base_model section
            training_data=Path(training_config_from_yaml.training_data), # Use path from config.yaml
            validation_data=Path(training_config_from_yaml.validation_data), # <--- ADDED: Use path from config.yaml
            params_epochs=training_config_from_yaml.params_epochs, # <--- ADDED: Read from config.yaml
            params_batch_size=training_config_from_yaml.params_batch_size, # <--- ADDED: Read from config.yaml
            params_is_augmentation=training_config_from_yaml.params_is_augmentation, # <--- ADDED: Read from config.yaml
            params_image_size=training_config_from_yaml.params_image_size, # <--- ADDED: Read from config.yaml
            params_classes=training_config_from_yaml.params_classes, # <--- ADDED: Read from config.yaml
            params_learning_rate=training_config_from_yaml.params_learning_rate, # <--- ADDED: Read from config.yaml
            params_patience=training_config_from_yaml.params_patience, # <--- ADDED: Read from config.yaml
            params_freeze_till=training_config_from_yaml.params_freeze_till # <--- ADDED: Read from config.yaml
        )

        return training_config