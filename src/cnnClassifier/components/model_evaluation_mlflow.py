import os
import tensorflow as tf
from pathlib import Path
import mlflow
import mlflow.keras
from urllib.parse import urlparse
import shutil
import json

# Import custom modules
from cnnClassifier.config.configuration import ConfigurationManager
from cnnClassifier.entity.config_entity import EvaluationConfig
from cnnClassifier.constants import PARAMS_FILE_PATH

class Evaluation:
    def __init__(self, config: EvaluationConfig):
        """
        Initializes the Evaluation class with the provided configuration.

        Args:
            config (EvaluationConfig): The configuration object for evaluation.
        """
        self.config = config

    def _valid_generator(self):
        """
        Creates and returns a data generator for validation data.
        """
        datagenerator_kwargs = dict(
            rescale = 1./255,
            validation_split=0.30
        )

        dataflow_kwargs = dict(
            target_size=self.config.params_image_size[:-1],
            batch_size=self.config.params_batch_size,
            interpolation="bilinear"
        )

        valid_datagenerator = tf.keras.preprocessing.image.ImageDataGenerator(
            **datagenerator_kwargs
        )

        self.valid_generator = valid_datagenerator.flow_from_directory(
            directory=self.config.training_data,
            subset="validation",
            shuffle=False,
            class_mode="binary",
            **dataflow_kwargs
        )

    @staticmethod
    def load_model(path: Path) -> tf.keras.Model:
        """
        Loads a pre-trained Keras model from a given path.
        
        Args:
            path (Path): The path to the model file.
        
        Returns:
            tf.keras.Model: The loaded Keras model.
        """
        return tf.keras.models.load_model(path)
    
    def evaluation(self):
        """
        Performs the model evaluation and saves the scores.
        """
        self._valid_generator()
        self.model = self.load_model(self.config.path_of_model)
        self.score = self.model.evaluate(self.valid_generator)
        self.save_score()

    def save_score(self):
        """
        Saves the evaluation scores to a JSON file.
        """
        # Create the directory if it doesn't exist
        evaluation_dir = os.path.join(self.config.path_of_model.parent.parent, "evaluation")
        os.makedirs(evaluation_dir, exist_ok=True)
        
        scores = {"loss": self.score[0], "accuracy": self.score[1]}
        with open(os.path.join(evaluation_dir, "scores.json"), "w") as f:
            json.dump(scores, f, indent=4)
            
    def log_into_mlflow(self):
        """
        Logs evaluation metrics and model to MLflow.
        """
        mlflow.set_tracking_uri(self.config.mlflow_uri)
        mlflow.set_experiment("Kidney_Disease_Classification")

        with mlflow.start_run():
            mlflow.log_params(self.config.all_params)
            mlflow.log_metrics(
                {"loss": self.score[0], "accuracy": self.score[1]}
            )
            
            # --- CORRECTED CODE BLOCK ---
            # Create a temporary directory to save the model artifact
            model_dir = "temp_model_artifact"
            if not os.path.exists(model_dir):
                os.makedirs(model_dir)

            # Save the Keras model with a .h5 extension inside the new directory.
            # This is the crucial fix to prevent the ValueError.
            model_path = os.path.join(model_dir, "vgg16_model.h5")
            self.model.save(model_path)

            # Log the entire directory as a single artifact
            mlflow.log_artifacts(model_dir, "vgg16_model")
            
            # Clean up the temporary directory
            shutil.rmtree(model_dir)
            
            print("Model logged to MLflow as an artifact.")
            # --- END OF CORRECTED CODE BLOCK ---

