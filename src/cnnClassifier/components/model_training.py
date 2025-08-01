import os
import urllib.request as request
from zipfile import ZipFile # This might not be needed in Training class
import tensorflow as tf
import time
from pathlib import Path
from cnnClassifier.entity.config_entity import TrainingConfig


class Training:
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.model = None # Initialize model to None for clarity


    def get_base_model(self):
        # Load the model from the path provided in config
        self.model = tf.keras.models.load_model(
            self.config.updated_base_model_path
        )
        # Assuming this model already has the correct classification head attached
        # (e.g., Dense(units=1, activation='sigmoid') for 2 classes)

        # Recompile the model here after loading it.
        # This is the fix for the "Unknown variable" error.
        # Ensure loss, metrics, and optimizer match your binary classification setup.

        # Determine the correct loss function based on your classes and output layer setup
        # From previous logs, you have 'Found 2 classes', so likely binary classification.
        # If your final Dense layer has units=1 and activation='sigmoid':
        loss_function = tf.keras.losses.BinaryCrossentropy()
        
        # If your final Dense layer has units=2 and activation='softmax':
        # loss_function = tf.keras.losses.CategoricalCrossentropy()

        # Create a NEW optimizer instance
        optimizer = tf.keras.optimizers.Adam(learning_rate=self.config.params_learning_rate)

        self.model.compile(
            optimizer=optimizer, # Use the new optimizer instance
            loss=loss_function,
            metrics=["accuracy"]
        )
        print(f"Model re-compiled with new optimizer instance and learning rate: {self.config.params_learning_rate}") # Using print for immediate feedback


    def train_valid_generator(self):

        datagenerator_kwargs = dict(
            rescale = 1./255,
            validation_split=0.20
        )

        dataflow_kwargs = dict(
            target_size=self.config.params_image_size[:-1],
            batch_size=self.config.params_batch_size,
            interpolation="bilinear",
            # Ensure class_mode is set for 2 classes here
            class_mode='binary' # <--- IMPORTANT: For 2 classes (Normal/Tumor) with units=1, sigmoid
        )

        valid_datagenerator = tf.keras.preprocessing.image.ImageDataGenerator(
            **datagenerator_kwargs
        )

        self.valid_generator = valid_datagenerator.flow_from_directory(
            directory=self.config.training_data, # This path should be artifacts/data_ingestion/CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone
            subset="validation",
            shuffle=False,
            **dataflow_kwargs
        )

        if self.config.params_is_augmentation:
            train_datagenerator = tf.keras.preprocessing.image.ImageDataGenerator(
                rotation_range=40,
                horizontal_flip=True,
                width_shift_range=0.2,
                height_shift_range=0.2,
                shear_range=0.2,
                zoom_range=0.2,
                **datagenerator_kwargs
            )
        else:
            train_datagenerator = valid_datagenerator # This is likely intended to be train_datagenerator = tf.keras.preprocessing.image.ImageDataGenerator(**datagenerator_kwargs) if no aug

        self.train_generator = train_datagenerator.flow_from_directory(
            directory=self.config.training_data, # This path should be artifacts/data_ingestion/CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone
            subset="training",
            shuffle=True,
            **dataflow_kwargs
        )

    
    @staticmethod
    def save_model(path: Path, model: tf.keras.Model):
        model.save(path)


    def train(self):
        # The model is loaded and re-compiled in get_base_model() before this
        # self.get_base_model() # This line should be called in stage_03_model_training pipeline main()
                                # Or if it is called, then the recompile logic should be there.
                                # Given your main.py structure, get_base_model is called in pipeline,
                                # and then train() is called. So, the recompile logic in get_base_model() is good.

        self.steps_per_epoch = self.train_generator.samples // self.train_generator.batch_size
        self.validation_steps = self.valid_generator.samples // self.valid_generator.batch_size

        # Define callbacks (assuming these are in your config or defined elsewhere)
        # Make sure self.config.params_epochs and self.config.trained_model_path are accessible
        # If you have early stopping or model checkpointing defined in your config entity
        # This is where you would instantiate them.
        callbacks = [
            tf.keras.callbacks.ModelCheckpoint(filepath=self.config.trained_model_path, save_best_only=True, monitor='val_loss'),
            # Add EarlyStopping if desired:
            # tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        ]

        # Fit the model
        self.model.fit(
            self.train_generator,
            epochs=self.config.params_epochs,
            steps_per_epoch=self.steps_per_epoch,
            validation_steps=self.validation_steps,
            validation_data=self.valid_generator,
            callbacks=callbacks # Pass callbacks here
        )

        self.save_model(
            path=self.config.trained_model_path, # This is the final save path for the trained model
            model=self.model
        )