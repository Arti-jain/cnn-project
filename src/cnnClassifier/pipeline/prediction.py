import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import os

class PredictionPipeline:
    def __init__(self):
        # Load the model only once when the pipeline is initialized
        self.model = load_model(os.path.join("artifacts", "training", "model.h5"))

    def predict(self, filename):
        """
        Performs a prediction on the given image file.
        
        Args:
            filename (str): The path to the image file.
            
        Returns:
            list: A list containing a dictionary with the prediction result.
        """
        test_image = image.load_img(filename, target_size=(224, 224))
        test_image = image.img_to_array(test_image)
        test_image = np.expand_dims(test_image, axis=0)

        # Get the prediction result for binary classification
        prediction_value = self.model.predict(test_image)[0][0]

        # Use a threshold to determine the class
        if prediction_value > 0.5:
            prediction = 'Tumor'
        else:
            prediction = 'Normal'
            
        return [{"image": prediction}]
