import os
import uuid  # Import the uuid library for unique filenames
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS, cross_origin
from cnnClassifier.utils.common import decodeImage
from cnnClassifier.pipeline.prediction import PredictionPipeline

os.putenv('LANG', 'en_US.UTF-8')
os.putenv('LC_ALL', 'en_US.UTF-8')

app = Flask(__name__)
CORS(app)

# Initialize the prediction pipeline instance once when the app starts.
# The model will be loaded at this point, which is efficient.
# We no longer need the ClientApp class.
# The PredictionPipeline class must be updated to load the model in __init__
# and accept the filename in the predict() method.
try:
    classifier = PredictionPipeline()
except Exception as e:
    print(f"Error initializing PredictionPipeline: {e}")
    classifier = None

@app.route("/", methods=['GET'])
@cross_origin()
def home():
    """Renders the main index page."""
    return render_template('index.html')

@app.route("/train", methods=['GET', 'POST'])
@cross_origin()
def trainRoute():
    """Triggers the DVC reproduction of the training pipeline."""
    # Running 'dvc repro' is a more robust way to trigger the entire pipeline
    os.system("dvc repro")
    return "Training done successfully!"

@app.route("/predict", methods=['POST'])
@cross_origin()
def predictRoute():
    """Handles image prediction requests."""
    if not classifier:
        return jsonify({"error": "Model not loaded. Check server logs."}), 500

    try:
        # Get the image data from the request
        image_b64 = request.json.get('image')
        if not image_b64:
            return jsonify({"error": "No image data provided."}), 400

        # Generate a unique filename for each prediction request
        unique_filename = f"inputImage_{uuid.uuid4().hex}.jpg"
        
        # Decode and save the image with the unique filename
        image_path = os.path.join("temp_images", unique_filename)
        os.makedirs("temp_images", exist_ok=True)
        decodeImage(image_b64, image_path)

        # Pass the unique filename to the prediction method
        result = classifier.predict(image_path)
        
        # Clean up the temporary file
        os.remove(image_path)

        return jsonify(result)
    except Exception as e:
        # Catch any errors during prediction and return a helpful message
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    # Create the temporary directory if it doesn't exist
    if not os.path.exists("temp_images"):
        os.makedirs("temp_images")
    app.run(host='0.0.0.0', port=8080)
