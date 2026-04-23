from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import random
import tensorflow as tf

# ---------------------
# Flask setup
# ---------------------
app = Flask(__name__)
CORS(app)  # Allow React frontend to access backend

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ---------------------
# Load TensorFlow model safely
# ---------------------
MODEL_PATH = "model.h5"
try:
    # Use tf.keras (TensorFlow 2.x)
    from tensorflow.keras.models import load_model
    model = load_model(MODEL_PATH)
    print("Model loaded successfully!")
except Exception as e:
    print(f"Warning: Could not load model. Using dummy predictions. Error: {e}")
    model = None  # fallback for testing

# ---------------------
# Genre labels
# ---------------------
GENRES = ["Rock", "Pop", "Hip-Hop", "Jazz", "Classical"]

# ---------------------
# Predict endpoint
# ---------------------
@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    file_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(file_path)  # Save uploaded file

    # ---------------------
    # Dummy prediction if model is not loaded
    # ---------------------
    if model is None:
        predicted_genre = random.choice(GENRES)
    else:
        # TODO: Replace with real feature extraction and prediction
        # Example:
        # features = extract_features(file_path)
        # predicted_index = np.argmax(model.predict(features))
        # predicted_genre = GENRES[predicted_index]
        predicted_genre = random.choice(GENRES)  # placeholder

    return jsonify({"genre": predicted_genre})


# ---------------------
# Run Flask
# ---------------------
if __name__ == "__main__":
    app.run(debug=True)
