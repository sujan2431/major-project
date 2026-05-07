import os
from flask import Flask, request, render_template, jsonify
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from werkzeug.utils import secure_filename

app = Flask(__name__)

# Configure upload folder
UPLOAD_FOLDER = os.path.join('static', 'uploads')
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
MODEL_PATH = 'pneumonia_model.h5'

# Try to load the model, but don't fail starting if not available yet
try:
    if os.path.exists(MODEL_PATH):
        model = load_model(MODEL_PATH)
        print("Model loaded successfully.")
    else:
        model = None
        print("Warning: Model not found. Please run train_model.py first.")
except Exception as e:
    model = None
    print(f"Error loading model: {e}")

def predict_pneumonia(img_path):
    if model is None:
        return {"error": "Model not loaded. Please train the model first."}
    
    try:
        # Load and preprocess the image (224x224 required for MobileNetV2)
        img = image.load_img(img_path, target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0
        
        # Make prediction
        prediction = model.predict(img_array)
        confidence = float(prediction[0][0]) * 100
        
        # The model returns values near 1 for Normal and near 0 for Pneumonia
        if confidence > 50:
            result = "Normal"
            conf_val = round(confidence, 2)
        else:
            result = "Pneumonia Detected"
            conf_val = round(100 - confidence, 2)
            
        return {
            "result": result,
            "confidence": conf_val
        }
    except Exception as e:
        return {"error": str(e)}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def upload_predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
        
    if file:
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        
        # Run prediction
        prediction = predict_pneumonia(file_path)
        
        if "error" in prediction:
            return jsonify(prediction), 400
            
        return jsonify({
            "result": prediction["result"],
            "confidence": prediction["confidence"],
            "image_url": f"/{file_path.replace(os.sep, '/')}"
        })

if __name__ == '__main__':
    app.run(debug=True)
