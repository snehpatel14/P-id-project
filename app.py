import os
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import pickle
import numpy as np
from flask import Flask, request, render_template, jsonify, send_from_directory
import base64
import io

app = Flask(__name__)

# Load model and metadata
def load_model():
    """Load the trained MobileNetV2 model and metadata"""
    # Load metadata
    with open('model_metadata.pkl', 'rb') as f:
        metadata = pickle.load(f)
    
    # Create model
    model = models.mobilenet_v2(pretrained=False)
    model.classifier[1] = nn.Linear(model.last_channel, len(metadata['classes']))
    
    # Load trained weights
    model.load_state_dict(torch.load('mobilenetv2_pid_model.pth', map_location='cpu'))
    model.eval()
    
    return model, metadata

# Initialize model and metadata
try:
    model, metadata = load_model()
    classes = metadata['classes']
    class_to_idx = metadata['class_to_idx']
    
    # Define preprocessing
    preprocess = transforms.Compose([
        transforms.Resize(metadata['input_size']),
        transforms.ToTensor(),
        transforms.Normalize(mean=metadata['normalize_mean'], 
                           std=metadata['normalize_std'])
    ])
    
    print("Model loaded successfully!")
    print(f"Classes: {classes}")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    metadata = None
    classes = []

def predict_image(image):
    """Predict the class of an uploaded image"""
    if model is None:
        return None, "Model not loaded"
    
    try:
        # Preprocess image
        input_tensor = preprocess(image)
        input_batch = input_tensor.unsqueeze(0)  # Create a mini-batch
        
        # Make prediction
        with torch.no_grad():
            output = model(input_batch)
        
        # Get probabilities
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        top_prob, top_cat_id = torch.topk(probabilities, 1)
        
        predicted_class = classes[top_cat_id[0]]
        confidence = top_prob[0].item() * 100
        
        # Get all class probabilities
        all_probs = {}
        for i, class_name in enumerate(classes):
            all_probs[class_name] = probabilities[i].item() * 100
        
        return predicted_class, confidence, all_probs
        
    except Exception as e:
        return None, f"Prediction error: {str(e)}"

@app.route('/')
def home():
    """Render the home page"""
    return render_template('index.html', classes=classes)

@app.route('/predict', methods=['POST'])
def predict():
    """Handle image upload and prediction"""
    if model is None:
        return jsonify({'error': 'Model not available'}), 500
    
    try:
        # Check if image was uploaded
        if 'image' not in request.files:
            return jsonify({'error': 'No image uploaded'}), 400
        
        file = request.files['image']
        
        if file.filename == '':
            return jsonify({'error': 'No image selected'}), 400
        
        # Read and process image
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        # Make prediction
        predicted_class, confidence, all_probs = predict_image(image)
        
        if predicted_class is None:
            return jsonify({'error': confidence}), 500
        
        # Convert image to base64 for display
        buffered = io.BytesIO()
        image.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode()
        
        # Return results
        return jsonify({
            'predicted_class': predicted_class,
            'confidence': round(confidence, 2),
            'all_probabilities': {k: round(v, 2) for k, v in all_probs.items()},
            'image_data': img_str
        })
        
    except Exception as e:
        return jsonify({'error': f'Processing error: {str(e)}'}), 500

@app.route('/predict_base64', methods=['POST'])
def predict_base64():
    """Handle base64 encoded image prediction"""
    if model is None:
        return jsonify({'error': 'Model not available'}), 500
    
    try:
        data = request.get_json()
        
        if 'image' not in data:
            return jsonify({'error': 'No image data provided'}), 400
        
        # Decode base64 image
        image_data = base64.b64decode(data['image'])
        image = Image.open(io.BytesIO(image_data)).convert('RGB')
        
        # Make prediction
        predicted_class, confidence, all_probs = predict_image(image)
        
        if predicted_class is None:
            return jsonify({'error': confidence}), 500
        
        # Return results
        return jsonify({
            'predicted_class': predicted_class,
            'confidence': round(confidence, 2),
            'all_probabilities': {k: round(v, 2) for k, v in all_probs.items()}
        })
        
    except Exception as e:
        return jsonify({'error': f'Processing error: {str(e)}'}), 500

@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy' if model is not None else 'unhealthy',
        'model_loaded': model is not None,
        'classes': classes
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
