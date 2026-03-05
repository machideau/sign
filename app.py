from flask import Flask, render_template, request, jsonify
import numpy as np
import cv2
import torch
import os
import base64
from io import BytesIO
from PIL import Image
from models.slowfast_lsf import SlowFastLSF
from video_preprocessing import process_frame_buffer

app = Flask(__name__)

# Global model variable
model = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
sign_to_index = {}
index_to_sign = {}

def load_advanced_model():
    """Load the trained SlowFast model"""
    global model, sign_to_index, index_to_sign
    model_path = 'models/slowfast_lsf_best.pth'
    metadata_path = 'data/lsfb_isol/metadata/sign_to_index.csv'
    
    if not os.path.exists(model_path):
        print("Warning: Advanced model not found. Using dummy model for UI development.")
        # Load labels if available
        if os.path.exists(metadata_path):
            import pandas as pd
            df = pd.read_csv(metadata_path)
            sign_to_index = dict(zip(df['sign'], df['class']))
            index_to_sign = {v: k for k, v in sign_to_index.items()}
        else:
            index_to_sign = {i: f"Sign_{i}" for i in range(100)}
            
        model = SlowFastLSF(num_classes=len(index_to_sign)).to(device)
        return model

    # Load metadata
    import pandas as pd
    df = pd.read_csv(metadata_path)
    sign_to_index = dict(zip(df['sign'], df['class']))
    index_to_sign = {v: k for k, v in sign_to_index.items()}
    
    model = SlowFastLSF(num_classes=len(index_to_sign)).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print("Advanced model loaded successfully!")
    return model

@app.route('/')
def index():
    """Render main page"""
    return render_template('index.html')

@app.route('/predict_video', methods=['POST'])
def predict_video():
    """Handle real-time video buffer prediction"""
    if model is None:
        return jsonify({'error': 'Model not loaded.'}), 500
    
    try:
        # Expecting a list of base64 images
        data = request.json
        if 'frames' not in data:
            return jsonify({'error': 'No frames provided'}), 400
        
        frames_data = data['frames']
        frames = []
        for img_data in frames_data:
            img_bytes = base64.b64decode(img_data.split(',')[1])
            img = Image.open(BytesIO(img_bytes))
            frames.append(np.array(img))
        
        # Preprocess buffer (expects 32 frames)
        # Returns (C, T, H, W)
        video_tensor = process_frame_buffer(frames, num_frames=32)
        video_tensor = video_tensor.unsqueeze(0).to(device) # Add batch dimension
        
        # Predict
        with torch.no_grad():
            outputs = model(video_tensor)
            probabilities = torch.softmax(outputs, dim=1)[0]
            confidence, predicted_idx = torch.max(probabilities, dim=0)
            
        predicted_sign = index_to_sign.get(int(predicted_idx), "Unknown")
        
        return jsonify({
            'predicted_sign': predicted_sign,
            'confidence': float(confidence),
            'status': 'success'
        })
        
    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'ok',
        'model_loaded': model is not None,
        'num_classes': len(index_to_sign)
    })

if __name__ == '__main__':
    print("=" * 80)
    print("LSF REAL-TIME WORD RECOGNITION - WEB APP")
    print("=" * 80)
    
    # Load model
    load_advanced_model()
    
    print("\nStarting Flask server...")
    print("Open your browser and go to: http://localhost:5000")
    print("=" * 80)
    
    app.run(debug=True, host='0.0.0.0', port=5000)

