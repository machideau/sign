"""
Prediction script for Sign Language Digit Recognition
"""

import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
import cv2
from PIL import Image
import os
import sys


def load_model(model_path='models/sign_language_model.h5'):
    """Load trained model"""
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        print("Please train the model first by running: python train.py")
        sys.exit(1)
    
    print(f"Loading model from {model_path}...")
    model = keras.models.load_model(model_path)
    return model


def preprocess_image(image_path):
    """Preprocess image for prediction"""
    # Load image
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    # Resize to 64x64
    img = cv2.resize(img, (64, 64))
    
    # Normalize
    img = img.astype('float32') / 255.0
    
    # Reshape for model input
    img = img.reshape(1, 64, 64, 1)
    
    return img


def predict_single_image(model, image_path, show_plot=True):
    """Predict digit from a single image"""
    # Preprocess
    img = preprocess_image(image_path)
    
    # Predict
    predictions = model.predict(img, verbose=0)[0]
    predicted_class = np.argmax(predictions)
    confidence = predictions[predicted_class]
    
    print(f"\nPrediction for: {image_path}")
    print(f"Predicted digit: {predicted_class}")
    print(f"Confidence: {confidence*100:.2f}%")
    
    # Show top 3 predictions
    top_3_idx = np.argsort(predictions)[-3:][::-1]
    print("\nTop 3 predictions:")
    for i, idx in enumerate(top_3_idx, 1):
        print(f"  {i}. Digit {idx}: {predictions[idx]*100:.2f}%")
    
    if show_plot:
        # Display image with prediction
        original_img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Show image
        axes[0].imshow(original_img, cmap='gray')
        axes[0].set_title(f'Input Image\nPredicted: {predicted_class} ({confidence*100:.1f}%)', 
                         fontsize=14, fontweight='bold')
        axes[0].axis('off')
        
        # Show confidence bar chart
        axes[1].barh(range(10), predictions, color='steelblue')
        axes[1].set_yticks(range(10))
        axes[1].set_yticklabels([f'Digit {i}' for i in range(10)])
        axes[1].set_xlabel('Confidence', fontsize=12)
        axes[1].set_title('Prediction Confidence', fontsize=14, fontweight='bold')
        axes[1].set_xlim([0, 1])
        axes[1].grid(axis='x', alpha=0.3)
        
        # Highlight predicted class
        axes[1].barh(predicted_class, predictions[predicted_class], color='coral')
        
        plt.tight_layout()
        plt.show()
    
    return predicted_class, confidence, predictions


def predict_from_dataset(model, num_samples=10):
    """Predict random samples from the dataset"""
    print("Loading dataset for testing...")
    X = np.load('data/X.npy')
    Y = np.load('data/Y.npy')
    
    # Normalize
    X = X.reshape(-1, 64, 64, 1).astype('float32') / 255.0
    y_true = np.argmax(Y, axis=1)
    
    # Select random samples
    indices = np.random.choice(len(X), num_samples, replace=False)
    
    # Predict
    predictions = model.predict(X[indices], verbose=0)
    y_pred = np.argmax(predictions, axis=1)
    
    # Display results
    cols = 5
    rows = (num_samples + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, 3*rows))
    axes = axes.flatten() if num_samples > 1 else [axes]
    
    for i, idx in enumerate(indices):
        ax = axes[i]
        img = X[idx].reshape(64, 64)
        true_label = y_true[idx]
        pred_label = y_pred[i]
        confidence = predictions[i][pred_label]
        
        ax.imshow(img, cmap='gray')
        
        # Color code: green if correct, red if wrong
        color = 'green' if true_label == pred_label else 'red'
        ax.set_title(f'True: {true_label} | Pred: {pred_label}\nConf: {confidence*100:.1f}%',
                    color=color, fontweight='bold')
        ax.axis('off')
    
    # Hide extra subplots
    for i in range(num_samples, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig('predictions_sample.png', dpi=150, bbox_inches='tight')
    print(f"\nPredictions visualization saved to predictions_sample.png")
    plt.show()
    
    # Calculate accuracy
    accuracy = np.mean(y_true[indices] == y_pred)
    print(f"\nAccuracy on {num_samples} samples: {accuracy*100:.2f}%")


if __name__ == "__main__":
    # Load model
    model = load_model()
    
    # Test on random samples from dataset
    print("\n" + "=" * 80)
    print("TESTING ON RANDOM SAMPLES FROM DATASET")
    print("=" * 80)
    predict_from_dataset(model, num_samples=20)
    
    # Example: predict a specific image if provided
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        print("\n" + "=" * 80)
        print("PREDICTING CUSTOM IMAGE")
        print("=" * 80)
        predict_single_image(model, image_path)
