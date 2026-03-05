# Model Summary

This is a Convolutional Neural Network (CNN) designed for **Sign Language Digit Recognition**. It classifies grayscale images (64x64 pixels) into 10 classes corresponding to digits 0-9. The model is built using TensorFlow/Keras and achieves digit classification through a series of convolutional blocks followed by dense layers.

**Key Characteristics:**
*   **Architecture:** Custom 6-layer CNN (3 blocks of double Conv2D layers).
*   **Input:** 64x64x1 Grayscale images.
*   **Output:** 10 classes (Softmax probability distribution).
*   **Framework:** TensorFlow / Keras.

## Usage

### Example Use
Here is a complete example showing how to load the model and make a prediction on a new image.

```python
import tensorflow as tf
import cv2
import numpy as np

def load_and_predict(model_path, image_path):
    # 1. Load the model
    try:
        model = tf.keras.models.load_model(model_path)
        print(f"Model loaded from {model_path}")
    except IOError:
        print("Model file not found. Ensure the path is correct.")
        return

    # 2. Load and Preprocess Image
    # Force loading as grayscale to match model input (64x64x1)
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    if img is None:
        print(f"Error: Could not load image from {image_path}")
        return

    # Resize to 64x64
    img_resized = cv2.resize(img, (64, 64))
    
    # Normalize pixel values to [0, 1]
    img_normalized = img_resized.astype('float32') / 255.0
    
    # Reshape to (Batch_Size, Height, Width, Channels) -> (1, 64, 64, 1)
    img_input = img_normalized.reshape(1, 64, 64, 1)
    
    # 3. Predict
    prediction_probs = model.predict(img_input)
    predicted_digit = np.argmax(prediction_probs)
    confidence = np.max(prediction_probs)
    
    print(f"Predicted Digit: {predicted_digit}")
    print(f"Confidence: {confidence:.2%}")
    
    return predicted_digit, confidence

# Usage Example
# download_model_path = 'models/sign_language_model.h5'
# test_image_path = 'path/to/your/hand_image.jpg'
# load_and_predict(download_model_path, test_image_path)
```

**Known Failures:**
*   The model expects specific lighting and framing (hand centered).
*   Performance may drop significantly on background clutter as the model was trained on dataset specific images (likely uniform background).

## System

*   **Standalone:** This is a standalone model.
*   **Input Requirements:** 64x64 grayscale images. Background should ideally be uniform. Hand should be centered.
*   **Downstream Dependencies:** Applications using this model need to map the integer output (0-9) to the corresponding digit action in their specific context.

## Implementation requirements

*   **Framework:** TensorFlow 2.x, Keras.
*   **Hardware:** Trained on standard CPU/GPU.
*   **Compute:** Inference is lightweight and can run on standard CPUs (Latencies < 50ms typical for this size).
*   **Energy:** Low energy consumption suitable for edge deployment if quantized (though this base model is standard float32).

# Model Characteristics

## Model initialization

The model was **trained from scratch**. It uses random initialization for weights.

## Model stats

*   **Model Size:** Approx. 10 MB.
*   **Parameters:** ~2.4 Million parameters.
*   **Layers:**
    *   3 x Conv Blocks (each has 2x Conv2D, BatchNormalization, MaxPooling, Dropout)
    *   2 x Dense Layers (with BatchNormalization and Dropout)
    *   1 x Output Layer (Softmax)
*   **Latency:** Real-time capable on standard hardware.

## Other details

*   **Pruned/Quantized:** No, this is the full float32 model.
*   **Privacy:** No specific differential privacy techniques applied. Standard training on public dataset.

# Data Overview

## Training data

The model was trained on the Sign Language Digits Dataset.
*   **Format:** The data is loaded from `.npy` files (`X.npy`, `Y.npy`).
*   **Preprocessing:** Images are resized to 64x64 pixels and pixel values are normalized to the range [0, 1] by dividing by 255.0.
*   **Augmentation (Training only):** Random adjustments were applied during training to improve robustness:
    *   Rotation: ±15 degrees
    *   Width/Height shift: 10%
    *   Zoom: 10%
    *   Shear: 10%

## Demographic groups
The dataset generally consists of hand gestures from various users, but specific demographic attributes (age, gender, ethnicity) of the signers are not explicitly labeled in the standard dataset files.

## Evaluation data

*   **Split Strategy:**
    *   Test Set: 15% (Stratified)
    *   Validation Set: ~15% (Stratified from remaining training data)
    *   Training Set: ~70%
*   **Differences:** Test data comes from the same distribution as training data (random split).

# Evaluation Results

## Summary

*   **Metric:** Multiclass Accuracy.
*   **Current Performance:** The model evaluation metrics suggest it provides baseline capabilities but may require further fine-tuning for high-precision tasks.
    *   *Note: Ensure to check the specific `metrics.json` generated after your latest training run for the exact accuracy numbers.*

## Subgroup evaluation results
No subgroup analysis was performed.

## Fairness
*   **Definition:** Equal accuracy across classes (0-9).
*   **Results:** Confusion matrices should be checked to ensure no specific digit is consistently misclassified (e.g., confusing '0' and 'O' or '1' and '7').

## Usage limitations

*   **Lighting:** Poor lighting conditions will severely impact accuracy.
*   **Occlusion:** Partial hand occlusion is not well handled.
*   **Scope:** Only recognizes digits 0-9. Does not recognize alphabet or continuous sign language.

## Ethics

*   **Considerations:** The model relies on camera input. Users should be aware their camera is being used.
*   **Biases:** If the training data lacks diversity in skin tones, the model may perform poorly for underrepresented groups.
