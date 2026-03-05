// DOM Elements
const fileInput = document.getElementById('fileInput');
const uploadArea = document.getElementById('uploadArea');
const uploadBtn = document.getElementById('uploadBtn');
const preview = document.getElementById('preview');
const webcam = document.getElementById('webcam');
const canvas = document.getElementById('canvas');
const startWebcamBtn = document.getElementById('startWebcam');
const captureBtn = document.getElementById('captureBtn');
const resultsSection = document.getElementById('results');

let stream = null;
let currentImage = null;

// File Upload Handlers
uploadArea.addEventListener('click', () => fileInput.click());

fileInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) {
        handleFileUpload(file);
    }
});

// Drag and Drop
uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.classList.add('dragover');
});

uploadArea.addEventListener('dragleave', () => {
    uploadArea.classList.remove('dragover');
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.classList.remove('dragover');

    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) {
        handleFileUpload(file);
    }
});

function handleFileUpload(file) {
    const reader = new FileReader();
    reader.onload = (e) => {
        preview.src = e.target.result;
        preview.style.display = 'block';
        uploadArea.querySelector('.upload-placeholder').style.display = 'none';
        uploadBtn.disabled = false;
        currentImage = file;
    };
    reader.readAsDataURL(file);
}

uploadBtn.addEventListener('click', async () => {
    if (!currentImage) return;

    const formData = new FormData();
    formData.append('file', currentImage);

    uploadBtn.disabled = true;
    uploadBtn.textContent = 'Predicting...';

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (data.error) {
            alert('Error: ' + data.error);
        } else {
            displayResults(data);
        }
    } catch (error) {
        alert('Error: ' + error.message);
    } finally {
        uploadBtn.disabled = false;
        uploadBtn.textContent = 'Predict';
    }
});

// Webcam Handlers
startWebcamBtn.addEventListener('click', async () => {
    if (stream) {
        // Stop webcam
        stream.getTracks().forEach(track => track.stop());
        stream = null;
        webcam.srcObject = null;
        startWebcamBtn.textContent = 'Start Webcam';
        captureBtn.disabled = true;
    } else {
        // Start webcam
        try {
            stream = await navigator.mediaDevices.getUserMedia({
                video: { facingMode: 'user' }
            });
            webcam.srcObject = stream;
            startWebcamBtn.textContent = 'Stop Webcam';
            captureBtn.disabled = false;
        } catch (error) {
            alert('Error accessing webcam: ' + error.message);
        }
    }
});

captureBtn.addEventListener('click', async () => {
    // Capture image from webcam
    canvas.width = webcam.videoWidth;
    canvas.height = webcam.videoHeight;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(webcam, 0, 0);

    const imageData = canvas.toDataURL('image/jpeg');

    captureBtn.disabled = true;
    captureBtn.textContent = 'Predicting...';

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ image: imageData })
        });

        const data = await response.json();

        if (data.error) {
            alert('Error: ' + data.error);
        } else {
            displayResults(data);
        }
    } catch (error) {
        alert('Error: ' + error.message);
    } finally {
        captureBtn.disabled = false;
        captureBtn.textContent = 'Capture & Predict';
    }
});

// Display Results
function displayResults(data) {
    const { predicted_digit, confidence, all_predictions } = data;

    // Show results section
    resultsSection.style.display = 'block';

    // Update predicted digit and confidence
    document.getElementById('predictedDigit').textContent = predicted_digit;
    document.getElementById('confidence').textContent = (confidence * 100).toFixed(1) + '%';

    // Create confidence chart
    const chartContainer = document.getElementById('chartContainer');
    chartContainer.innerHTML = '';

    // Sort predictions by digit (0-9)
    const sortedPredictions = Object.entries(all_predictions)
        .sort((a, b) => parseInt(a[0]) - parseInt(b[0]));

    sortedPredictions.forEach(([digit, conf]) => {
        const barDiv = document.createElement('div');
        barDiv.className = 'chart-bar';

        const isMax = parseInt(digit) === predicted_digit;

        barDiv.innerHTML = `
            <div class="chart-label">Digit ${digit}</div>
            <div class="chart-bar-container">
                <div class="chart-bar-fill" style="width: ${conf * 100}%; ${isMax ? 'background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);' : ''}">
                    <span class="chart-value">${(conf * 100).toFixed(1)}%</span>
                </div>
            </div>
        `;

        chartContainer.appendChild(barDiv);
    });

    // Scroll to results
    resultsSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}
