/**
 * Real-time video capture and buffering for LSF recognition.
 */

class VideoCapture {
    constructor(videoElementId, canvasElementId, predictionCallback) {
        this.video = document.getElementById(videoElementId);
        this.canvas = document.getElementById(canvasElementId);
        this.ctx = this.canvas.getContext('2d');
        this.callback = predictionCallback;

        this.frameBuffer = [];
        this.maxBufferSize = 32;
        this.predictionInterval = 8; // Predict every 8 frames
        this.frameCount = 0;

        this.isCapturing = false;
        this.captureInterval = null;
    }

    async start() {
        try {
            const stream = await navigator.mediaDevices.getUserMedia({
                video: { width: 640, height: 480, frameRate: 30 }
            });
            this.video.srcObject = stream;
            this.isCapturing = true;

            // Start the capture loop at ~30 FPS
            this.captureInterval = setInterval(() => this.captureFrame(), 1000 / 30);
            console.log("Webcam capture started.");
        } catch (err) {
            console.error("Error accessing webcam: ", err);
            alert("Could not access webcam. Please ensure you have given permission.");
        }
    }

    stop() {
        this.isCapturing = false;
        if (this.captureInterval) {
            clearInterval(this.captureInterval);
        }
        if (this.video.srcObject) {
            this.video.srcObject.getTracks().forEach(track => track.stop());
        }
        console.log("Webcam capture stopped.");
    }

    captureFrame() {
        if (!this.isCapturing) return;

        // Draw video frame to hidden canvas
        this.ctx.drawImage(this.video, 0, 0, this.canvas.width, this.canvas.height);

        // Get base64 data
        const dataUrl = this.canvas.toDataURL('image/jpeg', 0.8);

        // Add to buffer
        this.frameBuffer.push(dataUrl);
        if (this.frameBuffer.length > this.maxBufferSize) {
            this.frameBuffer.shift(); // Remove oldest frame
        }

        this.frameCount++;

        // Trigger prediction every interval
        if (this.frameCount >= this.predictionInterval && this.frameBuffer.length === this.maxBufferSize) {
            this.frameCount = 0;
            this.sendBuffer();
        }
    }

    async sendBuffer() {
        const bufferToSend = [...this.frameBuffer];

        try {
            const response = await fetch('/predict_video', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ frames: bufferToSend })
            });

            const result = await response.json();
            if (result.status === 'success') {
                this.callback(result);
            }
        } catch (err) {
            console.error("Error sending buffer to server: ", err);
        }
    }
}
