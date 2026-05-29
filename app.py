import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from flask import Flask, request, jsonify
from skimage.restoration import denoise_wavelet

# ===================== Settings =====================
IMG_SIZE = 224
MODEL_PATH = "cnn_lstm_ms_detection.pth"
device = torch.device("cpu")  # Render uses CPU

# ===================== Model =====================
class CNN_LSTM_Model(nn.Module):
    def __init__(self, img_size=224):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.flatten = nn.Flatten()

        with torch.no_grad():
            dummy = torch.zeros(1, 1, img_size, img_size)
            feat = self.cnn(dummy)
            flat_dim = feat.numel()

        self.lstm = nn.LSTM(
            input_size=flat_dim,
            hidden_size=256,
            num_layers=1,
            batch_first=True
        )

        self.fc = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        batch, seq, c, h, w = x.size()
        feats = []
        for i in range(seq):
            out = self.cnn(x[:, i, :, :, :])
            out = self.flatten(out)
            feats.append(out)
        feats = torch.stack(feats, dim=1)
        lstm_out, _ = self.lstm(feats)
        last = lstm_out[:, -1, :]
        out = self.fc(last)
        return out

# ===================== Load Model =====================
model = CNN_LSTM_Model(img_size=IMG_SIZE).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()
print("✅ Model loaded")

# ===================== Preprocessing =====================
def preprocess_pro_mri_from_array(img_rgb):
    if img_rgb is None:
        return None

    img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    img = cv2.resize(img_gray, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)

    img_float = img.astype(np.float32) / 255.0

    img_denoised = denoise_wavelet(
        img_float,
        method='BayesShrink',
        mode='soft',
        rescale_sigma=True
    )

    img_8bit = np.clip(img_denoised * 255.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    img_enhanced = clahe.apply(img_8bit)

    blurred = cv2.GaussianBlur(img_enhanced, (0, 0), 2.0)
    img_final_u8 = cv2.addWeighted(img_enhanced, 1.35, blurred, -0.35, 0)

    img_final_float = img_final_u8.astype(np.float32) / 255.0

    return img_final_float

# ===================== Flask =====================
app = Flask(__name__)

@app.route('/predict', methods=['POST'])
def predict_api():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    file = request.files['image']
    file_bytes = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if img is None:
        return jsonify({'error': 'Invalid image'}), 400

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    processed_float = preprocess_pro_mri_from_array(img_rgb)

    if processed_float is None:
        return jsonify({'error': 'Preprocessing failed'}), 500

    x = torch.from_numpy(processed_float)\
        .unsqueeze(0)\
        .unsqueeze(0)\
        .unsqueeze(0)\
        .to(device)

    with torch.no_grad():
        prob = model(x).item()

    label = "MS" if prob >= 0.5 else "Healthy"

    return jsonify({
        "Prediction": label,
        "MS Probability": float(prob),
        "Healthy Probability": float(1 - prob)
    })

@app.route('/', methods=['GET'])
def index():
    return jsonify({'status': 'MS Detection API is running ✅'})

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
