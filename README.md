# ECG Arrhythmia Detection with Attention (PyTorch)

This project demonstrates ECG heartbeat classification using a 1D-CNN + BiLSTM + Attention mechanism in PyTorch.

## 🧠 Model Architecture
- 1D Convolutional layers for feature extraction
- Bidirectional LSTM for temporal modeling
- Custom Attention layer
- Fully connected classification layer

## 🚀 Usage
```bash
pip install -r requirements.txt
python src/ecg_attention_model.py
```

## 📊 Dataset
MIT-BIH Arrhythmia Dataset (can be downloaded via `wfdb` library)

## 📈 Results
- Training and evaluation on ECG signals
- Attention visualization highlights important segments of the ECG

## 📜 License
MIT
