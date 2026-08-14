# TASK 1 — Image Classification Project

## Objective
Develop an AI model for image classification using the free CIFAR-10 dataset.

## Technologies
- Python
- TensorFlow / Keras
- NumPy
- Pillow
- Streamlit
- CNN (Convolutional Neural Network)

## Project files
- `train.py` — downloads CIFAR-10, builds and trains the CNN, and saves the model.
- `predict.py` — predicts a class for a local image.
- `app.py` — Streamlit web interface for image upload and prediction.
- `requirements.txt` — Python dependencies.
- `models/` — generated model files after training.

## Run locally

### 1. Create virtual environment
```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

### 2. Install packages
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Train the model
```bash
python train.py
```

This downloads CIFAR-10 automatically and saves:
- `models/cifar10_cnn.keras`
- `models/class_names.json`

### 4. Run the web application
```bash
streamlit run app.py
```

### 5. Optional command-line prediction
```bash
python predict.py path/to/image.jpg
```

## Dataset
CIFAR-10 contains 60,000 32×32 color images in 10 classes:
airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.

## GitHub upload
Do not upload the generated `.keras` model if the repository becomes too large. You can train the model after cloning the repository. If you do upload it, use Git LFS for large model files.
