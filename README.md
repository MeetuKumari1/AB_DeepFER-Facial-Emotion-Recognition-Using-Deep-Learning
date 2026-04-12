# DeepFER: Facial Emotion Recognition Using Deep Learning

## Introduction

**DeepFER** is a project for recognizing emotions from facial expressions with deep learning. This repository centers on a Jupyter notebook that trains a convolutional model (transfer learning on **ResNet50V2**) to classify faces into **seven** emotions: angry, disgust, fear, happy, neutral, sad, and surprise.

## Key features

- Transfer learning with **ResNet50V2** (ImageNet weights) and custom classification head
- **ImageDataGenerator**-based augmentation and rescaling for training
- Training with **Adam**, **categorical cross-entropy**, and callbacks (**ModelCheckpoint**, **EarlyStopping**, **ReduceLROnPlateau**)
- Notebook workflows for **model training**, **evaluation**, and **application-style** use (e.g. webcam or static images, as implemented in the notebook cells)

## Repository contents

| Path | Description |
|------|-------------|
| `DeepFER__Facial_Emotion_Recognition_Using_Deep_Learning.ipynb` | Main notebook: data prep, training, evaluation, and inference-related code |
| `images/` | Expected location for extracted dataset (e.g. `images/train`, `images/test`) after you unzip your archive |
| `Face Emotion Recognition Dataset (1).zip` | Example bundled dataset archive (filename may vary on your machine) |
| `README.md` | This file |

There is **no** separate `app.py` or `app/` folder in this repository snapshot; run everything from the notebook above.

## Quick start

1. Use **Python 3.10+** (or the version you use for TensorFlow on your OS).
2. Install dependencies, for example:

   ```bash
   pip install tensorflow opencv-python numpy pandas matplotlib seaborn scikit-learn scipy
   ```

3. Unzip your dataset so that folders match what the notebook expects, typically:

   - `images/train/<emotion_class>/...`
   - `images/test/<emotion_class>/...`

4. Open `DeepFER__Facial_Emotion_Recognition_Using_Deep_Learning.ipynb` and run the cells in order.

## Dataset

The project uses labeled facial images in **seven** classes: **angry, disgust, fear, happy, neutral, sad, surprise**. The notebook uses directory-based generators with a train/test split under `images/`.

## Data preprocessing

### Augmentation (training)

As configured in the notebook, training-time augmentation includes:

- Rescale pixels to **[0, 1]** (`rescale=1/255`)
- **Rotation** (±10°)
- **Zoom** (range 0.2)
- **Width and height shifts** (0.1)
- **Horizontal flip** only (`horizontal_flip=True`)
- `fill_mode='nearest'`

Validation/test pipelines use **rescaling only** (no random augmentation).

### Normalization

Inputs are scaled to **[0, 1]** via `ImageDataGenerator` rescaling before training.

## Model architecture

Built as a `Sequential` model in the notebook:

- **Base:** `ResNet50V2`, input shape **(224, 224, 3)**, `include_top=False`, ImageNet weights (with partial unfreezing of the last layers for fine-tuning)
- **Head:** `Dropout(0.25)` → `BatchNormalization` → `Flatten` → `Dense(64, relu)` → `BatchNormalization` → `Dropout(0.5)` → `Dense(7, softmax)`

## Training

- **Optimizer:** Adam (defaults as used in the notebook)
- **Loss:** categorical cross-entropy (multi-class)
- **Metric:** accuracy
- **Callbacks:** model checkpointing, early stopping, and learning-rate reduction on plateau

Training runs in batches over multiple epochs; train/validation splits are taken from the directory layout under `images/`.

## Evaluation

After training (e.g. **15 epochs** in the documented run), the notebook reports about **67%** test accuracy, with training/validation behavior improving markedly by roughly the **9th** epoch. Re-run the notebook to reproduce numbers on your own split and hardware.

## Conclusion

DeepFER shows a complete **FER** pipeline with a strong **CNN backbone** and sensible regularization. You can extend it with different backbones, class weights, or a small **Streamlit** / **Gradio** UI in a future commit if you add an `app/` layout to the repository.
