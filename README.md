# DeepFER: Facial Emotion Recognition Using Deep Learning

**Author:** Meetu Kumari  
**Project Type:** Deep Learning for Computer Vision  
**Repository:** [MeetuKumari1/AB_DeepFER-Facial-Emotion-Recognition-Using-Deep-Learning](https://github.com/MeetuKumari1/AB_DeepFER-Facial-Emotion-Recognition-Using-Deep-Learning)

## Introduction

**DeepFER** is a computer vision project for recognizing human emotions from facial expressions using deep learning. The repository centers on a self-contained Google Colab / Jupyter notebook that audits the dataset, benchmarks three convolutional architectures (a custom **Baseline CNN**, frozen **MobileNetV2**, and two-phase fine-tuned **ResNet50V2**), evaluates per-class performance across **seven** emotions (`angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, and `surprise`), and provides built-in static image upload and live browser webcam inference.

## Key features

- **Data integrity audit & EDA:** Checks for empty class directories (`check_data_integrity()`), verifies image readability (`PIL.Image.verify()`), plots train/validation class distributions, and visualizes sample faces across all 7 emotions
- **Class imbalance mitigation:** Applies inverse-frequency balanced class weights (`compute_class_weight('balanced')`) alongside **label smoothing (`0.05`)** so minority emotions such as *disgust* are not drowned out by majority classes
- **Two-phase ResNet50V2 transfer learning:** Trains a regularized custom classification head with `GlobalAveragePooling2D` and L2 weight decay over a frozen backbone, then unfreezes and fine-tunes the top **50** layers at a lower learning rate
- **3-model architecture benchmark:** Compares a **Baseline Custom CNN** (`19.64%`), frozen **MobileNetV2** (`43.91%`), and fine-tuned **ResNet50V2** (`67.44%`) on the same `7,066`-image validation set
- **Training callbacks:** Uses **ModelCheckpoint** (`Best_Model.h5`), **EarlyStopping** (`restore_best_weights=True`), and **ReduceLROnPlateau**
- **Self-contained Colab inference (Section 6):** Includes cached model loading with two ready-to-run inference modes—**static image upload** (`upload_and_predict()`) with 7-class probability bar charts and **live browser webcam streaming** (`face_detect()`) via Colab's `eval_js` bridge—both commented out by default so **Run All** finishes cleanly

## Repository structure

```text
AB_DeepFER-Facial-Emotion-Recognition-Using-Deep-Learning/
├── DeepFER__Facial_Emotion_Recognition_Using_Deep_Learning.ipynb
├── Face Emotion Recognition Dataset (1).zip
├── emotion_recognition_model_v3.h5
├── images/
│   ├── train/
│   │   ├── angry/
│   │   ├── disgust/
│   │   ├── fear/
│   │   ├── happy/
│   │   ├── neutral/
│   │   ├── sad/
│   │   └── surprise/
│   └── validation/
│       └── ...
└── README.md
```
````
Note - (The dataset and the images file are very large. even zipped files are not getting uploaded here. If you need dm me.)
````

| Path | Description |
|------|-------------|
| `DeepFER__Facial_Emotion_Recognition_Using_Deep_Learning.ipynb` | Main notebook: data loading, integrity audit & EDA, preprocessing, two-phase ResNet50V2 training, 3-model comparison, evaluation, and Section 6 Colab inference |
| `Face Emotion Recognition Dataset (1).zip` | Bundled 7-class facial emotion dataset archive (stored in Google Drive in the Colab workflow) |
| `images/` | Extracted dataset directory created when unzipping the archive (nested `images/images/train` and `validation/` folders are handled automatically) |
| `emotion_recognition_model_v3.h5` | Exported final fine-tuned ResNet50V2 weights saved after training (`Best_Model.h5` is written as the intermediate best checkpoint) |
| `README.md` | Project documentation |

## Quick start

### Option A: Google Colab (recommended)

1. Open `DeepFER__Facial_Emotion_Recognition_Using_Deep_Learning.ipynb` in **Google Colab**.
2. Select **Runtime → Change runtime type → Hardware accelerator → T4 GPU**.
3. Upload `Face Emotion Recognition Dataset (1).zip` to Google Drive and update `gd_path` (and `DEFAULT_GD_PATH` in Section 6) if your folder path differs from the notebook default.
4. Run the cells in order. Section 6 runner cells (`upload_and_predict()` and `face_detect()`) are commented out by default so **Run All** completes without pausing for uploads or camera permissions.

### Option B: Local environment setup

1. Use **Python 3.10–3.13** (the documented Colab run executed on **Python 3.13** with a T4 GPU).
2. Install dependencies:

```bash
pip install tensorflow opencv-python numpy pandas matplotlib seaborn scikit-learn pillow scipy
```

3. Extract the dataset under `images/` so it contains `train/` alongside `test/`, `validation/`, or `val/` (each with the 7 emotion subfolders). The helper `_find_emotion_data_roots("images")` automatically resolves nested `images/images/...` layouts.
4. Note that Section 6's `upload_and_predict()` and `face_detect()` rely on `google.colab` browser bridges (`files.upload()` and `eval_js`), so those inference cells are intended to run inside Google Colab.

## Dataset

The dataset contains facial expression images labeled across **seven** classes in alphabetical generator order (`train_data.class_indices`):

| Index | Emotion Class | Balanced Class Weight | Validation Support |
|------:|---------------|----------------------:|-------------------:|
| 0 | `angry` | 1.0311 | 960 |
| 1 | `disgust` | 9.4433 | 111 |
| 2 | `fear` | 1.0035 | 1,018 |
| 3 | `happy` | 0.5747 | 1,825 |
| 4 | `neutral` | 0.8264 | 1,216 |
| 5 | `sad` | 0.8338 | 1,139 |
| 6 | `surprise` | 1.2846 | 797 |

- **Integrity audit (`PIL.Image.verify()`):** `0` corrupt files in both splits
- **Valid images:** **`28,821` training images** and **`7,066` validation images** (`35,887` total)
- **Class imbalance:** Majority class *happy* (`7,164` training images) outnumbers minority class *disgust* (`436` training images) by more than **16:1**, motivating balanced class weighting and label smoothing

## Data preprocessing & feature engineering

### Augmentation & normalization

Images are resized from raw `48×48×1` grayscale inputs to **`224×224×3` RGB tensors** (`batch_size = 64`, `class_mode = "categorical"`). Training augmentation via `ImageDataGenerator` includes:

- Rescale pixels to **[0, 1]** (`rescale=1 / 255.0`)
- **Rotation** (`rotation_range=10`, ±10°)
- **Zoom** (`zoom_range=0.2`)
- **Width and height shifts** (`width_shift_range=0.1`, `height_shift_range=0.1`)
- **Horizontal flip** (`horizontal_flip=True`)
- **Brightness jitter** (`brightness_range=(0.85, 1.15)`)
- **Fill mode** (`fill_mode='nearest'`)

Validation/test evaluation uses **rescaling only** (`rescale=1 / 255.0`, `shuffle=False`).

### Feature compression & weighting

- **Global average pooling (`GlobalAveragePooling2D`):** Compresses `ResNet50V2`'s `7×7×2048` feature maps (`100,352` spatial values) into a compact `2,048`-dimensional vector instead of flattening, reducing parameters and overfitting risk.
- **Inverse-frequency class weighting:** `compute_class_weight('balanced')` assigns `9.4433` to *disgust* versus `0.5747` to *happy* so rare emotion features receive proportional gradient updates.

## Model architecture

The primary model is built as a Keras `Sequential` network around an ImageNet-pretrained **ResNet50V2** backbone:

- **Base:** `ResNet50V2(input_shape=(224, 224, 3), include_top=False, weights='imagenet')` (`23,564,800` params; output shape `(None, 7, 7, 2048)`)
- **Classification head:**
  `Dropout(0.25)` → `BatchNormalization()` → `GlobalAveragePooling2D()` → `Dense(128, activation='relu', kernel_regularizer=l2(1e-4))` → `BatchNormalization()` → `Dropout(0.5)` → `Dense(7, activation='softmax')`
- **Phase 1 parameter summary (frozen backbone):**
  - **Total params:** `23,836,679` (`90.93 MB`)
  - **Trainable params (head):** `267,527` (`1.02 MB`)
  - **Non-trainable params:** `23,569,152` (`89.91 MB`)

## Training strategy

- **Loss:** `CategoricalCrossentropy(label_smoothing=0.05)`
- **Optimizer:** `Adam`
- **Metric:** `accuracy`
- **Steps:** `steps_per_epoch = 450` (`28,821 // 64`), `validation_steps = 110` (`7,066 // 64`, `7,040` images)
- **Two-phase schedule (20 epochs total):**
  1. **Phase 1 — Head warmup (Epochs 1–5):** `ResNet50V2` backbone completely frozen; `Adam(learning_rate=1e-3)` with `ReduceLROnPlateau`. Reached `val_accuracy: 0.5109` (`val_loss: 1.4185`) at Epoch 5.
  2. **Phase 2 — Fine-tuning (Epochs 6–20):** Last **50** layers of `ResNet50V2` unfrozen (`base_model.layers[:-50]` frozen); `Adam(learning_rate=1e-4)` with:
     - `ModelCheckpoint("Best_Model.h5", monitor="val_accuracy", save_best_only=True, mode="max")`
     - `EarlyStopping(monitor="val_accuracy", patience=7, restore_best_weights=True)`
     - `ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=2, min_lr=1e-7)` (triggered at Epoch 15, reducing LR from `1e-4` to `2e-5`)
- **Best checkpoint:** Epoch **20** (`accuracy: 0.7203`, `loss: 0.9040`, `val_accuracy: 0.6739`, `val_loss: 1.0682`), weights restored and exported to `emotion_recognition_model_v3.h5`.

> **Note:** In the documented run, `model.save()` exports legacy HDF5 (`.h5`) format for compatibility with the inference loader; Keras recommends the native `.keras` format for new deployments. Also, Keras emitted an `epoch_iterator` `UserWarning` because `ImageDataGenerator` ran out of data on alternating epochs (producing single-batch steps on those epochs, including the `75.0%` value reported by `max(history['accuracy'])` on Epoch 17). The full-epoch training accuracy at Epoch 20 was **`72.03%`**.

## Evaluation

### Architecture comparison (validation set — 7,066 images)

| Model | Summary | Epochs | Test Loss | Test Accuracy (%) |
|-------|---------|-------:|----------:|------------------:|
| Baseline Custom CNN | 2×(`Conv2D` + `MaxPooling2D`) → `GAP` → `Dense(64)` → `Dense(7)` | 5 | 1.9019 | 19.64 |
| MobileNetV2 (Transfer Learning) | Frozen ImageNet base → `GAP` → `Dropout(0.3)` → `Dense(128)` → `Dense(7)` | 5 | 1.5023 | 43.91 |
| **ResNet50V2 (Fine-Tuned + Class Weights)** | Two-phase fine-tuning (top 50 layers) + class weights + label smoothing | **20** | **1.0669** | **67.44** |

*(The `67.44%` / `1.0669` figure evaluates all `7,066` validation images; the `110`-batch evaluation reports `67.39%` / `1.0682`.)*

### Per-class classification report (ResNet50V2, 7,066 validation images)

| Class | Precision | Recall | F1-score | Support |
|-------|----------:|-------:|---------:|--------:|
| `angry` | 0.54 | 0.63 | 0.58 | 960 |
| `disgust` | 0.59 | 0.77 | 0.67 | 111 |
| `fear` | 0.57 | 0.45 | 0.50 | 1,018 |
| `happy` | 0.88 | 0.85 | 0.87 | 1,825 |
| `neutral` | 0.62 | 0.67 | 0.64 | 1,216 |
| `sad` | 0.56 | 0.54 | 0.55 | 1,139 |
| `surprise` | 0.74 | 0.81 | 0.78 | 797 |
| **Accuracy** | — | — | **0.67** | **7,066** |
| **Macro avg** | 0.65 | 0.67 | 0.66 | 7,066 |
| **Weighted avg** | 0.68 | 0.67 | 0.67 | 7,066 |

Re-running on different hardware, splits, or TensorFlow versions will generally produce slightly different metrics.

## In-notebook inference (Google Colab)

Section 6 provides two self-contained modes using the same preprocessing pipeline as training (**BGR → RGB**, resize **`224×224`**, scale **`/ 255.0`**, alphabetical class order):

1. **Static image upload (`upload_and_predict()`):** Uncomment `# upload_and_predict()` and run the cell to upload one or more `.jpg`, `.jpeg`, `.png`, or `.webp` images. Applies EXIF orientation correction, detects faces with OpenCV's Haar Cascade (`haarcascade_frontalface_default.xml`, falling back to full-image inference if no face is found), draws bounding boxes with confidence labels, and plots a 7-class probability bar chart for the largest detected face.
2. **Live webcam stream (`face_detect()`):** Uncomment `# face_detect()` and run the cell to stream browser webcam frames (`640×480` JPEG) via Colab's `eval_js` bridge with real-time RGBA emotion overlays. Click the video feed or status text below it to stop.

`_get_inference_model()` automatically reuses the in-memory `model` if present after training; otherwise it locates `emotion_recognition_model_v3.h5` (locally or in Google Drive, mounting Drive if needed) and caches it with `compile=False`.

## Conclusion & future improvements

DeepFER demonstrates an end-to-end facial emotion recognition workflow in Google Colab, improving validation accuracy from **19.64%** (Baseline Custom CNN) to **43.91%** (frozen MobileNetV2) and **67.44%** (two-phase fine-tuned ResNet50V2). Balanced class weights and label smoothing enabled **0.77 recall (0.67 F1)** on the severely underrepresented *disgust* class alongside **0.87 F1** on *happy* and **0.78 F1** on *surprise*, while Section 6 makes both static and real-time inference immediately accessible inside the notebook.

Practical applications include customer experience analytics, adaptive e-learning engagement tracking, driver fatigue/stress alerting systems, and digital mental wellness monitoring.

Potential next steps:
- Migrate training generators to `tf.data.Dataset` (or drop explicit `steps_per_epoch` / add repeating) so every epoch trains on the full dataset without alternating single-batch warnings
- Switch model export from legacy HDF5 (`.h5`) to the native Keras format (`.keras`)
- Explore stronger backbones (such as `EfficientNetV2` or Vision Transformers), focal loss, or test-time augmentation to lift performance on harder classes like *fear* (`0.50` F1) and *sad* (`0.55` F1)
