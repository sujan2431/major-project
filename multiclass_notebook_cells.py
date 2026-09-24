# =============================================================================
#  multiclass_notebook_cells.py
#
#  PURPOSE:
#  This file contains ALL the code you need to add to your Jupyter Notebook
#  (pneumonia_detection.ipynb) to upgrade it from binary to multi-class
#  classification.
#
#  HOW TO USE:
#  1. Open pneumonia_detection.ipynb in Jupyter Notebook / JupyterLab
#  2. Scroll to the BOTTOM of your existing notebook
#  3. Add new cells for each section marked below with:
#        ─── CELL START ───
#        ... code ...
#        ─── CELL END ───
#  4. Run the cells in order
#
#  The existing binary classification cells are PRESERVED — do not delete
#  them. The new cells below extend the notebook with multi-class support.
#
#  Author  : Final-Year Engineering Major Project
# =============================================================================


# =============================================================================
# ╔══════════════════════════════════════════════════════════════════════════╗
# ║   SECTION A — MULTI-CLASS UPGRADE (add these cells to your notebook)    ║
# ╚══════════════════════════════════════════════════════════════════════════╝
# =============================================================================


# ─── CELL 1 (Markdown) ────────────────────────────────────────────────────────
# Title cell — copy the markdown text below into a Markdown cell in the notebook
"""
---
## 🔬 Multi-Class Upgrade — Bacterial & Viral Pneumonia Classification

This section extends the binary model (Normal / Pneumonia) to a **3-class classifier**:

| Class | Label | Description |
|---|---|---|
| 0 | Bacterial Pneumonia | Lobar/segmental consolidation — bacterial origin |
| 1 | Normal | Clear lung fields — no infection |
| 2 | Viral Pneumonia | Diffuse bilateral infiltrates — viral origin |

**Key changes:**
- Dataset: 3 class folders (BACTERIA/, NORMAL/, VIRUS/)
- Output layer: `Dense(3, activation='softmax')` instead of `Dense(1, sigmoid)`
- Loss: `CategoricalCrossentropy` instead of `BinaryCrossentropy`
- Evaluation: 3×3 confusion matrix + per-class F1 score
"""


# ─── CELL 2 (Code) — Imports & Configuration ──────────────────────────────────
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

# Fix random seeds for reproducibility
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ── Configuration ──────────────────────────────────────────────────────────────
DATASET_DIR   = os.path.join('dataset', 'train')    # Path to 3-class dataset root
MODEL_PATH    = 'pneumonia_model_multiclass.h5'      # Output model file
IMG_SIZE      = (224, 224)                           # Input dimensions
BATCH_SIZE    = 32
EPOCHS        = 25                                   # EarlyStopping will stop earlier
LEARNING_RATE = 1e-4
VAL_SPLIT     = 0.20                                 # 20% validation
DROPOUT_RATE  = 0.50

# Class names (alphabetical order = index order from ImageDataGenerator)
# 0 → BACTERIA → Bacterial Pneumonia
# 1 → NORMAL   → Normal
# 2 → VIRUS    → Viral Pneumonia
CLASS_NAMES = ['Bacterial Pneumonia', 'Normal', 'Viral Pneumonia']
NUM_CLASSES = len(CLASS_NAMES)

print(f"TensorFlow version : {tf.__version__}")
print(f"Classes            : {CLASS_NAMES}")
print(f"Dataset directory  : {os.path.abspath(DATASET_DIR)}")


# ─── CELL 3 (Code) — Data Generators ──────────────────────────────────────────
# Training generator with augmentation
# Augmentation simulates real-world variation:
#   Rotation, shift, zoom, flip, brightness — all safe for chest X-rays
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,           # Normalize [0, 1]
    rotation_range=15,
    width_shift_range=0.10,
    height_shift_range=0.10,
    shear_range=0.10,
    zoom_range=0.15,
    horizontal_flip=True,
    brightness_range=[0.85, 1.15],
    fill_mode='nearest',
    validation_split=VAL_SPLIT,
)

# Validation generator — ONLY rescaling, no augmentation
val_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    validation_split=VAL_SPLIT,
)

# Load training split from directory
# class_mode='categorical' → one-hot encoded labels e.g. [1, 0, 0]
train_generator = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',       # ← KEY CHANGE from 'binary'
    subset='training',
    seed=SEED,
    shuffle=True,
)

# Load validation split
val_generator = val_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',       # ← KEY CHANGE from 'binary'
    subset='validation',
    seed=SEED,
    shuffle=False,
)

print(f"Class indices  : {train_generator.class_indices}")
print(f"Train samples  : {train_generator.samples}")
print(f"Val samples    : {val_generator.samples}")

# Compute class weights to handle imbalanced classes
class_counts  = np.bincount(train_generator.classes)
total_samples = sum(class_counts)
class_weights = {
    i: total_samples / (NUM_CLASSES * count)
    for i, count in enumerate(class_counts)
}
print(f"Class weights  : {class_weights}")


# ─── CELL 4 (Code) — Visualize Sample Images ──────────────────────────────────
# Show one batch of images from each class to verify data loading
fig, axes = plt.subplots(2, 5, figsize=(18, 7))
fig.suptitle('Sample Training Images (3-Class Dataset)', fontsize=14, fontweight='bold')

# Get one batch
images, labels = next(train_generator)

for i, ax in enumerate(axes.flatten()):
    if i < len(images):
        ax.imshow(images[i])
        class_idx = np.argmax(labels[i])
        ax.set_title(CLASS_NAMES[class_idx], fontsize=9, fontweight='bold')
        ax.axis('off')

plt.tight_layout()
plt.show()


# ─── CELL 5 (Code) — Build Multi-Class CNN Model ─────────────────────────────
def build_multiclass_cnn(input_shape, num_classes, dropout_rate=0.5):
    """
    Multi-class CNN for chest X-ray classification.

    Architecture:
      4 × Conv Blocks (32→64→128→256 filters) with BatchNorm + MaxPooling
      GlobalAveragePooling2D
      Dense(512) → Dropout → Dense(256) → Dropout
      Dense(num_classes, softmax)         ← KEY CHANGE from Dense(1, sigmoid)
    """
    model = models.Sequential([
        layers.Input(shape=input_shape),

        # Block 1 — Edge detection
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),                    # 224 → 112

        # Block 2 — Shape features
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),                    # 112 → 56

        # Block 3 — Consolidation / opacity patterns
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),                    # 56 → 28

        # Block 4 — Complex disease-specific features
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),                    # 28 → 14

        # Aggregate spatial features → 256-dim vector
        layers.GlobalAveragePooling2D(),

        # Classifier head
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(dropout_rate),

        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.30),

        # ── KEY CHANGE ──────────────────────────────────────────────────────
        # Old binary:     Dense(1, activation='sigmoid')
        # New multiclass: Dense(3, activation='softmax')
        # Softmax outputs a probability distribution: P(BACTERIA) + P(NORMAL) + P(VIRUS) = 1.0
        layers.Dense(num_classes, activation='softmax', name='predictions'),
    ], name='PneumoniaDetect_MultiClass_CNN')
    return model


# Instantiate model
model_multiclass = build_multiclass_cnn(
    input_shape=(224, 224, 3),
    num_classes=NUM_CLASSES,
    dropout_rate=DROPOUT_RATE,
)

# ── KEY CHANGE — Loss function ─────────────────────────────────────────────────
# Old binary:    loss='binary_crossentropy'
# New multiclass: loss=CategoricalCrossentropy
#   label_smoothing=0.05 prevents the model from being overconfident
model_multiclass.compile(
    optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
    metrics=[
        'accuracy',
        tf.keras.metrics.AUC(name='auc', multi_label=False),
    ],
)

model_multiclass.summary()


# ─── CELL 6 (Code) — Define Training Callbacks ────────────────────────────────
training_callbacks = [

    # Save best model (highest val_accuracy) automatically
    callbacks.ModelCheckpoint(
        filepath=MODEL_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1,
    ),

    # Stop training when validation loss stops improving (patience = 7 epochs)
    callbacks.EarlyStopping(
        monitor='val_loss',
        patience=7,
        restore_best_weights=True,
        verbose=1,
    ),

    # Reduce learning rate when val_loss plateaus (helps fine-tuning)
    callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-7,
        verbose=1,
    ),

    # Log training metrics to CSV for later inspection
    callbacks.CSVLogger('training_log_multiclass.csv'),
]


# ─── CELL 7 (Code) — Train the Model ──────────────────────────────────────────
print(f"Training multi-class CNN on {train_generator.samples} samples...")

history_multiclass = model_multiclass.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=val_generator,
    class_weight=class_weights,     # Handle imbalanced classes
    callbacks=training_callbacks,
    verbose=1,
)

print(f"\n✅ Training complete. Best model saved to '{MODEL_PATH}'")


# ─── CELL 8 (Code) — Evaluate on Validation Set ──────────────────────────────
print("Evaluating multi-class model on validation set...")

val_loss, val_acc, val_auc = model_multiclass.evaluate(val_generator, verbose=1)

print(f"\n  Validation Loss     : {val_loss:.4f}")
print(f"  Validation Accuracy : {val_acc * 100:.2f}%")
print(f"  Validation AUC      : {val_auc:.4f}")


# ─── CELL 9 (Code) — Classification Report & Confusion Matrix ────────────────
# ── KEY CHANGE: 3×3 confusion matrix (was 2×2 for binary model) ────────────

val_generator.reset()
y_pred_probs = model_multiclass.predict(val_generator, verbose=1)
y_pred       = np.argmax(y_pred_probs, axis=1)  # Highest probability class
y_true       = val_generator.classes[:len(y_pred)]

# Per-class precision, recall, F1-score
print("\n── Per-Class Classification Report ──────────────────────")
print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

# 3×3 Confusion Matrix
cm = confusion_matrix(y_true, y_pred)

fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES,
    ax=ax,
    linewidths=0.5,
)
ax.set_title('Multi-Class Confusion Matrix\n(Normal | Bacterial | Viral)',
             fontsize=13, fontweight='bold', pad=12)
ax.set_xlabel('Predicted Class', fontsize=11)
ax.set_ylabel('Actual Class', fontsize=11)
plt.xticks(rotation=30, ha='right')
plt.tight_layout()
plt.savefig('confusion_matrix_multiclass.png', dpi=150, bbox_inches='tight')
plt.show()
print("Confusion matrix saved to 'confusion_matrix_multiclass.png'")


# ─── CELL 10 (Code) — Training Curves ────────────────────────────────────────
epochs_ran = range(1, len(history_multiclass.history['accuracy']) + 1)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Multi-Class CNN Training History', fontsize=14, fontweight='bold')

# Accuracy
axes[0].plot(epochs_ran, history_multiclass.history['accuracy'],
             label='Train Accuracy', linewidth=2, marker='o', markersize=3)
axes[0].plot(epochs_ran, history_multiclass.history['val_accuracy'],
             label='Val Accuracy', linewidth=2, linestyle='--', marker='s', markersize=3)
axes[0].set_title('Accuracy per Epoch')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Loss
axes[1].plot(epochs_ran, history_multiclass.history['loss'],
             label='Train Loss', linewidth=2, color='orange', marker='o', markersize=3)
axes[1].plot(epochs_ran, history_multiclass.history['val_loss'],
             label='Val Loss', linewidth=2, linestyle='--', color='red', marker='s', markersize=3)
axes[1].set_title('Loss per Epoch')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_curves_multiclass.png', dpi=150, bbox_inches='tight')
plt.show()
print("Training curves saved to 'training_curves_multiclass.png'")


# ─── CELL 11 (Code) — Single Image Prediction Function ───────────────────────
from PIL import Image

# Medical descriptions for each class
CLASS_DESCRIPTIONS = {
    'Normal': (
        'No signs of pneumonia detected. The lungs appear clear and healthy. '
        'No consolidation or infiltrates observed.'
    ),
    'Bacterial Pneumonia': (
        'Likely caused by bacterial infection. Bacterial pneumonia typically shows '
        'consolidation in one or more lobes. Medical consultation and antibiotic '
        'therapy are strongly recommended.'
    ),
    'Viral Pneumonia': (
        'Likely caused by viral infection. Viral pneumonia often presents with '
        'diffuse bilateral interstitial infiltrates. Further clinical evaluation '
        'and antiviral assessment are recommended.'
    ),
}


def predict_xray_multiclass(image_path, model=None, img_size=(224, 224)):
    """
    Predict the class of a single chest X-ray image.

    Args:
        image_path (str) : Path to the chest X-ray image file
        model            : Loaded Keras model (default: model_multiclass)
        img_size (tuple) : Input image dimensions

    Returns:
        dict: {
            'predicted_class': str,   Disease name
            'confidence':      float, Confidence percentage (0-100)
            'all_probs':       dict,  Probability for each class
            'description':     str,   Medical description
        }

    Example Output:
        Prediction  : Bacterial Pneumonia
        Confidence  : 97.84%
    """
    if model is None:
        model = model_multiclass

    # 1. Load and preprocess image
    img = Image.open(image_path).convert('RGB')     # Ensure RGB (3 channels)
    img = img.resize(img_size)                       # Resize to 224×224
    arr = np.array(img, dtype=np.float32) / 255.0   # Normalize [0,1]
    arr = np.expand_dims(arr, axis=0)               # Add batch dim → (1,224,224,3)

    # 2. Run inference
    probs     = model.predict(arr, verbose=0)[0]    # Shape: (3,)
    class_idx = int(np.argmax(probs))               # Index of max probability
    confidence = float(np.max(probs)) * 100.0       # Convert to percentage

    predicted_class = CLASS_NAMES[class_idx]
    description     = CLASS_DESCRIPTIONS[predicted_class]

    # 3. Build result dictionary
    result = {
        'predicted_class': predicted_class,
        'confidence':      round(confidence, 2),
        'all_probs': {
            CLASS_NAMES[i]: round(float(p) * 100, 2)
            for i, p in enumerate(probs)
        },
        'description': description,
    }

    return result


# ─── CELL 12 (Code) — Demo Prediction on a Sample Image ──────────────────────
# Replace 'path/to/your/xray.jpg' with an actual X-ray image path to test
# Example:
#   result = predict_xray_multiclass('dataset/train/NORMAL/IM-0001-0001.jpeg')

def display_prediction(image_path, result):
    """Display the X-ray image alongside the prediction output."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('Multi-Class Pneumonia Prediction', fontsize=14, fontweight='bold')

    # Show image
    img = Image.open(image_path).convert('RGB')
    axes[0].imshow(img, cmap='gray')
    axes[0].set_title('Input Chest X-Ray', fontsize=11)
    axes[0].axis('off')

    # Show probability bars
    classes = list(result['all_probs'].keys())
    probs   = list(result['all_probs'].values())
    colors  = ['#f59e0b', '#10b981', '#ef4444']   # amber, green, red

    bars = axes[1].barh(classes, probs, color=colors, height=0.4, edgecolor='white')
    axes[1].set_xlim(0, 105)
    axes[1].set_xlabel('Confidence (%)', fontsize=11)
    axes[1].set_title('Class Probabilities', fontsize=11)

    # Annotate bars with percentage values
    for bar, prob in zip(bars, probs):
        axes[1].text(
            bar.get_width() + 1,
            bar.get_y() + bar.get_height() / 2,
            f'{prob:.1f}%',
            va='center', fontsize=10, fontweight='bold',
        )

    axes[1].invert_yaxis()  # Highest bar on top

    plt.tight_layout()
    plt.savefig('prediction_result.png', dpi=150, bbox_inches='tight')
    plt.show()

    print("─" * 55)
    print(f"  Prediction  : {result['predicted_class']}")
    print(f"  Confidence  : {result['confidence']:.2f}%")
    print(f"  Description : {result['description']}")
    print("─" * 55)


# Test prediction (uncomment and update path)
# TEST_IMAGE = 'dataset/train/NORMAL/your_image.jpeg'
# result = predict_xray_multiclass(TEST_IMAGE)
# display_prediction(TEST_IMAGE, result)

print("\n✅ Multi-class upgrade cells complete!")
print("   - Run Cell 7 to train the model.")
print("   - Run Cells 11-12 with your own image path to test predictions.")
print("   - The trained model is saved as:", MODEL_PATH)
