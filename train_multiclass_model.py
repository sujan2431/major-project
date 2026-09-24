# =============================================================================
#  train_multiclass_model.py
#  AI-Based Pneumonia Detection — Multi-Class CNN Training Script
#
#  Classes  : Normal | Bacterial Pneumonia | Viral Pneumonia
#  Dataset  : dataset/train/
#               ├── NORMAL/         ← normal chest X-rays
#               └── PNEUMONIA/
#                   ├── BACTERIA/   ← bacterial pneumonia X-rays
#                   └── VIRUS/      ← viral pneumonia X-rays
#
#  Model Architecture : Custom CNN with 4 Conv blocks + GlobalAveragePooling
#  Output Activation  : Softmax (3 classes)
#  Loss Function      : CategoricalCrossentropy
#  Saved Model        : pneumonia_model_multiclass.h5
#
#  Usage:
#      python train_multiclass_model.py
#
#  Author  : Final-Year Engineering Major Project
# =============================================================================

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ---------------------------------------------------------------------------
#  Reproducibility — fix random seeds
# ---------------------------------------------------------------------------
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ---------------------------------------------------------------------------
#  Hyperparameters & Paths
# ---------------------------------------------------------------------------

# Dataset root — contains sub-folders that ImageDataGenerator will discover
DATASET_DIR  = os.path.join('dataset', 'chest_xray', 'train')

# Model output path
MODEL_PATH   = 'pneumonia_model_multiclass.h5'

# Image dimensions (must match model input layer)
IMG_HEIGHT   = 224
IMG_WIDTH    = 224
IMG_SIZE     = (IMG_HEIGHT, IMG_WIDTH)
IMG_CHANNELS = 3                        # RGB

# Training hyperparameters
BATCH_SIZE   = 32
EPOCHS       = 25                       # EarlyStopping will halt early if needed
LEARNING_RATE = 1e-4
VAL_SPLIT    = 0.20                    # 20% of training data used for validation
DROPOUT_RATE = 0.50

# Class label mapping (ImageDataGenerator sorts alphabetically):
#   Index 0 → BACTERIA  → Bacterial Pneumonia
#   Index 1 → NORMAL    → Normal
#   Index 2 → VIRUS     → Viral Pneumonia
CLASS_NAMES = ['Bacterial Pneumonia', 'Normal', 'Viral Pneumonia']
NUM_CLASSES = len(CLASS_NAMES)

print("=" * 65)
print("  Multi-Class Pneumonia Detection — CNN Training")
print(f"  TensorFlow version : {tf.__version__}")
print(f"  Dataset directory  : {os.path.abspath(DATASET_DIR)}")
print(f"  Classes            : {CLASS_NAMES}")
print(f"  Image size         : {IMG_HEIGHT} × {IMG_WIDTH}")
print(f"  Batch size         : {BATCH_SIZE}")
print(f"  Max epochs         : {EPOCHS}")
print("=" * 65)


# ===========================================================================
#  SECTION 1 — Data Loading & Augmentation
# ===========================================================================

# ---------------------------------------------------------------------------
#  Training Data Generator
#  Augmentation is applied ONLY to training data to prevent overfitting.
#  Techniques used:
#    • Rotation        — simulates slight patient positioning differences
#    • Width/height shift — accounts for centering variation
#    • Shear           — minor geometric distortion
#    • Zoom            — partial magnification
#    • Horizontal flip — mirror images (safe for chest X-rays)
#    • Brightness      — simulates different X-ray exposure levels
# ---------------------------------------------------------------------------
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,           # Normalize pixel values to [0.0, 1.0]
    rotation_range=15,             # Rotate ±15 degrees
    width_shift_range=0.10,        # Shift horizontally by ±10%
    height_shift_range=0.10,       # Shift vertically by ±10%
    shear_range=0.10,              # Shear transformation ±10%
    zoom_range=0.15,               # Zoom in/out ±15%
    horizontal_flip=True,          # Random horizontal flip
    brightness_range=[0.85, 1.15], # Vary brightness ±15%
    fill_mode='nearest',           # Fill empty pixels after transforms
    validation_split=VAL_SPLIT,    # Reserve 20% for validation
)

# ---------------------------------------------------------------------------
#  Validation Data Generator
#  NO augmentation — only rescaling (we evaluate on clean data)
# ---------------------------------------------------------------------------
val_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    validation_split=VAL_SPLIT,
)

# ---------------------------------------------------------------------------
#  Flow from directory — discovers class labels from sub-folder names
#
#  Directory structure expected:
#    dataset/train/
#      NORMAL/      → class 1 (after alpha sort)
#      PNEUMONIA/
#        BACTERIA/  → class 0
#        VIRUS/     → class 2
#
#  NOTE: For three distinct classes, ImageDataGenerator expects each class
#  as a direct sub‑folder of DATASET_DIR. After restructuring the dataset, the
#  required layout is:
#    dataset/chest_xray/train/NORMAL/
#    dataset/chest_xray/train/BACTERIA/
#    dataset/chest_xray/train/VIRUS/
#
#  The previous extraction placed BACTERIA and VIRUS inside a PNEUMONIA folder.
#  We will move those images up one level (see upcoming script) so that the
#  BACTERIA/ and VIRUS/ sub-folders with a separate NORMAL/ source.
# ---------------------------------------------------------------------------

print("\n[1/5] Loading training data...")
train_generator = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',       # One-hot encoded labels (shape: [batch, 3])
    subset='training',
    seed=SEED,
    shuffle=True,
)

print("[1/5] Loading validation data...")
val_generator = val_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    seed=SEED,
    shuffle=False,                  # Keep order for confusion matrix
)

# Display class-to-index mapping discovered by the generator
print(f"\n[INFO] Class indices discovered: {train_generator.class_indices}")
print(f"[INFO] Training samples   : {train_generator.samples}")
print(f"[INFO] Validation samples : {val_generator.samples}")

# ---------------------------------------------------------------------------
#  Compute class weights to handle imbalanced datasets
#  (Viral pneumonia samples are typically fewer than bacterial)
# ---------------------------------------------------------------------------
class_counts = np.bincount(train_generator.classes)
total_samples = sum(class_counts)
class_weights = {
    i: total_samples / (NUM_CLASSES * count)
    for i, count in enumerate(class_counts)
}
print(f"[INFO] Class weights (imbalance correction): {class_weights}")


# ===========================================================================
#  SECTION 2 — CNN Model Architecture
# ===========================================================================

print("\n[2/5] Building CNN model...")

def build_multiclass_cnn(input_shape, num_classes, dropout_rate):
    """
    Build a custom CNN for multi-class chest X-ray classification.

    Architecture overview:
    ┌─────────────────────────────────────────────────────────────┐
    │  Input (224, 224, 3)                                        │
    │                                                             │
    │  Conv Block 1: 32 filters → BatchNorm → MaxPool            │
    │  Conv Block 2: 64 filters → BatchNorm → MaxPool            │
    │  Conv Block 3: 128 filters → BatchNorm → MaxPool           │
    │  Conv Block 4: 256 filters → BatchNorm → MaxPool           │
    │                                                             │
    │  GlobalAveragePooling2D    (replaces Flatten — less overfit)│
    │  Dense 512 → BatchNorm → Dropout(0.5)                      │
    │  Dense 256 → BatchNorm → Dropout(0.3)                      │
    │                                                             │
    │  Output: Dense(3, activation='softmax')                     │
    └─────────────────────────────────────────────────────────────┘

    Key design choices:
    • BatchNormalization after each Conv layer — stabilizes training,
      allows higher learning rates
    • GlobalAveragePooling instead of Flatten — reduces parameters,
      adds regularization effect
    • Two Dense layers with Dropout — prevents co-adaptation of neurons
    • Softmax output — outputs probability distribution over 3 classes

    Args:
        input_shape (tuple) : (height, width, channels), e.g. (224, 224, 3)
        num_classes (int)   : Number of output classes (3)
        dropout_rate (float): Dropout probability for the first Dense layer

    Returns:
        tf.keras.Model: Compiled CNN model
    """
    model = models.Sequential([

        # ── Input Layer ────────────────────────────────────────────────────
        layers.Input(shape=input_shape),

        # ── Conv Block 1 : Learn low-level features (edges, textures) ──────
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),                    # 224→112

        # ── Conv Block 2 : Mid-level features (shapes, curves) ─────────────
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),                    # 112→56

        # ── Conv Block 3 : Higher-level patterns (consolidations, etc.) ────
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),                    # 56→28

        # ── Conv Block 4 : Complex disease patterns ─────────────────────────
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),                    # 28→14

        # ── Global Average Pooling ───────────────────────────────────────────
        # Reduces spatial dimensions to a 256-dim feature vector
        # Better generalization than Flatten for medical imaging
        layers.GlobalAveragePooling2D(),

        # ── Fully Connected Layers ───────────────────────────────────────────
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(dropout_rate),                   # Dropout(0.5)

        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.30),                           # Lighter dropout

        # ── Output Layer ─────────────────────────────────────────────────────
        # Softmax converts raw logits to probability distribution
        # sum(outputs) == 1.0 always
        layers.Dense(num_classes, activation='softmax', name='predictions'),
    ], name='PneumoniaDetect_MultiClass_CNN')

    return model


# Build the model
model = build_multiclass_cnn(
    input_shape=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS),
    num_classes=NUM_CLASSES,
    dropout_rate=DROPOUT_RATE,
)

# ---------------------------------------------------------------------------
#  Compile the model
#  • Optimizer : Adam with custom learning rate
#  • Loss      : CategoricalCrossentropy (for one-hot encoded labels)
#  • Metrics   : Accuracy + AUC (multi-class)
# ---------------------------------------------------------------------------
model.compile(
    optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
    metrics=[
        'accuracy',
        tf.keras.metrics.AUC(name='auc', multi_label=False),
    ],
)

# Display model summary
model.summary()
print(f"\n[INFO] Total parameters: {model.count_params():,}")


# ===========================================================================
#  SECTION 3 — Training Callbacks
# ===========================================================================

print("\n[3/5] Setting up training callbacks...")

training_callbacks = [

    # ── ModelCheckpoint ────────────────────────────────────────────────────
    # Save the best model (highest val_accuracy) automatically during training
    callbacks.ModelCheckpoint(
        filepath=MODEL_PATH,
        monitor='val_accuracy',
        save_best_only=True,            # Only save when val_accuracy improves
        save_weights_only=False,        # Save full model (architecture + weights)
        mode='max',
        verbose=1,
    ),

    # ── EarlyStopping ──────────────────────────────────────────────────────
    # Stop training if val_loss does not improve for 7 consecutive epochs
    # Restores the best weights found during training
    callbacks.EarlyStopping(
        monitor='val_loss',
        patience=7,
        restore_best_weights=True,
        verbose=1,
    ),

    # ── ReduceLROnPlateau ──────────────────────────────────────────────────
    # Reduce learning rate when val_loss plateaus
    # Helps the model fine-tune without overshooting
    callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,                     # Reduce LR by 50%
        patience=3,                     # Wait 3 epochs before reducing
        min_lr=1e-7,                    # Minimum LR floor
        verbose=1,
    ),

    # ── CSVLogger ─────────────────────────────────────────────────────────
    # Log all metrics per epoch to a CSV for later analysis
    callbacks.CSVLogger(
        filename='training_log.csv',
        separator=',',
        append=False,
    ),
]


# ===========================================================================
#  SECTION 4 — Model Training
# ===========================================================================

print("\n[4/5] Starting model training...")
print(f"      Training on {train_generator.samples} samples")
print(f"      Validating on {val_generator.samples} samples\n")

history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=val_generator,
    class_weight=class_weights,         # Correct for class imbalance
    callbacks=training_callbacks,
    verbose=1,
)

print(f"\n[OK] Training complete. Best model saved to '{MODEL_PATH}'")


# ===========================================================================
#  SECTION 5 — Evaluation & Visualization
# ===========================================================================

print("\n[5/5] Evaluating model on validation set...")

# ── Compute validation metrics ────────────────────────────────────────────
val_loss, val_acc, val_auc = model.evaluate(val_generator, verbose=1)
print(f"\n  Validation Loss     : {val_loss:.4f}")
print(f"  Validation Accuracy : {val_acc * 100:.2f}%")
print(f"  Validation AUC      : {val_auc:.4f}")

# ── Classification Report (per-class precision, recall, F1) ───────────────
print("\n  Generating classification report...")
val_generator.reset()
y_pred_probs = model.predict(val_generator, verbose=1)
y_pred       = np.argmax(y_pred_probs, axis=1)
y_true       = val_generator.classes[:len(y_pred)]

print("\n  ── Per-Class Classification Report ─────────────────────────")
print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

# ── Confusion Matrix ───────────────────────────────────────────────────────
cm = confusion_matrix(y_true, y_pred)
print("  ── Confusion Matrix ────────────────────────────────────────")
print(cm)

# ── Plot: Training & Validation Accuracy / Loss ──────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Training History — Multi-Class Pneumonia CNN', fontsize=14, fontweight='bold')

epochs_ran = range(1, len(history.history['accuracy']) + 1)

# Accuracy
axes[0].plot(epochs_ran, history.history['accuracy'],     label='Train Acc', linewidth=2)
axes[0].plot(epochs_ran, history.history['val_accuracy'], label='Val Acc',   linewidth=2, linestyle='--')
axes[0].set_title('Accuracy per Epoch')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Loss
axes[1].plot(epochs_ran, history.history['loss'],     label='Train Loss', linewidth=2, color='orange')
axes[1].plot(epochs_ran, history.history['val_loss'], label='Val Loss',   linewidth=2, linestyle='--', color='red')
axes[1].set_title('Loss per Epoch')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

# Confusion Matrix Heatmap
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES,
    ax=axes[2],
)
axes[2].set_title('Confusion Matrix')
axes[2].set_xlabel('Predicted')
axes[2].set_ylabel('Actual')
axes[2].tick_params(axis='x', rotation=30)

plt.tight_layout()
plt.savefig('training_results.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n[OK] Training plots saved to 'training_results.png'")

print("\n" + "=" * 65)
print("  ✅  Multi-Class CNN Training Complete")
print(f"  ✅  Model saved     : {MODEL_PATH}")
print(f"  ✅  Val Accuracy    : {val_acc * 100:.2f}%")
print(f"  ✅  Val AUC         : {val_auc:.4f}")
print("  ➡️  Run 'python app.py' to start the web application.")
print("=" * 65)
