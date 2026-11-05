# =============================================================================
#  train_multiclass_model.py
#  AI-Based Pneumonia Detection — Multi-Class CNN Training Script
#
#  Classes  : Normal | Bacterial Pneumonia | Viral Pneumonia
#  Dataset  : dataset/chest_xray/train/
#               ├── NORMAL/         ← normal chest X-rays
#               ├── BACTERIA/       ← bacterial pneumonia X-rays
#               └── VIRUS/          ← viral pneumonia X-rays
#
#  Model Architecture : Custom CNN with 4 Conv blocks + GlobalAveragePooling
#  Output Activation  : Softmax (3 classes)
#  Loss Function      : CategoricalCrossentropy (label smoothing)
#  Saved Model        : pneumonia_model_multiclass.h5
#
#  Usage:
#      python train_multiclass_model.py
#
#  Author  : Final-Year Engineering Major Project
# =============================================================================

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')   # Non-interactive backend — safe for server environments
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers, regularizers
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

DATASET_DIR   = os.path.join('dataset', 'chest_xray', 'train')
MODEL_PATH    = 'pneumonia_model_multiclass.h5'

IMG_HEIGHT    = 224
IMG_WIDTH     = 224
IMG_SIZE      = (IMG_HEIGHT, IMG_WIDTH)
IMG_CHANNELS  = 3

BATCH_SIZE    = 32
EPOCHS        = 16          # ← 34 epochs done, 16 remaining to reach 50
LEARNING_RATE = 1e-4
VAL_SPLIT     = 0.20
DROPOUT_RATE  = 0.50

CLASS_NAMES = ['Bacterial Pneumonia', 'Normal', 'Viral Pneumonia']
NUM_CLASSES = len(CLASS_NAMES)

print("=" * 65)
print("  Multi-Class Pneumonia Detection — CNN Training (50 Epochs)")
print(f"  TensorFlow version : {tf.__version__}")
print(f"  Dataset directory  : {os.path.abspath(DATASET_DIR)}")
print(f"  Classes            : {CLASS_NAMES}")
print(f"  Image size         : {IMG_HEIGHT} x {IMG_WIDTH}")
print(f"  Batch size         : {BATCH_SIZE}")
print(f"  Max epochs         : {EPOCHS}")
print("=" * 65)


# ===========================================================================
#  SECTION 1 — Data Loading & Augmentation
# ===========================================================================

# Training data generator — strong augmentation to prevent overfitting
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    rotation_range=20,            # ±20° rotation
    width_shift_range=0.15,       # ±15% horizontal shift
    height_shift_range=0.15,      # ±15% vertical shift
    shear_range=0.10,
    zoom_range=0.20,              # ±20% zoom
    horizontal_flip=True,
    brightness_range=[0.80, 1.20],
    channel_shift_range=10.0,     # slight colour jitter
    fill_mode='nearest',
    validation_split=VAL_SPLIT,
)

# Validation generator — no augmentation
val_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    validation_split=VAL_SPLIT,
)

print("\n[1/5] Loading training data...")
train_generator = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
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
    shuffle=False,
)

print(f"\n[INFO] Class indices discovered: {train_generator.class_indices}")
print(f"[INFO] Training samples   : {train_generator.samples}")
print(f"[INFO] Validation samples : {val_generator.samples}")

# Compute class weights to handle imbalanced data
class_counts  = np.bincount(train_generator.classes)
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
    Custom 4-block CNN for multi-class chest X-ray classification.

    Architecture:
    ┌─────────────────────────────────────────────────────────────┐
    │  Input (224, 224, 3)                                        │
    │                                                             │
    │  Conv Block 1:  32 filters → BN → MaxPool                  │
    │  Conv Block 2:  64 filters → BN → MaxPool                  │
    │  Conv Block 3: 128 filters → BN → MaxPool                  │
    │  Conv Block 4: 256 filters → BN → MaxPool                  │
    │                                                             │
    │  GlobalAveragePooling2D                                     │
    │  Dense 512 → BN → Dropout(0.5)                             │
    │  Dense 256 → BN → Dropout(0.3)                             │
    │                                                             │
    │  Output: Dense(3, softmax)                                  │
    └─────────────────────────────────────────────────────────────┘
    """
    l2 = regularizers.l2(1e-4)   # L2 weight regularisation

    model = models.Sequential([

        layers.Input(shape=input_shape),

        # Conv Block 1 — low-level features (edges, textures)
        layers.Conv2D(32, (3, 3), activation='relu', padding='same', kernel_regularizer=l2),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same', kernel_regularizer=l2),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.10),

        # Conv Block 2 — mid-level features (shapes, curves)
        layers.Conv2D(64, (3, 3), activation='relu', padding='same', kernel_regularizer=l2),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same', kernel_regularizer=l2),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.15),

        # Conv Block 3 — high-level patterns (consolidations, infiltrates)
        layers.Conv2D(128, (3, 3), activation='relu', padding='same', kernel_regularizer=l2),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same', kernel_regularizer=l2),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.20),

        # Conv Block 4 — complex disease patterns
        layers.Conv2D(256, (3, 3), activation='relu', padding='same', kernel_regularizer=l2),
        layers.BatchNormalization(),
        layers.Conv2D(256, (3, 3), activation='relu', padding='same', kernel_regularizer=l2),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Global Average Pooling — reduces overfit vs Flatten
        layers.GlobalAveragePooling2D(),

        # Fully connected head
        layers.Dense(512, activation='relu', kernel_regularizer=l2),
        layers.BatchNormalization(),
        layers.Dropout(dropout_rate),         # 0.5

        layers.Dense(256, activation='relu', kernel_regularizer=l2),
        layers.BatchNormalization(),
        layers.Dropout(0.30),

        # Output — 3-class softmax
        layers.Dense(num_classes, activation='softmax', name='predictions'),

    ], name='PneumoniaDetect_MultiClass_CNN')

    return model


model = build_multiclass_cnn(
    input_shape=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS),
    num_classes=NUM_CLASSES,
    dropout_rate=DROPOUT_RATE,
)

if os.path.exists(MODEL_PATH):
    print(f"\n[INFO] Loading existing saved weights from '{MODEL_PATH}' to resume training...")
    try:
        model.load_weights(MODEL_PATH)
        print("[OK] Weights loaded successfully!")
    except Exception as e:
        print(f"[WARNING] Could not load weights: {e}")

model.compile(
    optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
    metrics=[
        'accuracy',
        tf.keras.metrics.AUC(name='auc', multi_label=False),
    ],
)

model.summary()
print(f"\n[INFO] Total parameters: {model.count_params():,}")


# ===========================================================================
#  SECTION 3 — Training Callbacks
# ===========================================================================

print("\n[3/5] Setting up training callbacks...")

training_callbacks = [

    # Save best model by val_accuracy
    callbacks.ModelCheckpoint(
        filepath=MODEL_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        save_weights_only=False,
        mode='max',
        verbose=1,
    ),

    # Stop early if val_accuracy doesn't improve for 12 consecutive epochs
    callbacks.EarlyStopping(
        monitor='val_accuracy',
        patience=12,
        restore_best_weights=True,
        mode='max',
        verbose=1,
    ),

    # Reduce LR when val_loss plateaus (more aggressive reduction)
    callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.3,           # reduce LR to 30% of current (was 50%)
        patience=4,           # wait 4 epochs before reducing
        min_lr=1e-8,
        verbose=1,
    ),

    # Log all metrics to CSV
    callbacks.CSVLogger(
        filename='training_log.csv',
        separator=',',
        append=True,
    ),
]


# ===========================================================================
#  SECTION 4 — Model Training
# ===========================================================================

print("\n[4/5] Starting model training (50 epochs)...")
print(f"      Training on   : {train_generator.samples} samples")
print(f"      Validating on : {val_generator.samples} samples\n")

history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=val_generator,
    class_weight=class_weights,
    callbacks=training_callbacks,
    verbose=1,
)

print(f"\n[OK] Training complete. Best model saved to '{MODEL_PATH}'")


# ===========================================================================
#  SECTION 5 — Evaluation & Visualization
# ===========================================================================

print("\n[5/5] Evaluating model on validation set...")

val_loss, val_acc, val_auc = model.evaluate(val_generator, verbose=1)
print(f"\n  Validation Loss     : {val_loss:.4f}")
print(f"  Validation Accuracy : {val_acc * 100:.2f}%")
print(f"  Validation AUC      : {val_auc:.4f}")

# Classification report
print("\n  Generating classification report...")
val_generator.reset()
y_pred_probs = model.predict(val_generator, verbose=1)
y_pred       = np.argmax(y_pred_probs, axis=1)
y_true       = val_generator.classes[:len(y_pred)]

print("\n  -- Per-Class Classification Report -------------------------")
print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)
print("  -- Confusion Matrix ----------------------------------------")
print(cm)

# Plots
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Training History — Multi-Class Pneumonia CNN (50 Epochs)',
             fontsize=14, fontweight='bold')

epochs_ran = range(1, len(history.history['accuracy']) + 1)

axes[0].plot(epochs_ran, history.history['accuracy'],     label='Train Acc', linewidth=2)
axes[0].plot(epochs_ran, history.history['val_accuracy'], label='Val Acc',   linewidth=2, linestyle='--')
axes[0].set_title('Accuracy per Epoch')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(epochs_ran, history.history['loss'],     label='Train Loss', linewidth=2, color='orange')
axes[1].plot(epochs_ran, history.history['val_loss'], label='Val Loss',   linewidth=2, linestyle='--', color='red')
axes[1].set_title('Loss per Epoch')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

sns.heatmap(
    cm, annot=True, fmt='d', cmap='Blues',
    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
    ax=axes[2],
)
axes[2].set_title('Confusion Matrix')
axes[2].set_xlabel('Predicted')
axes[2].set_ylabel('Actual')
axes[2].tick_params(axis='x', rotation=30)

plt.tight_layout()
plt.savefig('training_results.png', dpi=150, bbox_inches='tight')
print("\n[OK] Training plots saved to 'training_results.png'")

print("\n" + "=" * 65)
print("  [OK] Multi-Class CNN Training Complete")
print(f"  [OK] Model saved     : {MODEL_PATH}")
print(f"  [OK] Val Accuracy    : {val_acc * 100:.2f}%")
print(f"  [OK] Val AUC         : {val_auc:.4f}")
print("  ->   Run 'python app.py' to start the web application.")
print("=" * 65)
