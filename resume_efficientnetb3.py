# =============================================================================
#  resume_efficientnetb3.py
#  Resume EfficientNetB3 Fine-Tuning — 18 More Epochs
#
#  Loads : efficientnetb3_pneumonia.h5  (best saved checkpoint)
#  Saves : efficientnetb3_pneumonia.h5  (overwrites only if improved)
#  Logs  : training_log_efficientnetb3.csv (appended)
# =============================================================================

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras import callbacks, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ---------------------------------------------------------------------------
#  Keras 3 Compatibility Patch
# ---------------------------------------------------------------------------
try:
    import keras.src.saving.serialization_lib as sl
    _orig_deserialize = sl.deserialize_keras_object
    def _clean_keras_config(d):
        if isinstance(d, dict):
            d.pop('input_axes', None)
            d.pop('output_axes', None)
            for v in d.values(): _clean_keras_config(v)
        elif isinstance(d, list):
            for x in d: _clean_keras_config(x)
        return d
    sl.deserialize_keras_object = lambda cfg, *a, **kw: _orig_deserialize(
        _clean_keras_config(cfg) if isinstance(cfg, dict) else cfg, *a, **kw)
except Exception:
    pass

# ---------------------------------------------------------------------------
#  Config
# ---------------------------------------------------------------------------
SEED        = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

DATASET_DIR   = os.path.join('dataset', 'chest_xray', 'train')
MODEL_PATH    = 'efficientnetb3_pneumonia.h5'
LOG_PATH      = 'training_log_efficientnetb3.csv'

IMG_HEIGHT    = 300
IMG_WIDTH     = 300
IMG_SIZE      = (IMG_HEIGHT, IMG_WIDTH)
BATCH_SIZE    = 16
VAL_SPLIT     = 0.20
RESUME_EPOCHS = 18
RESUME_LR     = 5e-5
CLASS_NAMES   = ['Bacterial Pneumonia', 'Normal', 'Viral Pneumonia']
NUM_CLASSES   = len(CLASS_NAMES)

print("=" * 65)
print("  EfficientNetB3 -- Resume Fine-Tuning (18 more epochs)")
print(f"  TensorFlow  : {tf.__version__}")
print(f"  Model       : {MODEL_PATH}")
print(f"  Dataset     : {os.path.abspath(DATASET_DIR)}")
print(f"  Image size  : {IMG_HEIGHT} x {IMG_WIDTH}")
print(f"  Epochs      : {RESUME_EPOCHS}")
print(f"  LR          : {RESUME_LR}")
print("=" * 65)

# ---------------------------------------------------------------------------
#  1. Data Generators
# ---------------------------------------------------------------------------
print("\n[1/4] Setting up data generators...")

train_datagen = ImageDataGenerator(
    preprocessing_function=tf.keras.applications.efficientnet.preprocess_input,
    rotation_range=20,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.10,
    zoom_range=0.20,
    horizontal_flip=True,
    brightness_range=[0.80, 1.20],
    fill_mode='nearest',
    validation_split=VAL_SPLIT,
)

val_datagen = ImageDataGenerator(
    preprocessing_function=tf.keras.applications.efficientnet.preprocess_input,
    validation_split=VAL_SPLIT,
)

train_generator = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    seed=SEED,
    shuffle=True,
)

val_generator = val_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    seed=SEED,
    shuffle=False,
)

print(f"[INFO] Class indices : {train_generator.class_indices}")
print(f"[INFO] Train samples : {train_generator.samples}")
print(f"[INFO] Val samples   : {val_generator.samples}")

class_counts  = np.bincount(train_generator.classes)
total_samples = sum(class_counts)
class_weights = {
    i: total_samples / (NUM_CLASSES * count)
    for i, count in enumerate(class_counts)
}
print(f"[INFO] Class weights : {class_weights}")

# ---------------------------------------------------------------------------
#  2. Load Saved Checkpoint
# ---------------------------------------------------------------------------
print(f"\n[2/4] Loading model from '{MODEL_PATH}'...")
if not os.path.exists(MODEL_PATH):
    print(f"[ERROR] '{MODEL_PATH}' not found!")
    exit(1)

model = tf.keras.models.load_model(MODEL_PATH)
print(f"[OK]  Model loaded: {model.name}")

# Unfreeze convolutional layers for fine-tuning, but keep BatchNormalization frozen
# to preserve ImageNet running statistics and prevent overfitting with small batches
for layer in model.layers:
    layer.trainable = not isinstance(layer, tf.keras.layers.BatchNormalization)

trainable = sum(1 for l in model.layers if l.trainable)
print(f"[INFO] Trainable layers: {trainable} / {len(model.layers)}")

# Recompile with conservative LR
model.compile(
    
    optimizer=optimizers.Adam(learning_rate=RESUME_LR),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
    metrics=[
        'accuracy',
        tf.keras.metrics.AUC(name='auc', multi_label=False),
    ],
)

# Baseline before resuming
print("\n[INFO] Baseline evaluation on loaded model...")
val_generator.reset()
init_loss, init_acc, init_auc = model.evaluate(val_generator, verbose=1)
print(f"  -> Baseline Val Accuracy : {init_acc * 100:.2f}%")
print(f"  -> Baseline Val AUC      : {init_auc:.4f}")

# ---------------------------------------------------------------------------
#  3. Resume Training
# ---------------------------------------------------------------------------
print(f"\n[3/4] Resuming training for {RESUME_EPOCHS} epochs...")

resume_callbacks = [
    callbacks.ModelCheckpoint(
        filepath=MODEL_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        initial_value_threshold=init_acc,
        verbose=1,
    ),
    callbacks.EarlyStopping(
        monitor='val_accuracy',
        patience=10,
        restore_best_weights=True,
        mode='max',
        verbose=1,
    ),
    callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.3,
        patience=4,
        min_lr=1e-8,
        verbose=1,
    ),
    callbacks.CSVLogger(LOG_PATH, separator=',', append=True),
]

history = model.fit(
    train_generator,
    epochs=RESUME_EPOCHS,
    validation_data=val_generator,
    class_weight=class_weights,
    callbacks=resume_callbacks,
    verbose=1,
)

best_acc = max(history.history['val_accuracy']) * 100
print(f"\n[OK] Resume complete. Best val accuracy: {best_acc:.2f}%")

# ---------------------------------------------------------------------------
#  4. Final Evaluation & Plots
# ---------------------------------------------------------------------------
print("\n[4/4] Final evaluation...")
val_generator.reset()
final_loss, final_acc, final_auc = model.evaluate(val_generator, verbose=1)
print(f"\n  Final Val Loss     : {final_loss:.4f}")
print(f"  Final Val Accuracy : {final_acc * 100:.2f}%")
print(f"  Final Val AUC      : {final_auc:.4f}")

val_generator.reset()
y_pred_probs = model.predict(val_generator, verbose=1)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = val_generator.classes[:len(y_pred)]

print("\n  -- Per-Class Classification Report -------------------------")
print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

cm = confusion_matrix(y_true, y_pred)
print("  -- Confusion Matrix ----------------------------------------")
print(cm)

try:
    epochs_range = range(1, len(history.history['accuracy']) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('EfficientNetB3 -- Resumed Fine-Tuning Results', fontsize=14, fontweight='bold')

    axes[0].plot(epochs_range, history.history['accuracy'],     label='Train Acc', linewidth=2, color='steelblue')
    axes[0].plot(epochs_range, history.history['val_accuracy'], label='Val Acc',   linewidth=2, linestyle='--', color='orange')
    axes[0].axhline(y=0.90, color='green', linestyle='--', alpha=0.6, label='90% target')
    axes[0].set_title('Accuracy (Resume Phase)')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs_range, history.history['loss'],     label='Train Loss', linewidth=2, color='steelblue')
    axes[1].plot(epochs_range, history.history['val_loss'], label='Val Loss',   linewidth=2, linestyle='--', color='red')
    axes[1].set_title('Loss (Resume Phase)')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=axes[2])
    axes[2].set_title('Confusion Matrix')
    axes[2].set_xlabel('Predicted')
    axes[2].set_ylabel('Actual')
    axes[2].tick_params(axis='x', rotation=30)

    plt.tight_layout()
    plt.savefig('training_results_efficientnetb3_resumed.png', dpi=150, bbox_inches='tight')
    print("[OK] Plots saved to 'training_results_efficientnetb3_resumed.png'")
except Exception as e:
    print(f"[WARN] Could not save plots: {e}")

print("\n" + "=" * 65)
print("  [OK] EfficientNetB3 Resume Training Complete")
print(f"  [OK] Model saved     : {MODEL_PATH}")
print(f"  [OK] Val Accuracy    : {final_acc * 100:.2f}%")
print(f"  [OK] Val AUC         : {final_auc:.4f}")
print("  ->   Restart app.py to use the updated model.")
print("=" * 65)
