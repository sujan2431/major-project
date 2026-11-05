# =============================================================================
#  resume_phase2.py
#  Resumes training from saved Phase 1 model — runs Phase 2 (fine-tuning) only
#
#  Loads: pneumonia_model_efficientnet.h5 (saved at 75.26% val accuracy)
#  Saves: pneumonia_model_efficientnet.h5 (overwritten with best Phase 2 model)
# =============================================================================

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers, regularizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB3

# Keras compatibility patch for deserializing models saved with input_axes/output_axes
try:
    import keras.src.saving.serialization_lib as sl
    _orig_deserialize = sl.deserialize_keras_object

    def _clean_keras_config(d):
        if isinstance(d, dict):
            d.pop('input_axes', None)
            d.pop('output_axes', None)
            for v in d.values():
                _clean_keras_config(v)
        elif isinstance(d, list):
            for x in d:
                _clean_keras_config(x)
        return d

    def _patched_deserialize(cfg, *args, **kwargs):
        if isinstance(cfg, dict):
            _clean_keras_config(cfg)
        return _orig_deserialize(cfg, *args, **kwargs)

    sl.deserialize_keras_object = _patched_deserialize
except Exception:
    pass

# ---------------------------------------------------------------------------
#  Reproducibility
# ---------------------------------------------------------------------------
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ---------------------------------------------------------------------------
#  Paths & Hyperparameters
# ---------------------------------------------------------------------------
DATASET_DIR       = os.path.join('dataset', 'chest_xray', 'train')
MODEL_PATH        = 'pneumonia_model_efficientnet.h5'
LOG_PATH          = 'training_log_efficientnet.csv'

IMG_HEIGHT        = 300
IMG_WIDTH         = 300
IMG_SIZE          = (IMG_HEIGHT, IMG_WIDTH)
IMG_CHANNELS      = 3

BATCH_SIZE        = 16
VAL_SPLIT         = 0.20
DROPOUT_RATE      = 0.40

# Phase 2: Fine-tune top layers of backbone
PHASE2_EPOCHS     = 40
PHASE2_LR         = 1e-4
FINE_TUNE_FROM    = 200        # unfreeze layers from this index onwards

CLASS_NAMES = ['Bacterial Pneumonia', 'Normal', 'Viral Pneumonia']
NUM_CLASSES = len(CLASS_NAMES)

print("=" * 65)
print("  Pneumonia Detection -- RESUMING Phase 2 (Fine-Tuning)")
print(f"  TensorFlow  : {tf.__version__}")
print(f"  Dataset     : {os.path.abspath(DATASET_DIR)}")
print(f"  Loading     : {MODEL_PATH}")
print(f"  Phase 2     : {PHASE2_EPOCHS} epochs (fine-tuning)")
print("=" * 65)


# ===========================================================================
#  SECTION 1 -- Data Generators
# ===========================================================================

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

print("\n[1/4] Loading training data...")
train_generator = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    seed=SEED,
    shuffle=True,
)

print("[1/4] Loading validation data...")
val_generator = val_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    seed=SEED,
    shuffle=False,
)

print(f"\n[INFO] Class indices : {train_generator.class_indices}")
print(f"[INFO] Train samples : {train_generator.samples}")
print(f"[INFO] Val samples   : {val_generator.samples}")

# Class weights -- handle imbalance
class_counts  = np.bincount(train_generator.classes)
total_samples = sum(class_counts)
class_weights = {
    i: total_samples / (NUM_CLASSES * count)
    for i, count in enumerate(class_counts)
}
print(f"[INFO] Class weights : {class_weights}")


# ===========================================================================
#  SECTION 2 -- Load Saved Model from Phase 1
# ===========================================================================

print(f"\n[2/4] Loading saved model from '{MODEL_PATH}'...")
model = tf.keras.models.load_model(MODEL_PATH)
model.summary()
print(f"[INFO] Model loaded successfully")

# Quick validation check
val_generator.reset()
val_loss, val_acc, val_auc = model.evaluate(val_generator, verbose=1)
print(f"\n  [Phase 1 Checkpoint] Val Accuracy: {val_acc * 100:.2f}%")
print(f"  [Phase 1 Checkpoint] Val AUC:      {val_auc:.4f}")


# ===========================================================================
#  SECTION 3 -- Phase 2: Fine-Tune Top Layers of Backbone
# ===========================================================================

print(f"\n[3/4] PHASE 2 -- Fine-tuning top backbone layers ({PHASE2_EPOCHS} epochs)...")
print(f"      Unfreezing layers from index {FINE_TUNE_FROM} onwards...")

# Find the EfficientNetB3 base model layer
base_model = None
for layer in model.layers:
    if 'efficientnet' in layer.name.lower():
        base_model = layer
        break

if base_model is None:
    print("[ERROR] Could not find EfficientNetB3 base model layer!")
    exit(1)

base_model.trainable = True
for layer in base_model.layers[:FINE_TUNE_FROM]:
    layer.trainable = False

trainable_layers = sum(1 for l in base_model.layers if l.trainable)
print(f"[INFO] Trainable backbone layers: {trainable_layers} / {len(base_model.layers)}")

# Recompile with lower LR for fine-tuning
model.compile(
    optimizer=optimizers.Adam(learning_rate=PHASE2_LR),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
    metrics=[
        'accuracy',
        tf.keras.metrics.AUC(name='auc', multi_label=False),
    ],
)

phase2_callbacks = [
    callbacks.ModelCheckpoint(
        filepath=MODEL_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        initial_value_threshold=val_acc,
        verbose=1,
    ),
    callbacks.EarlyStopping(
        monitor='val_accuracy',
        patience=12,
        restore_best_weights=True,
        mode='max',
        verbose=1,
    ),
    callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.3,
        patience=5,
        min_lr=1e-8,
        verbose=1,
    ),
    callbacks.CSVLogger(LOG_PATH, separator=',', append=True),
]

history2 = model.fit(
    train_generator,
    epochs=PHASE2_EPOCHS,
    validation_data=val_generator,
    class_weight=class_weights,
    callbacks=phase2_callbacks,
    verbose=1,
)

best_phase2_acc = max(history2.history['val_accuracy']) * 100
print(f"\n[Phase 2 Complete] Best val accuracy: {best_phase2_acc:.2f}%")
print(f"[OK] Best model saved to '{MODEL_PATH}'")


# ===========================================================================
#  SECTION 4 -- Evaluation
# ===========================================================================

print("\n[4/4] Evaluating final model on validation set...")
val_generator.reset()
val_loss, val_acc, val_auc = model.evaluate(val_generator, verbose=1)
print(f"\n  Validation Loss     : {val_loss:.4f}")
print(f"  Validation Accuracy : {val_acc * 100:.2f}%")
print(f"  Validation AUC      : {val_auc:.4f}")

val_generator.reset()
y_pred_probs = model.predict(val_generator, verbose=1)
y_pred       = np.argmax(y_pred_probs, axis=1)
y_true       = val_generator.classes[:len(y_pred)]

print("\n  -- Per-Class Classification Report -------------------------")
print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

cm = confusion_matrix(y_true, y_pred)
print("  -- Confusion Matrix ----------------------------------------")
print(cm)


# ===========================================================================
#  Training Plots
# ===========================================================================

print("\nSaving training plots...")

acc      = history2.history['accuracy']
val_accs = history2.history['val_accuracy']
loss     = history2.history['loss']
val_loss_hist = history2.history['val_loss']
epochs_range  = range(1, len(acc) + 1)

fig, axes = plt.subplots(1, 3, figsize=(20, 6))
fig.suptitle('EfficientNetB3 Phase 2 Fine-Tuning -- Pneumonia Detection', fontsize=14, fontweight='bold')

axes[0].plot(epochs_range, acc,      label='Train Acc', linewidth=2, color='steelblue')
axes[0].plot(epochs_range, val_accs, label='Val Acc',   linewidth=2, linestyle='--', color='orange')
axes[0].axhline(y=0.90, color='green', linestyle='--', alpha=0.5, label='90% target')
axes[0].set_title('Accuracy per Epoch')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(epochs_range, loss,          label='Train Loss', linewidth=2, color='steelblue')
axes[1].plot(epochs_range, val_loss_hist, label='Val Loss',   linewidth=2, linestyle='--', color='red')
axes[1].set_title('Loss per Epoch')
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
plt.savefig('training_results_efficientnet.png', dpi=150, bbox_inches='tight')
print("[OK] Plots saved to 'training_results_efficientnet.png'")

print("\n" + "=" * 65)
print("  [OK] Phase 2 Fine-Tuning Complete")
print(f"  [OK] Model saved     : {MODEL_PATH}")
print(f"  [OK] Val Accuracy    : {val_acc * 100:.2f}%")
print(f"  [OK] Val AUC         : {val_auc:.4f}")
print("  ->   Run 'python app.py' to start the web application.")
print("=" * 65)
