import os
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Compatibility patch for Keras deserialization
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
    sl.deserialize_keras_object = lambda cfg, *a, **kw: _orig_deserialize(_clean_keras_config(cfg) if isinstance(cfg, dict) else cfg, *a, **kw)
except Exception:
    pass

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
VAL_SPLIT     = 0.20
DROPOUT_RATE  = 0.50

CLASS_NAMES = ['Bacterial Pneumonia', 'Normal', 'Viral Pneumonia']
NUM_CLASSES = len(CLASS_NAMES)

print("=" * 65)
print("  Multi-Class Pneumonia Detection — CNN Evaluation Only")
print(f"  Dataset directory  : {os.path.abspath(DATASET_DIR)}")
print("=" * 65)

# ===========================================================================
#  SECTION 1 — Data Loading
# ===========================================================================

# Validation generator — no augmentation
val_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    validation_split=VAL_SPLIT,
)

# Also load training generator just to print samples and class indices as requested
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    validation_split=VAL_SPLIT,
)

print("\n[1/3] Loading data generators...")
train_generator = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=False,
)

val_generator = val_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False,
)

print(f"\n[INFO] Class indices discovered: {train_generator.class_indices}")
print(f"[INFO] Training samples   : {train_generator.samples}")
print(f"[INFO] Validation samples : {val_generator.samples}")


# ===========================================================================
#  SECTION 2 — Model Loading
# ===========================================================================

print(f"\n[2/3] Loading saved model from '{MODEL_PATH}'...")
if not os.path.exists(MODEL_PATH):
    print(f"[ERROR] '{MODEL_PATH}' not found! Cannot evaluate.")
    exit(1)

model = tf.keras.models.load_model(MODEL_PATH)
print("[OK] Model loaded successfully.")

model.compile(
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
    metrics=[
        'accuracy',
        tf.keras.metrics.AUC(name='auc', multi_label=False),
    ],
)


# ===========================================================================
#  SECTION 3 — Evaluation
# ===========================================================================

print("\n[3/3] Evaluating model on validation set...")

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

print("\n" + "=" * 65)
print("  [OK] Evaluation Complete")
print("=" * 65)
