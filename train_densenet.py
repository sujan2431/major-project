# =============================================================================
#  train_densenet.py
#  AI-Based Pneumonia Detection — DenseNet-121 Transfer Learning Fine-Tuning
#
#  Loads: densenet121_pneumonia.h5 (continues training from saved checkpoint)
#  Saves: densenet121_pneumonia.h5 (best weights based on val_accuracy)
#  Logs : training_log_densenet121.csv
# =============================================================================

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import densenet

# ---------------------------------------------------------------------------
#  Keras 3 Deserialization Patch (Compatibility across Keras 3 versions)
# ---------------------------------------------------------------------------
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
#  Reproducibility & Paths
# ---------------------------------------------------------------------------
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

DATASET_DIR   = os.path.join('dataset', 'chest_xray', 'train')
MODEL_PATH    = 'densenet121_pneumonia.h5'
LOG_PATH      = 'training_log_densenet121.csv'

IMG_HEIGHT    = 224
IMG_WIDTH     = 224
IMG_SIZE      = (IMG_HEIGHT, IMG_WIDTH)
IMG_CHANNELS  = 3

BATCH_SIZE    = 32
VAL_SPLIT     = 0.20
EPOCHS        = 30
LEARNING_RATE = 1e-4

CLASS_NAMES = ['Bacterial Pneumonia', 'Normal', 'Viral Pneumonia']
NUM_CLASSES = len(CLASS_NAMES)

print("=" * 65)
print("  DenseNet-121 Fine-Tuning — Pneumonia Multi-Class Detection")
print(f"  TensorFlow  : {tf.__version__}")
print(f"  Dataset     : {os.path.abspath(DATASET_DIR)}")
print(f"  Image size  : {IMG_HEIGHT} x {IMG_WIDTH}")
print(f"  Model path  : {MODEL_PATH}")
print(f"  Max Epochs  : {EPOCHS}")
print("=" * 65)

# ===========================================================================
#  1. Data Generators
# ===========================================================================
print("\n[1/4] Preparing Data Generators...")

train_datagen = ImageDataGenerator(
    preprocessing_function=densenet.preprocess_input,
    rotation_range=15,
    width_shift_range=0.10,
    height_shift_range=0.10,
    zoom_range=0.15,
    horizontal_flip=True,
    fill_mode='nearest',
    validation_split=VAL_SPLIT,
)

val_datagen = ImageDataGenerator(
    preprocessing_function=densenet.preprocess_input,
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

# Compute Class Weights to balance dataset
class_counts  = np.bincount(train_generator.classes)
total_samples = sum(class_counts)
class_weights = {
    i: total_samples / (NUM_CLASSES * count)
    for i, count in enumerate(class_counts)
}
print(f"[INFO] Class weights : {class_weights}")

# ===========================================================================
#  2. Load DenseNet-121 Model Checkpoint
# ===========================================================================
print(f"\n[2/4] Loading DenseNet-121 model from '{MODEL_PATH}'...")
if not os.path.exists(MODEL_PATH):
    print(f"[INFO] '{MODEL_PATH}' not found, building new DenseNet-121 model...")
    base_model = tf.keras.applications.DenseNet121(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS),
    )
    x = layers.GlobalAveragePooling2D(name='avg_pool')(base_model.output)
    x = layers.Dropout(0.5, name='dropout_1')(x)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax', name='dense_1')(x)
    model = tf.keras.Model(inputs=base_model.input, outputs=outputs, name='DenseNet121_Pneumonia')
else:
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"[OK] Model loaded successfully from '{MODEL_PATH}'")

# Recompile model with optimal learning rate and label smoothing
model.compile(
    optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
    metrics=[
        'accuracy',
        tf.keras.metrics.AUC(name='auc', multi_label=False),
    ],
)

# Baseline evaluation on validation set
print("\n[INFO] Evaluating baseline model on validation set...")
val_generator.reset()
init_val_loss, init_val_acc, init_val_auc = model.evaluate(val_generator, verbose=1)
print(f"  -> Baseline Val Accuracy : {init_val_acc * 100:.2f}%")
print(f"  -> Baseline Val AUC      : {init_val_auc:.4f}")

# ===========================================================================
#  3. Training Callbacks & Execution
# ===========================================================================
print(f"\n[3/4] Starting DenseNet-121 Training ({EPOCHS} epochs)...")

training_callbacks = [
    callbacks.ModelCheckpoint(
        filepath=MODEL_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        initial_value_threshold=init_val_acc,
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
        min_lr=1e-7,
        verbose=1,
    ),
    callbacks.CSVLogger(LOG_PATH, separator=',', append=True),
]

history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=val_generator,
    class_weight=class_weights,
    callbacks=training_callbacks,
    verbose=1,
)

best_acc = max(history.history['val_accuracy']) * 100
print(f"\n[OK] DenseNet-121 training completed. Best validation accuracy: {best_acc:.2f}%")

# ===========================================================================
#  4. Final Model Evaluation & Diagnostics
# ===========================================================================
print("\n[4/4] Evaluating best model on holdout validation set...")
val_generator.reset()
final_loss, final_acc, final_auc = model.evaluate(val_generator, verbose=1)

print(f"\n  Final Validation Loss     : {final_loss:.4f}")
print(f"  Final Validation Accuracy : {final_acc * 100:.2f}%")
print(f"  Final Validation AUC      : {final_auc:.4f}")

val_generator.reset()
y_pred_probs = model.predict(val_generator, verbose=1)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = val_generator.classes[:len(y_pred)]

print("\n  -- Per-Class Classification Report -------------------------")
print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

cm = confusion_matrix(y_true, y_pred)
print("  -- Confusion Matrix ----------------------------------------")
print(cm)

# Save training plots
try:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('DenseNet-121 Pneumonia Detection Training Diagnostics', fontsize=14, fontweight='bold')

    epochs_range = range(1, len(history.history['accuracy']) + 1)
    axes[0].plot(epochs_range, history.history['accuracy'], label='Train Acc', linewidth=2, color='teal')
    axes[0].plot(epochs_range, history.history['val_accuracy'], label='Val Acc', linewidth=2, linestyle='--', color='orange')
    axes[0].set_title('Accuracy per Epoch')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs_range, history.history['loss'], label='Train Loss', linewidth=2, color='teal')
    axes[1].plot(epochs_range, history.history['val_loss'], label='Val Loss', linewidth=2, linestyle='--', color='red')
    axes[1].set_title('Loss per Epoch')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=axes[2])
    axes[2].set_title('Confusion Matrix')
    axes[2].set_xlabel('Predicted')
    axes[2].set_ylabel('Actual')

    plt.tight_layout()
    plt.savefig('training_results_densenet121.png', dpi=150, bbox_inches='tight')
    print("[OK] Plots saved to 'training_results_densenet121.png'")
except Exception as e:
    print(f"[WARN] Could not generate plots: {e}")

print("\n" + "=" * 65)
print("  [OK] DenseNet-121 Fine-Tuning Pipeline Complete")
print(f"  [OK] Model Saved : {MODEL_PATH}")
print("=" * 65)
