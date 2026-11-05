# =============================================================================
#  train_90_accuracy.py
#  AI-Based Pneumonia Detection — Transfer Learning (EfficientNetB3)
#
#  Strategy to reach 90%+ accuracy:
#    1. Use EfficientNetB3 pretrained on ImageNet (transfer learning)
#    2. Phase 1: Train only the classification head (10 epochs)
#    3. Phase 2: Unfreeze top 30 layers for fine-tuning (30 epochs)
#    4. Strong data augmentation + class weights
#    5. ReduceLROnPlateau learning rate schedule
#
#  Classes  : Normal | Bacterial Pneumonia | Viral Pneumonia
#  Dataset  : dataset/chest_xray/train/
#  Saved    : pneumonia_model_efficientnet.h5
#
#  Usage:
#      python train_90_accuracy.py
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

IMG_HEIGHT        = 300        # EfficientNetB3 optimal input size
IMG_WIDTH         = 300
IMG_SIZE          = (IMG_HEIGHT, IMG_WIDTH)
IMG_CHANNELS      = 3

BATCH_SIZE        = 16         # smaller batch -> better generalization
VAL_SPLIT         = 0.20
DROPOUT_RATE      = 0.40

# Phase 1: Train head only
PHASE1_EPOCHS     = 10
PHASE1_LR         = 1e-3

# Phase 2: Fine-tune top layers of backbone
PHASE2_EPOCHS     = 40
PHASE2_LR         = 1e-4
FINE_TUNE_FROM    = 200        # unfreeze layers from this index onwards

CLASS_NAMES = ['Bacterial Pneumonia', 'Normal', 'Viral Pneumonia']
NUM_CLASSES = len(CLASS_NAMES)

print("=" * 65)
print("  Pneumonia Detection -- EfficientNetB3 Transfer Learning")
print(f"  TensorFlow  : {tf.__version__}")
print(f"  Dataset     : {os.path.abspath(DATASET_DIR)}")
print(f"  Image size  : {IMG_HEIGHT} x {IMG_WIDTH}")
print(f"  Phase 1     : {PHASE1_EPOCHS} epochs (head only)")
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

print("\n[1/6] Loading training data...")
train_generator = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    seed=SEED,
    shuffle=True,
)

print("[1/6] Loading validation data...")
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
#  SECTION 2 -- Build Transfer Learning Model (EfficientNetB3)
# ===========================================================================

print("\n[2/6] Building EfficientNetB3 transfer learning model...")

base_model = EfficientNetB3(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS),
)

# Phase 1: Freeze entire backbone
base_model.trainable = False
print(f"[INFO] EfficientNetB3 loaded -- {len(base_model.layers)} layers (frozen for Phase 1)")

# Classification head
inputs  = tf.keras.Input(shape=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS))
x       = base_model(inputs, training=False)
x       = layers.GlobalAveragePooling2D()(x)
x       = layers.BatchNormalization()(x)
x       = layers.Dense(512, activation='relu',
                        kernel_regularizer=regularizers.l2(1e-4))(x)
x       = layers.BatchNormalization()(x)
x       = layers.Dropout(DROPOUT_RATE)(x)
x       = layers.Dense(256, activation='relu',
                        kernel_regularizer=regularizers.l2(1e-4))(x)
x       = layers.Dropout(0.30)(x)
outputs = layers.Dense(NUM_CLASSES, activation='softmax', name='predictions')(x)

model   = tf.keras.Model(inputs, outputs, name='PneumoniaDetect_EfficientNetB3')
model.summary()
print(f"\n[INFO] Total parameters: {model.count_params():,}")


# ===========================================================================
#  SECTION 3 -- Phase 1: Train Head Only
# ===========================================================================

print(f"\n[3/6] PHASE 1 -- Training classification head only ({PHASE1_EPOCHS} epochs)...")

model.compile(
    optimizer=optimizers.Adam(learning_rate=PHASE1_LR),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
    metrics=[
        'accuracy',
        tf.keras.metrics.AUC(name='auc', multi_label=False),
    ],
)

phase1_callbacks = [
    callbacks.ModelCheckpoint(
        filepath=MODEL_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1,
    ),
    callbacks.EarlyStopping(
        monitor='val_accuracy',
        patience=5,
        restore_best_weights=True,
        mode='max',
        verbose=1,
    ),
    callbacks.CSVLogger(LOG_PATH, separator=',', append=False),
    callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.3,
        patience=3,
        min_lr=1e-7,
        verbose=1,
    ),
]

history1 = model.fit(
    train_generator,
    epochs=PHASE1_EPOCHS,
    validation_data=val_generator,
    class_weight=class_weights,
    callbacks=phase1_callbacks,
    verbose=1,
)

best_phase1_acc = max(history1.history['val_accuracy']) * 100
print(f"\n[Phase 1 Complete] Best val accuracy: {best_phase1_acc:.2f}%")


# ===========================================================================
#  SECTION 4 -- Phase 2: Fine-Tune Top Layers of Backbone
# ===========================================================================

print(f"\n[4/6] PHASE 2 -- Fine-tuning top backbone layers ({PHASE2_EPOCHS} epochs)...")
print(f"      Unfreezing layers from index {FINE_TUNE_FROM} onwards...")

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
#  SECTION 5 -- Evaluation
# ===========================================================================

print("\n[5/6] Evaluating final model on validation set...")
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
#  SECTION 6 -- Training Plots
# ===========================================================================

print("\n[6/6] Saving training plots...")

acc_combined      = history1.history['accuracy']     + history2.history['accuracy']
val_acc_combined  = history1.history['val_accuracy'] + history2.history['val_accuracy']
loss_combined     = history1.history['loss']          + history2.history['loss']
val_loss_combined = history1.history['val_loss']      + history2.history['val_loss']
epochs_range      = range(1, len(acc_combined) + 1)
phase_split       = PHASE1_EPOCHS

fig, axes = plt.subplots(1, 3, figsize=(20, 6))
fig.suptitle('EfficientNetB3 Transfer Learning -- Pneumonia Detection', fontsize=14, fontweight='bold')

axes[0].plot(epochs_range, acc_combined,     label='Train Acc', linewidth=2, color='steelblue')
axes[0].plot(epochs_range, val_acc_combined, label='Val Acc',   linewidth=2, linestyle='--', color='orange')
axes[0].axvline(x=phase_split, color='gray', linestyle=':', label='Fine-tuning start')
axes[0].axhline(y=0.90, color='green', linestyle='--', alpha=0.5, label='90% target')
axes[0].set_title('Accuracy per Epoch')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(epochs_range, loss_combined,     label='Train Loss', linewidth=2, color='steelblue')
axes[1].plot(epochs_range, val_loss_combined, label='Val Loss',   linewidth=2, linestyle='--', color='red')
axes[1].axvline(x=phase_split, color='gray', linestyle=':', label='Fine-tuning start')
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
print("  [OK] EfficientNetB3 Transfer Learning Complete")
print(f"  [OK] Model saved     : {MODEL_PATH}")
print(f"  [OK] Val Accuracy    : {val_acc * 100:.2f}%")
print(f"  [OK] Val AUC         : {val_auc:.4f}")
print("  ->   Run 'python app.py' to start the web application.")
print("=" * 65)
