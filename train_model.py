import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

print("TensorFlow Version:", tf.__version__)

# Check if dataset exists
dataset_path = 'dataset/train'
if not os.path.exists(dataset_path):
    print(f"Error: Dataset not found at {dataset_path}")
    print("Please download the 'Chest X-Ray Pneumonia Dataset' from Kaggle and extract it into the 'dataset' folder.")
    exit()

# Image preprocessing
train_datagen = ImageDataGenerator(rescale=1./255)

train_data = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(150, 150),
    batch_size=32,
    class_mode='binary'
)

# CNN Model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(150, 150, 3)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Flatten(),
    Dense(128, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("Starting model training...")
# Note: In a real scenario you would train for more epochs like 5-10
model.fit(train_data, epochs=5)

# Save model
model.save("pneumonia_model.h5")
print("Model saved to 'pneumonia_model.h5'")
