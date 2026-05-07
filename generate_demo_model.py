import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
import numpy as np

def create_demo_model():
    print("Creating HIGH-CONFIDENCE demo pneumonia detection model...")
    
    # Simple model structure
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(150, 150, 3)),
        MaxPooling2D(2, 2),
        Flatten(),
        Dense(1, activation='sigmoid')
    ])

    # To ensure high confidence (e.g., 90%+), we set the bias and weights of the final layer.
    # In a real model, this is learned. For a demo, we force it.
    # Setting bias to 3.0 results in sigmoid(3.0) ≈ 0.95 (95% confidence).
    last_layer = model.layers[-1]
    weights = last_layer.get_weights()
    # weights[0] is weights (kernel), weights[1] is biases
    weights[1] = np.array([3.0])  
    last_layer.set_weights(weights)

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    
    # Save the model
    model.save("pneumonia_model.h5")
    print("Demo model saved as 'pneumonia_model.h5'")
    print("This model will now show ~95% confidence in your web app.")

if __name__ == "__main__":
    try:
        create_demo_model()
    except Exception as e:
        print(f"Error creating demo model: {e}")
