# ================================
# Edge AI Prototype: Recyclable Item Classification
# Tools: TensorFlow, TensorFlow Lite
# ================================

# Import libraries
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
from tensorflow.keras.preprocessing import image

# ----------------
# Step 1: Load and preprocess dataset
# ----------------
train_dir = '/content/train'  # path to training dataset
test_dir = '/content/test'    # path to testing dataset

# Data augmentation for training
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    zoom_range=0.1
)

# Only rescale for testing
test_datagen = ImageDataGenerator(rescale=1./255)

# Load training and testing data
train_gen = train_datagen.flow_from_directory(
    train_dir,
    target_size=(64,64),
    batch_size=32,
    class_mode='categorical'
)

test_gen = test_datagen.flow_from_directory(
    test_dir,
    target_size=(64,64),
    batch_size=32,
    class_mode='categorical'
)

# ----------------
# Step 2: Build a lightweight CNN model
# ----------------
model = Sequential([
    Conv2D(16, (3,3), activation='relu', input_shape=(64,64,3)),
    MaxPooling2D(2,2),
    Conv2D(32, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(64, activation='relu'),
    Dense(train_gen.num_classes, activation='softmax')
])

# Compile the model
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ----------------
# Step 3: Train the model
# ----------------
history = model.fit(
    train_gen,
    epochs=10,
    validation_data=test_gen
)

# Evaluate model on test data
loss, accuracy = model.evaluate(test_gen)
print(f"Test Accuracy: {accuracy*100:.2f}%")

# ----------------
# Step 4: Convert model to TensorFlow Lite
# ----------------
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

# Save TFLite model
with open("recyclable_model.tflite", "wb") as f:
    f.write(tflite_model)

print("TensorFlow Lite model saved as 'recyclable_model.tflite'")

# ----------------
# Step 5: Test TFLite model on one sample image
# ----------------
interpreter = tf.lite.Interpreter(model_path="recyclable_model.tflite")
interpreter.allocate_tensors()

# Get input and output tensor details
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Load sample image
sample_img_path = '/content/test/plastic/sample1.jpg'  # replace with your image path
img = image.load_img(sample_img_path, target_size=(64,64))
img_array = np.expand_dims(np.array(img)/255.0, axis=0)

# Run inference
interpreter.set_tensor(input_details[0]['index'], img_array)
interpreter.invoke()
output = interpreter.get_tensor(output_details[0]['index'])
predicted_class = np.argmax(output)

print(f"Predicted class index: {predicted_class}")
