import tensorflow as tf
from tensorflow.keras.utils import load_img, img_to_array
import numpy as np

MODEL_PATH = 'osteoporosis_model.keras'  
IMG_HEIGHT, IMG_WIDTH = 224, 224

class_names = ['Normal', 'Osteopenia', 'Osteoporosis']

def preprocess_image(image_path):
    """
    Loads an image, resizes it, converts to grayscale (3 channels),
    and normalizes it to match training data.
    """
    img = load_img(image_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
    
    img_array = img_to_array(img)
    
    img_array = tf.image.rgb_to_grayscale(img_array)
    img_array = tf.image.grayscale_to_rgb(img_array)
    
    img_array = np.expand_dims(img_array, axis=0)
    
    img_array = img_array / 255.0
    
    return img_array

print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully!")

test_image_path = r"Osteoporosis Knee X-ray/osteopenia/OP5.JPEG" 

try:
    processed_image = preprocess_image(test_image_path)
    
    predictions = model.predict(processed_image)
    score = tf.nn.softmax(predictions[0]) 
    
    predicted_class = class_names[np.argmax(predictions)]
    confidence = 100 * np.max(predictions)
    
    print("------------------------------------------------")
    print(f"Prediction: {predicted_class}")
    print(f"Confidence: {confidence:.2f}%")
    print("------------------------------------------------")
    print(f"Detailed Probabilities:")
    print(f"Normal:      {predictions[0][0]*100:.2f}%")
    print(f"Osteopenia:  {predictions[0][1]*100:.2f}%")
    print(f"Osteoporosis:{predictions[0][2]*100:.2f}%")

except Exception as e:
    print(f"Error: Could not process image. {e}")