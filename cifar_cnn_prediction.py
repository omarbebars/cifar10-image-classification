import tensorflow as tf
import numpy as np
import cv2

model = tf.keras.models.load_model("cifar10.hdf5")
class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']


def predict_image(filename):
    img = cv2.imread(filename)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert to RGB
    img = cv2.resize(img, (32, 32))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)  # Add batch dimension

    prediction = model.predict(img)[0]
    class_id = np.argmax(prediction)
    confidence = prediction[class_id]

    print(f"{filename} shows {class_names[class_id]} with confidence {confidence:.4f}")
    return class_names[class_id], confidence


# Example usage
predict_image("bird.jpg")