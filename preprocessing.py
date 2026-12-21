import numpy as np
from PIL import Image

IMAGE_SIZE = (224, 224)

def preprocess_image(image):
    image = image.convert("RGB").resize(IMAGE_SIZE)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return np.expand_dims(array, axis=0)
