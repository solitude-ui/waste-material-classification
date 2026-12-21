
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

MODEL_PATH = "waste_cnn_best.keras"

CLASS_NAMES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash",
]

BIN_GUIDANCE = {
    "cardboard": "Recycle in the cardboard/paper bin.",
    "glass": "Recycle in the glass bin.",
    "metal": "Recycle in the metal recycling bin.",
    "paper": "Recycle in the paper bin.",
    "plastic": "Recycle in the plastic recycling bin.",
    "trash": "Place in the general waste bin.",
}

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

st.set_page_config(
    page_title="Waste Material Classification",
    page_icon="♻",
    layout="wide",
)

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Home", "Predict", "About"],
)

if page == "Home":
    st.title("Waste Material Classification")
    st.write(
        "A smart-city application that identifies the type of waste in an "
        "uploaded image and recommends the correct bin."
    )

    st.subheader("Supported categories")
    st.write(", ".join(CLASS_NAMES))

    st.subheader("How to use the app")
    st.markdown(
        """
        1. Open **Predict**.
        2. Upload a JPG, JPEG, or PNG image.
        3. Review the predicted category and confidence.
        4. Follow the displayed bin guidance.
        """
    )

elif page == "Predict":
    st.title("Waste Prediction")

    uploaded_file = st.file_uploader(
        "Upload a waste image",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded image",
            use_container_width=True,
        )

        processed_image = image.resize((224, 224))
        image_array = tf.keras.utils.img_to_array(processed_image)
        image_array = tf.cast(image_array, tf.float32) / 255.0
        image_batch = tf.expand_dims(image_array, axis=0)

        probabilities = model.predict(image_batch, verbose=0)[0]
        predicted_index = int(np.argmax(probabilities))
        predicted_class = CLASS_NAMES[predicted_index]
        confidence = float(probabilities[predicted_index])

        st.subheader("Prediction")
        st.success(f"**Category:** {predicted_class.title()}")

        st.metric(
            "Confidence",
            f"{confidence:.1%}",
        )

        st.info(BIN_GUIDANCE[predicted_class])

        if confidence < 0.60:
            st.warning(
                "The confidence is low. Please check the object again or "
                "use a clearer image."
            )

        st.subheader("Category probabilities")
        probability_table = {
            CLASS_NAMES[index]: float(probabilities[index])
            for index in range(len(CLASS_NAMES))
        }
        st.bar_chart(probability_table)

elif page == "About":
    st.title("About the Project")

    st.subheader("Dataset")
    st.write(
        "The model is trained on the Garbage dataset containing "
        "cardboard, glass, metal, paper, plastic, and trash images."
    )

    st.subheader("Model")
    st.write(
        "A custom convolutional neural network accepts 224 × 224 RGB "
        "images and predicts one of six waste categories."
    )

    st.subheader("Why prediction confidence matters")
    st.write(
        "Confidence helps users identify uncertain predictions. A low value "
        "means the image may be unclear or visually similar to another "
        "category. Confidence should not be treated as guaranteed accuracy."
    )

    st.subheader("Additional useful features")
    st.markdown(
        """
        - Location-based local recycling rules
        - Barcode-based product identification
        - Camera capture support
        - “Not sure” and manual-category correction
        - Disposal instructions for hazardous or reusable items
        - Feedback collection for retraining
        - Multilingual interface
        """
    )
