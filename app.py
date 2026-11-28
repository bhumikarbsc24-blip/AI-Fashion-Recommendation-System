import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import cv2
import pickle
from PIL import Image

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="AI Fashion Recommendation System",
    page_icon="👗",
    layout="wide"
)

# --------------------------------
# LOAD TRAINED FILES
# --------------------------------

@st.cache_resource
def load_files():
    model = tf.keras.models.load_model(
        "fashion_real_image_model.keras"
    )

    with open("fashion_label_encoder.pkl", "rb") as file:
        encoder = pickle.load(file)

    data = pd.read_csv("fashion_recommendation_data.csv")

    return model, encoder, data


try:
    fashion_model, label_encoder, recommendation_data = load_files()
except Exception as e:
    st.error(f"Error loading project files: {e}")
    st.stop()


# --------------------------------
# COLOUR DETECTION
# --------------------------------

def detect_clothing_color(image):

    image = cv2.cvtColor(
        np.array(image),
        cv2.COLOR_RGB2BGR
    )

    height, width = image.shape[:2]

    cropped = image[
        int(height * 0.15):int(height * 0.95),
        int(width * 0.15):int(width * 0.85)
    ]

    hsv = cv2.cvtColor(
        cropped,
        cv2.COLOR_BGR2HSV
    )

    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    colorful_pixels = (
        (saturation > 60) &
        (value > 40)
    )

    if np.sum(colorful_pixels) == 0:
        average_value = np.mean(value)

        if average_value < 60:
            return "Black"
        elif average_value > 200:
            return "White"
        else:
            return "Grey"

    hues = hsv[:, :, 0][colorful_pixels]

    histogram = np.bincount(
        hues,
        minlength=180
    )

    dominant_hue = np.argmax(histogram)

    if dominant_hue <= 10 or dominant_hue >= 170:
        return "Red"
    elif dominant_hue <= 20:
        return "Orange"
    elif dominant_hue <= 35:
        return "Yellow"
    elif dominant_hue <= 85:
        return "Green"
    elif dominant_hue <= 125:
        return "Blue"
    else:
        return "Purple"


# --------------------------------
# CNN CLOTHING PREDICTION
# --------------------------------

def predict_clothing(image):

    resized_image = image.resize((96, 96))

    image_array = np.array(
        resized_image
    ).astype("float32") / 255.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    predictions = fashion_model.predict(
        image_array,
        verbose=0
    )

    predicted_index = np.argmax(
        predictions[0]
    )

    category = label_encoder.inverse_transform(
        [predicted_index]
    )[0]

    confidence = float(
        np.max(predictions[0]) * 100
    )

    color = detect_clothing_color(image)

    return category, color, confidence


# --------------------------------
# RECOMMENDATION RULES
# --------------------------------

color_combinations = {
    "Red": ["Black", "White", "Blue", "Grey"],
    "Blue": ["White", "Black", "Grey", "Beige"],
    "Black": ["White", "Grey", "Blue", "Red"],
    "White": ["Black", "Blue", "Grey", "Brown"],
    "Green": ["Black", "White", "Beige", "Brown"],
    "Yellow": ["Blue", "Black", "White", "Grey"],
    "Pink": ["White", "Grey", "Blue", "Black"],
    "Purple": ["White", "Black", "Grey", "Beige"],
    "Brown": ["White", "Black", "Beige", "Blue"],
    "Grey": ["Black", "White", "Blue", "Pink"],
    "Navy Blue": ["White", "Beige", "Grey", "Brown"],
    "Orange": ["Black", "White", "Blue", "Beige"]
}

category_combinations = {
    "Tshirts": ["Jeans", "Casual Shoes", "Sports Shoes"],
    "Shirts": ["Jeans", "Casual Shoes", "Formal Shoes"],
    "Tops": ["Jeans", "Handbags", "Casual Shoes"],
    "Kurtas": ["Jeans", "Handbags", "Sandals"],
    "Jeans": ["Tshirts", "Shirts", "Tops"],
    "Casual Shoes": ["Jeans", "Tshirts", "Shirts"],
    "Sports Shoes": ["Tshirts", "Jeans", "Sports Shoes"],
    "Handbags": ["Tops", "Kurtas", "Shirts"]
}


# --------------------------------
# FASHION RECOMMENDATION ENGINE
# --------------------------------

def recommend_fashion(category, color):

    matching_categories = category_combinations.get(
        category, []
    )

    matching_colors = color_combinations.get(
        color, []
    )

    recommendations = recommendation_data[
        recommendation_data["articleType"].isin(
            matching_categories
        )
        &
        recommendation_data["baseColour"].isin(
            matching_colors
        )
    ].copy()

    recommendations = recommendations.drop_duplicates(
        subset=["productDisplayName"]
    )

    if recommendations.empty:
        recommendations = recommendation_data[
            recommendation_data["articleType"].isin(
                matching_categories
            )
        ].copy()

        recommendations = recommendations.drop_duplicates(
            subset=["productDisplayName"]
        )

    if len(recommendations) > 5:
        recommendations = recommendations.sample(
            n=5,
            random_state=None
        )

    return recommendations


# --------------------------------
# APPLICATION INTERFACE
# --------------------------------

st.title("👗 AI-Powered Fashion Recommendation System")

st.write(
    "Upload a clothing image and discover matching "
    "fashion recommendations using Artificial Intelligence."
)

st.divider()

st.subheader("📸 Upload Your Clothing Image")

uploaded_file = st.file_uploader(
    "Choose a clothing image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Clothing Image",
        width=350
    )

    with st.spinner("Analysing your clothing image..."):

        category, color, confidence = predict_clothing(
            image
        )

        recommendations = recommend_fashion(
            category,
            color
        )

    st.success("Clothing analysis completed!")

    st.subheader("🔍 AI Analysis Results")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Clothing Category",
            category
        )

    with col2:
        st.metric(
            "Detected Colour",
            color
        )

    with col3:
        st.metric(
            "Prediction Confidence",
            f"{confidence:.2f}%"
        )

    st.divider()

    st.subheader("✨ Recommended Fashion Products")

    if not recommendations.empty:

        for _, product in recommendations.iterrows():

            st.markdown(
                f"### {product['productDisplayName']}"
            )

            st.write(
                f"**Category:** {product['articleType']}"
            )

            st.write(
                f"**Colour:** {product['baseColour']}"
            )

            st.divider()

    else:
        st.info(
            "No matching recommendations were found. "
            "Try uploading another clothing image."
        )

else:
    st.info(
        "Upload a clothing image to start your AI fashion analysis."
    )

st.caption(
    "AI-Powered Fashion Recommendation System | "
    "CNN + OpenCV + Recommendation Engine"
)