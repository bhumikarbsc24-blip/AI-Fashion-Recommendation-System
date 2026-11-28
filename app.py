import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import cv2
import pickle
from PIL import Image, ImageOps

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

    data = pd.read_csv(
        "fashion_recommendation_data.csv"
    )

    return model, encoder, data


try:
    fashion_model, label_encoder, recommendation_data = load_files()

    # Verify model and encoder
    if fashion_model.output_shape[-1] != len(label_encoder.classes_):
        st.error("Model output classes do not match the label encoder.")
        st.stop()

    st.sidebar.title("Model Verification")
    st.sidebar.write(
        "CNN Output Classes:",
        fashion_model.output_shape[-1]
    )
    st.sidebar.write(
        "Encoder Categories:",
        len(label_encoder.classes_)
    )
    st.sidebar.write(
        "Recommendation Products:",
        len(recommendation_data)
    )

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

    # Resize image to model input size
    resized_image = image.resize((96, 96))

    # Convert image into NumPy array
    image_array = np.array(
        resized_image
    ).astype("float32")

    # Normalize pixel values
    image_array = image_array / 255.0

    # Add batch dimension
    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    # Get model predictions
    predictions = fashion_model.predict(
        image_array,
        verbose=0
    )[0]

    # Find top 5 predictions
    top_indices = np.argsort(
        predictions
    )[-5:][::-1]

    top_predictions = []

    for index in top_indices:

        top_predictions.append({
            "Category": label_encoder.classes_[index],
            "Confidence": round(
                float(predictions[index] * 100),
                2
            )
        })

    # Best prediction
    predicted_index = top_indices[0]

    category = label_encoder.inverse_transform(
        [predicted_index]
    )[0]

    confidence = float(
        predictions[predicted_index] * 100
    )

    # Detect clothing colour
    color = detect_clothing_color(image)

    return category, color, confidence, top_predictions


# --------------------------------
# COLOUR COMBINATIONS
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


# --------------------------------
# RECOMMENDATION CATEGORIES
# --------------------------------

recommendation_categories = {

    "Clothing": [
        "Jeans",
        "Shirts",
        "Tshirts",
        "Tops",
        "Kurtas",
        "Kurtis",
        "Dresses",
        "Sarees",
        "Skirts",
        "Shorts",
        "Trousers",
        "Leggings",
        "Jackets",
        "Sweatshirts",
        "Sweaters",
        "Tunics",
        "Jumpsuit",
        "Blazers",
        "Lehenga Choli",
        "Kurta Sets"
    ],

    "Footwear": [
        "Casual Shoes",
        "Sports Shoes",
        "Formal Shoes",
        "Heels",
        "Sandals",
        "Flats",
        "Flip Flops",
        "Sports Sandals",
        "Booties"
    ],

    "Accessories": [
        "Handbags",
        "Backpacks",
        "Watches",
        "Sunglasses",
        "Belts",
        "Wallets",
        "Clutches",
        "Jewellery Set",
        "Earrings",
        "Necklace and Chains",
        "Bracelet",
        "Bangle",
        "Rings",
        "Scarves",
        "Stoles",
        "Dupatta",
        "Caps",
        "Hats"
    ]

}


# --------------------------------
# FASHION RECOMMENDATION ENGINE
# --------------------------------

def recommend_fashion(
    selected_categories,
    color,
    number_of_recommendations=5
):

    matching_colors = color_combinations.get(
        color,
        []
    )

    # Filter selected categories
    recommendations = recommendation_data[
        recommendation_data["articleType"].isin(
            selected_categories
        )
    ].copy()

    # Prefer complementary colours
    color_matched = recommendations[
        recommendations["baseColour"]
        .fillna("")
        .str.strip()
        .str.title()
        .isin(matching_colors)
    ].copy()

    # If no complementary colours are found,
    # use all products from selected categories
    if not color_matched.empty:
        recommendations = color_matched

    # Remove duplicate products
    recommendations = recommendations.drop_duplicates(
        subset=["productDisplayName"]
    )

    # Randomly select products
    if not recommendations.empty:

        recommendations = recommendations.sample(
            n=min(
                number_of_recommendations,
                len(recommendations)
            )
        )

    return recommendations


# --------------------------------
# APPLICATION INTERFACE
# --------------------------------

st.title("👗 AI-Powered Fashion Recommendation System")

st.write(
    "Discover your style with Artificial Intelligence. "
    "Upload an outfit and find matching fashion products."
)

st.divider()


# --------------------------------
# IMAGE UPLOAD
# --------------------------------

st.subheader("📸 Upload Your Outfit")

uploaded_file = st.file_uploader(
    "Choose your clothing image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file)

        # Correct image orientation
        image = ImageOps.exif_transpose(image).convert("RGB")

    except Exception as e:

        st.error(f"Unable to read the uploaded image: {e}")
        st.stop()

    st.image(
        image,
        caption="Your Uploaded Outfit",
        width=350
    )

    # --------------------------------
    # AI ANALYSIS
    # --------------------------------

    with st.spinner("Analysing your outfit..."):

        try:

            category, color, confidence, top_predictions = predict_clothing(
                image
            )

        except Exception as e:

            st.error(f"Prediction failed: {e}")
            st.stop()

    st.success("Outfit analysis completed!")

    # --------------------------------
    # AI ANALYSIS RESULTS
    # --------------------------------

    st.subheader("🔍 AI Analysis Results")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Predicted Category",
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

    # --------------------------------
    # TOP 5 PREDICTIONS
    # --------------------------------

    with st.expander("View Top 5 AI Predictions"):

        st.write(
            "These are the five categories the CNN considers most likely."
        )

        prediction_table = pd.DataFrame(
            top_predictions
        )

        st.dataframe(
            prediction_table,
            hide_index=True,
            use_container_width=True
        )

    st.divider()

    # --------------------------------
    # CATEGORY SELECTION
    # --------------------------------

    st.subheader(
        "✨ What Would You Like Recommendations For?"
    )

    st.write(
        "Select one or more categories to find products "
        "that match your uploaded outfit."
    )

    selected_categories = []

    category_columns = st.columns(3)

    available_dataset_categories = set(
        recommendation_data["articleType"].dropna().unique()
    )

    for index, (group, categories) in enumerate(
        recommendation_categories.items()
    ):

        with category_columns[index]:

            st.markdown(f"#### {group}")

            available_categories = [
                item for item in categories
                if item in available_dataset_categories
            ]

            selected = st.multiselect(
                f"Select {group.lower()}",
                options=available_categories,
                key=f"select_{group}"
            )

            selected_categories.extend(selected)

    st.divider()

    # --------------------------------
    # NUMBER OF RECOMMENDATIONS
    # --------------------------------

    st.subheader("⚙️ Recommendation Settings")

    number_of_recommendations = st.slider(
        "Number of products to recommend",
        min_value=1,
        max_value=20,
        value=5
    )

    # --------------------------------
    # GENERATE RECOMMENDATIONS
    # --------------------------------

    if st.button(
        "✨ Generate My Recommendations",
        type="primary",
        use_container_width=True
    ):

        if not selected_categories:

            st.warning(
                "Please select at least one recommendation category."
            )

        else:

            with st.spinner(
                "Finding matching fashion products..."
            ):

                recommendations = recommend_fashion(
                    selected_categories,
                    color,
                    number_of_recommendations
                )

            st.subheader("🛍️ Your Fashion Recommendations")

            st.write(
                f"Selected categories: "
                f"{', '.join(selected_categories)}"
            )

            if not recommendations.empty:

                st.success(
                    f"Found {len(recommendations)} matching products!"
                )

                for index, product in recommendations.iterrows():

                    with st.container(border=True):

                        st.markdown(
                            f"### {product['productDisplayName']}"
                        )

                        col1, col2 = st.columns(2)

                        with col1:
                            st.write(
                                f"**Category:** {product['articleType']}"
                            )

                        with col2:
                            st.write(
                                f"**Colour:** {product['baseColour']}"
                            )

            else:

                st.info(
                    "No products were found in your selected categories."
                )


# --------------------------------
# FOOTER
# --------------------------------

else:

    st.info(
        "👆 Upload a clothing image to begin your fashion analysis."
    )

st.divider()

st.caption(
    "AI-Powered Fashion Recommendation System | "
    "CNN + OpenCV + Intelligent Recommendation Engine"
)
