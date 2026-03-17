# import streamlit as st
# import numpy as np
# import os
# from PIL import Image
# from tensorflow.keras.models import load_model
# from tensorflow.keras.preprocessing.image import img_to_array

# # Load saved models
# model_fruit = load_model("model_species.h5")
# model_condition = load_model("model_fruit_condition.h5")

# # Dynamically load class names
# train_fruit_dir = "data/train"  # Adjust path if necessary
# train_condition_dir = "cond_data/train"  # Adjust if condition data is in a separate folder

# fruit_classes = sorted(os.listdir(train_fruit_dir))  # Get all fruit types dynamically
# condition_classes = sorted(os.listdir(train_condition_dir))  # Get all condition types dynamically

# # Map raw condition labels to display labels
# condition_display_map = {
#     "Formalin-mixed": "Artificial",
#     "Fresh": "Natural",
#     "Rotten": "Rotten"
# }

# # Function for loading and preprocessing image
# def load_and_preprocess_image(uploaded_file, target_size=(224, 224)):
#     """Load and preprocess the uploaded image."""
#     image_file = Image.open(uploaded_file).convert("RGB")
#     image_resized = image_file.resize(target_size)
#     image_array = img_to_array(image_resized)
#     image_array = np.expand_dims(image_array, axis=0) / 255.0  # Normalize the image
#     return image_array

# # Function to predict the fruit type
# def predict_fruit(image_array, model_fruit, fruit_classes):
#     """Predict the fruit type."""
#     fruit_pred = model_fruit.predict(image_array)
#     fruit_label = fruit_classes[np.argmax(fruit_pred)]
#     return fruit_label, fruit_pred

# # Function to predict the condition of the fruit
# def predict_condition(image_array, model_condition, condition_classes):
#     """Predict the condition of the fruit."""
#     condition_pred = model_condition.predict(image_array)
#     condition_label = condition_classes[np.argmax(condition_pred)]
#     return condition_label, condition_pred

# # Function to get class probabilities
# def get_class_probabilities(predictions, classes):
#     """Get class probabilities as a dictionary."""
#     return {classes[i]: float(predictions[0][i]) for i in range(len(classes))}

# # Streamlit UI setup
# st.title("🍎 Fruit Classifier & Condition Detector")
# st.write("Upload an image to classify the *fruit type* and *condition* (Natural, Rotten, Artificial).")

# # Image upload
# uploaded_file = st.file_uploader("Choose a fruit image...", type=["jpg", "jpeg", "png"])

# if uploaded_file:
#     # Preprocess image
#     image_array = load_and_preprocess_image(uploaded_file)

#     # Predict fruit species
#     fruit_label, fruit_pred = predict_fruit(image_array, model_fruit, fruit_classes)

#     # Predict condition
#     condition_label, condition_pred = predict_condition(image_array, model_condition, condition_classes)

#     # Display Results
#     st.image(uploaded_file, caption="Uploaded Image", use_column_width=True)
#     st.markdown(f"### 🧠 Predicted Fruit: {fruit_label}")
#     st.markdown(f"### 🍌 Predicted Condition: {condition_display_map[condition_label]}")

#     # Prediction probabilities
#     fruit_probs = get_class_probabilities(fruit_pred, fruit_classes)
#     condition_probs = get_class_probabilities(condition_pred, condition_classes)

#     st.subheader("Prediction Probabilities:")
#     st.write(f"Fruit Prediction Probabilities: {fruit_probs}")
#     st.write(f"Condition Prediction Probabilities: {condition_probs}")

#     # Optionally display confidence bar charts
#     st.subheader("Prediction Confidence:")
#     st.bar_chart(fruit_pred[0])
#     st.bar_chart(condition_pred[0])
import streamlit as st
import numpy as np
import os
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
import cv2

# Load saved models
model_fruit = load_model("model_species.h5")
model_condition = load_model("model_fruit_condition.h5")

# Load pre-trained MobileNetV2 for general object detection
@st.cache_resource
def load_pretrained_model():
    return MobileNetV2(weights='imagenet')

# Confidence thresholds
FRUIT_THRESHOLD = 0.5  # Lower threshold for fruit detection
CONDITION_THRESHOLD = 0.7  # Higher threshold for condition/species detection

# Dynamically load class names
train_fruit_dir = "data/train"
train_condition_dir = "cond_data/train"

fruit_classes = sorted(os.listdir(train_fruit_dir))
condition_classes = sorted(os.listdir(train_condition_dir))

# Map raw condition labels to display labels
condition_display_map = {
    "Formalin-mixed": "Artificial",
    "Fresh": "Natural",
    "Rotten": "Rotten"
}

# Image preprocessing
def load_and_preprocess_image(uploaded_file, target_size=(224, 224)):
    image_file = Image.open(uploaded_file).convert("RGB")
    image_resized = image_file.resize(target_size)
    image_array = img_to_array(image_resized)
    image_array = np.expand_dims(image_array, axis=0) / 255.0
    return image_array

# Check if image contains fruit-like objects using pre-trained model
def is_fruit_image(uploaded_file):
    """Use MobileNetV2 to detect if image contains fruit-related objects"""
    pretrained_model = load_pretrained_model()

    # Load and preprocess for MobileNetV2
    image = Image.open(uploaded_file).convert("RGB")
    image_resized = image.resize((224, 224))
    image_array = img_to_array(image_resized)
    image_array = np.expand_dims(image_array, axis=0)
    image_array = preprocess_input(image_array)

    # Get predictions
    predictions = pretrained_model.predict(image_array)
    decoded = decode_predictions(predictions, top=5)[0]

    # ImageNet fruit-related classes
    fruit_keywords = ['orange', 'lemon', 'banana', 'apple', 'strawberry', 'pineapple',
                      'pomegranate', 'fig', 'granny_smith', 'bell_pepper', 'cucumber',
                      'zucchini', 'acorn_squash', 'butternut_squash']

    # Check if any top prediction is fruit-related
    for class_id, class_name, confidence in decoded:
        if any(keyword in class_name.lower() for keyword in fruit_keywords):
            return True, decoded

    return False, decoded

# Predict with threshold check and validation
def predict_with_threshold(image_array, model, class_list, threshold):
    prediction = model.predict(image_array)
    max_prob = np.max(prediction)
    pred_index = np.argmax(prediction)

    # Check each class probability individually for valid range
    for i, prob in enumerate(prediction[0]):
        if prob < 0 or prob > 1.0:
            return "Invalid", prediction

    # Check if probabilities sum to approximately 1.0 (valid softmax output)
    prob_sum = np.sum(prediction[0])
    if prob_sum < 0.99 or prob_sum > 1.01:
        return "Invalid", prediction

    # Check for suspicious exact 1.0 or 0.0 probabilities (non-fruit images)
    # Count how many classes have exactly 0.0 or 1.0
    exact_values = sum(1 for prob in prediction[0] if prob == 0.0 or prob == 1.0)
    if exact_values >= len(prediction[0]) - 1:
        # If all but one class have exact 0.0, likely invalid input
        return "Invalid", prediction

    # Check if prediction meets threshold
    if max_prob >= threshold:
        return class_list[pred_index], prediction
    else:
        return "Unknown", prediction

# Get prediction probabilities as dict
def get_class_probabilities(predictions, classes):
    return {classes[i]: float(predictions[0][i]) for i in range(len(classes))}

# Streamlit UI
st.title("🍎 Fruit Classifier & Condition Detector")
st.write("Upload an image to classify the *fruit type* and *condition* (Natural, Rotten, Artificial).")

uploaded_file = st.file_uploader("Choose a fruit image...", type=["jpg", "jpeg", "png"])

if uploaded_file:
    # Show image first
    st.image(uploaded_file, caption="Uploaded Image", use_column_width=True)

    # Step 1: Check if image contains fruit using pre-trained model
    st.write("🔍 Running pre-detection analysis...")
    is_fruit, pretrained_predictions = is_fruit_image(uploaded_file)

    st.subheader("Pre-trained Model Detection (ImageNet):")
    st.write("Top 5 predictions:")
    for class_id, class_name, confidence in pretrained_predictions:
        st.write(f"  {class_name}: {confidence:.4f}")

    # If not detected as fruit by pre-trained model, stop here
    if not is_fruit:
        st.error("### ⚠️ No Fruit Detected")
        st.info("The pre-trained model did not detect any fruit-like objects in this image. Please upload an image containing a fruit.")
    else:
        # Step 2: Proceed with fruit classification
        st.success("✅ Fruit-like object detected! Proceeding with classification...")

        # Preprocess for custom models
        image_array = load_and_preprocess_image(uploaded_file)

        # Predictions
        fruit_label, fruit_pred = predict_with_threshold(image_array, model_fruit, fruit_classes, FRUIT_THRESHOLD)
        condition_label, condition_pred = predict_with_threshold(image_array, model_condition, condition_classes, CONDITION_THRESHOLD)

        # Get probabilities for display
        fruit_probs = get_class_probabilities(fruit_pred, fruit_classes)
        condition_probs = get_class_probabilities(condition_pred, condition_classes)

        # Show max probabilities for debugging
        max_fruit_prob = np.max(fruit_pred)
        max_condition_prob = np.max(condition_pred)
        fruit_sum = np.sum(fruit_pred[0])
        condition_sum = np.sum(condition_pred[0])

        st.subheader("Debug Info:")
        st.write(f"Max Fruit Probability: {max_fruit_prob:.4f} (Threshold: {FRUIT_THRESHOLD})")
        st.write(f"Fruit Probabilities Sum: {fruit_sum:.4f}")
        st.write(f"Max Condition Probability: {max_condition_prob:.4f} (Threshold: {CONDITION_THRESHOLD})")
        st.write(f"Condition Probabilities Sum: {condition_sum:.4f}")

        # Detailed class probabilities
        st.write("\n**Individual Fruit Class Probabilities:**")
        for class_name, prob in fruit_probs.items():
            st.write(f"  {class_name}: {prob:.6f}")

        st.write("\n**Individual Condition Class Probabilities:**")
        for class_name, prob in condition_probs.items():
            st.write(f"  {class_name}: {prob:.6f}")

        # Display predictions
        if fruit_label == "Invalid" or condition_label == "Invalid":
            st.error("### ⚠️ Invalid Image Data")
            st.info("The model returned invalid probabilities. This image may be corrupted or incompatible.")
        elif fruit_label == "Unknown":
            st.error("### ⚠️ No Fruit Detected")
            st.info("This image does not appear to be a fruit. Please upload an image containing one of the trained fruits.")
        else:
            st.markdown(f"### 🧠 Predicted Fruit: {fruit_label}")

            if condition_label == "Unknown":
                st.warning("### ⚠️ Could not determine the condition of the fruit confidently.")
            else:
                st.markdown(f"### 🍌 Predicted Condition: {condition_display_map.get(condition_label, condition_label)}")

        # Show probabilities
        st.subheader("Prediction Probabilities:")
        st.write(f"Fruit Prediction Probabilities: {fruit_probs}")
        st.write(f"Condition Prediction Probabilities: {condition_probs}")

        st.subheader("Prediction Confidence:")
        st.bar_chart(fruit_pred[0])
        st.bar_chart(condition_pred[0])
