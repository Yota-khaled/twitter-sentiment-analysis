import streamlit as st
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch
import numpy as np
import json
import os


# Load Model & Tokenizer
MODEL_PATH = r"C:\Users\Ayakhaled\Downloads\segmentation_analysis_model" 
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)


# Load Label Map
label_map_path = os.path.join(MODEL_PATH, "label_map.json")
if os.path.exists(label_map_path):
    with open(label_map_path, "r") as f:
        label_map = json.load(f)
    label_names = [label_map[str(i)] for i in range(len(label_map))]
else:
    st.error("⚠️ label_map.json not found in the model directory!")
    st.stop()

# Icons & Colors 
label_icons = {
    "Negative": "😡",
    "Neutral": "😐",
    "Positive": "😊",
    "Irrelevant": "❓"
}
label_colors = {
    "Negative": "#FF4B4B",
    "Neutral": "#C0C0C0",
    "Positive": "#4CAF50",
    "Irrelevant": "#9C27B0"
}

# Page Configuration
st.set_page_config(
    page_title="Sentiment Analysis App",
    page_icon="💬",
    layout="centered"
)

# Custom CSS Styling
st.markdown("""
    <style>
    .main {
        background-color: #898989;
    }
    .stTextArea textarea {
        background-color: 898989;
        border: 2px solid #CED4DA;
        border-radius: 10px;
        font-size: 16px;
    }
    .title {
        text-align: center;
        font-size: 35px !important;
        color: #FAF9EE;
        font-weight: bold;
    }
    .subtitle {
        text-align: center;
        font-size: 18px;
        color: #EEEEEE;
        margin-bottom: 30px;
    }
    </style>
""", unsafe_allow_html=True)


# App Title
st.markdown('<p class="title">💬 Sentiment Analysis App</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Enter any text below and get instant sentiment classification</p>', unsafe_allow_html=True)


# Text Input
user_input = st.text_area("✏️ Enter your text here:", height=150, placeholder="Type something...")

if st.button("🔍 Analyze Sentiment"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter some text before analysis.")
    else:
        # Tokenize Input
        inputs = tokenizer(
            user_input,
            add_special_tokens=True,
            max_length=128,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        # Model Prediction
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=1).numpy()[0]
            pred_class = np.argmax(probs)

        # Display Result
        sentiment = label_names[pred_class]
        icon = label_icons.get(sentiment, "❓")
        color = label_colors.get(sentiment, "#000000")

        st.markdown(f"### 🎯 Predicted Sentiment: <span style='color:{color}; font-weight:bold;'>{icon} {sentiment}</span>", unsafe_allow_html=True)

        # Probability Bars
        st.markdown("### 📊 Classification Probabilities")
        for i, label in enumerate(label_names):
            icon = label_icons.get(label, "❓")
            st.write(f"{icon} {label}: **{probs[i]:.2%}**")
