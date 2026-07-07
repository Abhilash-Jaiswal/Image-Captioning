import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model
import pickle


@st.cache_resource
def load_caption_model(model_path):
    return load_model(model_path)


@st.cache_resource
def load_feature_extractor(extractor_path):
    return load_model(extractor_path)


@st.cache_resource
def load_tokenizer(tokenizer_path):
    with open(tokenizer_path, "rb") as f:
        return pickle.load(f)


def preprocess_image(image: Image.Image, img_size: int = 224):
    image = image.resize((img_size, img_size))
    array = np.array(image).astype("float32") / 255.0
    return np.expand_dims(array, axis=0)


def generate_caption(image: Image.Image, caption_model, feature_extractor, tokenizer, max_length: int = 34, img_size: int = 224):
    image_input = preprocess_image(image, img_size)
    image_features = feature_extractor.predict(image_input, verbose=0)

    in_text = "startseq"
    for _ in range(max_length):
        sequence = tokenizer.texts_to_sequences([in_text])[0]
        sequence = pad_sequences([sequence], maxlen=max_length)
        yhat = caption_model.predict([image_features, sequence], verbose=0)
        yhat_index = np.argmax(yhat)
        word = tokenizer.index_word.get(yhat_index, None)
        if word is None or word == "endseq":
            break
        in_text += " " + word

    return in_text.replace("startseq", "").replace("endseq", "").strip()


def main():
    st.set_page_config(
        page_title="Image Caption Generator",
        page_icon="🖼️",
        layout="centered",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
        body {
            background: #e5efff;
        }
        .stApp {
            background: linear-gradient(180deg, #dbe9ff 0%, #f6fbff 100%);
            color: #0f172a;
            min-height: 100vh;
        }
        .block-container {
            padding: 2rem 2rem 2rem 2rem;
            border-radius: 1.2rem;
            background: rgba(255, 255, 255, 0.95);
            box-shadow: 0 18px 60px rgba(15, 23, 42, 0.08);
        }
        .stButton>button {
            background-color: #1d4ed8;
            color: white;
            border-radius: 12px;
            padding: 0.8rem 1.2rem;
            border: none;
        }
        .stButton>button:hover {
            background-color: #1e40af;
            color: white;
        }
        .stMarkdown, .css-1d391kg {
            color: #0f172a;
        }
        .stImage {
            border-radius: 1rem;
            box-shadow: 0 14px 40px rgba(15, 23, 42, 0.08);
        }
        h1, h2, h3 {
            color: #0f172a;
        }
        .css-14xtw13.e1fqkh3o3 {
            color: #0f172a;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("Image Caption Generator")
    st.markdown(
        "Upload an image and generate a natural-language caption using a pretrained CNN + LSTM pipeline."
    )

    with st.expander("About this model", expanded=True):
        st.markdown(
            """
            - **Encoder**: DenseNet201 extracts visual features from input images.
            - **Decoder**: LSTM generates captions word-by-word using a sequence model.
            - **Saved models**: `MODELS/model.keras`, `MODELS/feature_extractor.keras`, and `MODELS/tokenizer.pkl`.
            - **Dataset**: Flickr8k image captioning dataset.
            """
        )

    st.divider()

    col1, col2 = st.columns([1, 1])

    with col1:
        uploaded_image = st.file_uploader(
            "Choose an image to caption",
            type=["jpg", "jpeg", "png"],
            help="Upload a photo and the model will generate a descriptive caption.",
        )

        if uploaded_image is not None:
            image = Image.open(uploaded_image).convert("RGB")
            st.image(image, caption="Uploaded image", use_column_width=True, clamp=True)

            model_path = "MODELS/model.keras"
            tokenizer_path = "MODELS/tokenizer.pkl"
            feature_extractor_path = "MODELS/feature_extractor.keras"

            try:
                caption_model = load_caption_model(model_path)
                feature_extractor = load_feature_extractor(feature_extractor_path)
                tokenizer = load_tokenizer(tokenizer_path)

                with st.spinner("Generating caption..."):
                    caption = generate_caption(image, caption_model, feature_extractor, tokenizer)

                st.markdown("### Generated caption")
                st.success(f"{caption}")
            except FileNotFoundError as error:
                st.error(f"Missing model files: {error}")
                st.write(
                    "Make sure the saved models are available in `MODELS/model.keras`, `MODELS/feature_extractor.keras`, and `MODELS/tokenizer.pkl`."
                )

    with col2:
        st.markdown("### How it works")
        st.markdown(
            """
            This app uses a two-stage image captioning pipeline:
            1. A CNN encoder converts the image into a dense feature vector.
            2. An LSTM decoder generates the caption one word at a time.
            """
        )
        st.markdown("### Tips for best results")
        st.write(
            "- Upload a clear photo with one or two main objects.\n"
            "- Larger images give better feature extraction after resizing.\n"
            "- Supported image types: JPG, JPEG, PNG."
        )

    st.markdown("---")
    st.markdown(
        "Built with Keras, TensorFlow, and Streamlit for professional image captioning experiments."
    )

# vwm

if __name__ == "__main__":
    main()
