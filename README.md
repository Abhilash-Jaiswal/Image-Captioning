# Image Captioning with CNN + LSTM

This project builds an image caption generator that uses a deep learning pipeline to describe images in natural language. The model combines a CNN encoder based on DenseNet201 for visual feature extraction and an LSTM decoder for generating word-by-word captions.

The repository is designed around the Flickr8k dataset and includes a Streamlit web app for uploading images and viewing generated captions.

## 📸 Screenshots

### App Screenshot

![App Screenshot 1](img1.png)
![App Screenshot 2](img2.png)
![App Screenshot 3](img3.png)

## Project Description

Generate natural language descriptions of images using a deep learning model that combines a CNN encoder (DenseNet201) for visual feature extraction and an LSTM decoder for sequential text generation. This repository is built around the Flickr8k dataset.

## Features

- End-to-end image captioning pipeline using CNN + LSTM
- DenseNet201 as a pretrained visual feature extractor
- Memory-efficient data handling for training
- Word-by-word caption generation using an autoregressive decoding loop
- Training support with early stopping, checkpointing, and learning rate reduction

## Dataset

This project uses the Flickr8k dataset, which contains:

- 8,000 images
- 5 captions per image (around 40,000 captions total)

If you download the dataset separately, place the image files inside the Images folder and keep captions.txt at the repository root.

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

From the project root, run:

```bash
streamlit run main.py
```

This will launch the Streamlit app where you can upload an image and generate a caption.

## Project Files

- main.py - Streamlit web app for caption generation
- captions.txt - Caption data for the dataset
- MODELS/model.keras - Trained captioning model
- MODELS/feature_extractor.keras - Image feature extractor
- MODELS/tokenizer.pkl - Tokenizer used for text preprocessing

## Notes

Make sure the model files are present in the MODELS folder before running the app.
