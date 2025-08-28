# Image Search with CLIP

A Streamlit web application that uses OpenAI's CLIP model to search through image collections using natural language descriptions.

## Features

- **CLIP Model Integration**: Uses pre-trained CLIP model from Hugging Face
- **Image Encoding**: Processes entire image folders and creates embeddings
- **Persistent Storage**: Saves embeddings to pickle files for fast loading
- **Text-to-Image Search**: Search images using natural language queries
- **Interactive GUI**: Clean Streamlit interface with progress tracking
- **Multiple Formats**: Supports JPG, JPEG, PNG, BMP, TIFF, WebP

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

1. Run the application:
```bash
streamlit run image_search_app.py
```

2. In the web interface:
   - Click "Load CLIP Model" to initialize the model
   - Enter your image folder path
   - Click "Process Images" to encode all images
   - Enter search queries like "a cat sitting on a chair" or "mountain landscape"
   - View similar images with similarity scores

## How It Works

1. **Image Processing**: The app walks through your image folder and encodes each image using CLIP
2. **Embedding Storage**: Image embeddings are saved to `image_embeddings.pkl` for reuse
3. **Text Encoding**: Your search query is encoded using the same CLIP model
4. **Similarity Search**: Cosine similarity finds the most relevant images
5. **Results Display**: Shows top-k most similar images with scores

## Example Queries

- "a person wearing a red shirt"
- "sunset over mountains"
- "cat sleeping on a couch"
- "car parked on street"
- "flowers in a garden"

The model understands both objects, scenes, colors, actions, and spatial relationships.