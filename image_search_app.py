import streamlit as st
import torch
import pickle
import numpy as np
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from sklearn.metrics.pairwise import cosine_similarity
import os
from pathlib import Path
import pandas as pd
from tqdm import tqdm
import time

class ImageSearchEngine:
    def __init__(self, model_name="openai/clip-vit-base-patch32"):
        self.model_name = model_name
        self.model = None
        self.processor = None
        self.image_embeddings = {}
        self.image_paths = []
        self.embeddings_file = "image_embeddings.pkl"
        
    @st.cache_resource
    def load_model(_self):
        """Load CLIP model and processor"""
        _self.model = CLIPModel.from_pretrained(_self.model_name)
        _self.processor = CLIPProcessor.from_pretrained(_self.model_name)
        return _self.model, _self.processor
    
    def encode_image(self, image_path):
        """Encode a single image using CLIP"""
        try:
            image = Image.open(image_path).convert("RGB")
            inputs = self.processor(images=image, return_tensors="pt")
            
            with torch.no_grad():
                image_features = self.model.get_image_features(**inputs)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            
            return image_features.numpy().flatten()
        except Exception as e:
            st.error(f"Error encoding image {image_path}: {str(e)}")
            return None
    
    def encode_text(self, text):
        """Encode text query using CLIP"""
        inputs = self.processor(text=[text], return_tensors="pt", padding=True)
        
        with torch.no_grad():
            text_features = self.model.get_text_features(**inputs)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        return text_features.numpy().flatten()
    
    def process_images_folder(self, folder_path, progress_bar=None):
        """Process all images in a folder and save embeddings"""
        supported_formats = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        image_files = []
        
        for root, dirs, files in os.walk(folder_path):
            for file in files:
                if Path(file).suffix.lower() in supported_formats:
                    image_files.append(os.path.join(root, file))
        
        if not image_files:
            st.warning("No supported image files found in the specified folder.")
            return False
        
        self.image_embeddings = {}
        self.image_paths = []
        
        for i, image_path in enumerate(image_files):
            if progress_bar:
                progress_bar.progress((i + 1) / len(image_files))
            
            embedding = self.encode_image(image_path)
            if embedding is not None:
                self.image_embeddings[image_path] = embedding
                self.image_paths.append(image_path)
        
        self.save_embeddings()
        return True
    
    def save_embeddings(self):
        """Save embeddings to pickle file"""
        data = {
            'embeddings': self.image_embeddings,
            'paths': self.image_paths
        }
        with open(self.embeddings_file, 'wb') as f:
            pickle.dump(data, f)
    
    def load_embeddings(self):
        """Load embeddings from pickle file"""
        if os.path.exists(self.embeddings_file):
            with open(self.embeddings_file, 'rb') as f:
                data = pickle.load(f)
                self.image_embeddings = data['embeddings']
                self.image_paths = data['paths']
            return True
        return False
    
    def search_similar_images(self, query_text, top_k=5):
        """Search for similar images based on text query"""
        if not self.image_embeddings:
            return []
        
        query_embedding = self.encode_text(query_text)
        
        similarities = []
        for image_path, image_embedding in self.image_embeddings.items():
            similarity = cosine_similarity(
                query_embedding.reshape(1, -1),
                image_embedding.reshape(1, -1)
            )[0][0]
            similarities.append((image_path, similarity))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]

def main():
    st.set_page_config(
        page_title="Image Search with CLIP",
        page_icon="🔍",
        layout="wide"
    )
    
    st.title("🔍 Image Search with CLIP")
    st.markdown("Search through your image collection using natural language descriptions!")
    
    if 'search_engine' not in st.session_state:
        st.session_state.search_engine = ImageSearchEngine()
    
    search_engine = st.session_state.search_engine
    
    with st.sidebar:
        st.header("Setup")
        
        if st.button("Load CLIP Model"):
            with st.spinner("Loading CLIP model..."):
                search_engine.load_model()
            st.success("Model loaded successfully!")
        
        st.subheader("Image Processing")
        
        folder_path = st.text_input(
            "Image Folder Path",
            placeholder="Enter path to your images folder",
            help="Path to folder containing images to search through"
        )
        
        if st.button("Process Images") and folder_path:
            if not os.path.exists(folder_path):
                st.error("Folder path does not exist!")
            else:
                with st.spinner("Processing images..."):
                    progress_bar = st.progress(0)
                    success = search_engine.process_images_folder(folder_path, progress_bar)
                    if success:
                        st.success(f"Successfully processed {len(search_engine.image_paths)} images!")
                    else:
                        st.error("Failed to process images.")
        
        if st.button("Load Existing Embeddings"):
            if search_engine.load_embeddings():
                st.success(f"Loaded embeddings for {len(search_engine.image_paths)} images!")
            else:
                st.warning("No existing embeddings found.")
    
    if search_engine.model is None:
        st.info("👆 Please load the CLIP model first using the sidebar.")
        return
    
    if not search_engine.image_embeddings:
        st.info("👆 Please process some images or load existing embeddings first.")
        return
    
    st.header("Search Images")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        query = st.text_input(
            "Search Query",
            placeholder="e.g., 'a cat sitting on a chair', 'mountain landscape', 'person with red shirt'",
            help="Describe what you're looking for in natural language"
        )
    
    with col2:
        top_k = st.number_input("Number of Results", min_value=1, max_value=20, value=5)
    
    if st.button("Search", type="primary") and query:
        with st.spinner("Searching..."):
            results = search_engine.search_similar_images(query, top_k)
        
        if results:
            st.subheader(f"Search Results for: '{query}'")
            
            cols = st.columns(min(3, len(results)))
            
            for idx, (image_path, similarity) in enumerate(results):
                col_idx = idx % 3
                
                with cols[col_idx]:
                    try:
                        image = Image.open(image_path)
                        st.image(
                            image,
                            caption=f"Similarity: {similarity:.3f}",
                            use_column_width=True
                        )
                        st.text(os.path.basename(image_path))
                        
                        with st.expander("Full path"):
                            st.code(image_path)
                            
                    except Exception as e:
                        st.error(f"Could not display image: {str(e)}")
        else:
            st.warning("No results found.")
    
    with st.expander("ℹ️ How it works"):
        st.markdown("""
        This application uses OpenAI's CLIP (Contrastive Language-Image Pre-training) model to:
        
        1. **Encode Images**: Convert each image in your folder to a high-dimensional vector representation
        2. **Store Embeddings**: Save these vectors for fast similarity search
        3. **Text-to-Image Search**: Convert your text query to the same vector space
        4. **Find Similarities**: Use cosine similarity to find the most relevant images
        
        **Supported formats**: JPG, JPEG, PNG, BMP, TIFF, WebP
        """)

if __name__ == "__main__":
    main()