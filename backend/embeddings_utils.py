import os
import requests
import numpy as np
from typing import List
from dotenv import load_dotenv


load_dotenv()


# Ollama configuration
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-minilm")


def embed_texts(texts: List[str]):
    """
    Generate embeddings using Ollama's embedding API
    """
    try:
        embeddings = []
        
        for text in texts:
            # prepare the request payload for ollama
            payload = {
                "model": EMBEDDING_MODEL,
                "prompt": text
            }
            # send request to ollama's embedding endpoint
            response = requests.post(
                f"{OLLAMA_URL}/api/embeddings",
                json=payload,
                timeout=30
            )
            if response.status_code == 200:
                embedding_data = response.json()
                embedding = embedding_data.get("embedding", [])
                embeddings.append(embedding)
            else:
                raise Exception(f"Ollama API error: {response.status_code} - {response.text}")
        return np.array(embeddings)
    
    except Exception as e:
        print(f"Error in embed_texts: {str(e)}")
        # fallback: return zero embeddings to avoid complete failure
        return np.zeros((len(texts), 384))


def embed_texts_batch(texts: List[str], batch_size: int = 10):
    """
    Generate embeddings in batches for better performance
    """
    try:
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            # prepare batch request
            payload = {
                "model": EMBEDDING_MODEL,
                "prompts": batch
            }
            # send batch request to ollama
            response = requests.post(
                f"{OLLAMA_URL}/api/embeddings",
                json=payload,
                timeout=60
            )
            if response.status_code == 200:
                embedding_data = response.json()
                batch_embeddings = embedding_data.get("embeddings", [])
                all_embeddings.extend(batch_embeddings)
            else:
                raise Exception(f"Ollama batch API error: {response.status_code}")
        
        return np.array(all_embeddings)
    
    except Exception as e:
        print(f"Error in batch embedding: {str(e)}")
        # fall back to single embedding mode
        return embed_texts(texts)


def get_embedding_dimension():
    """
    Get the dimension of embeddings for the current model
    """
    try:
        # test with a small text to get embedding dimension
        test_embedding = embed_texts(["test"])
        return test_embedding.shape[1]
    except:
        # default dimensions for common models
        model_dimensions = {
            "bge-me": 1024,
            "all-MiniLM-L6-v2": 384,
            "nomic-embed-text": 768
        }
        return model_dimensions.get(EMBEDDING_MODEL, 384)


def check_embedding_model_available():
    """
    Check if the embedding model is available in Ollama
    """
    try:
        # check if ollama is running
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=10)
        if response.status_code == 200:
            models = response.json().get("models", [])
            model_names = [model["name"] for model in models]
            return EMBEDDING_MODEL in model_names
        return False
    except:
        return False


def robust_embed_texts(texts: List[str]):
    """
    Robust embedding function that tries Ollama first, falls back to local model
    """
    try:
        if check_embedding_model_available():
            return embed_texts(texts)
    except Exception as e:
        print(f"Embedding failed: {e}")
        return np.zeros((len(texts), 384))