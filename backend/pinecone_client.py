import os
from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv
from embeddings_utils import get_embedding_dimension

load_dotenv()

pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

def get_index():
    index_name = os.getenv("PINECONE_INDEX", "assignment")
    
    # correct dimension from the embedding model
    embedding_dimension = get_embedding_dimension()
    
    # check if index exists, create if not
    existing_indexes = [index.name for index in pc.list_indexes()]
    
    if index_name not in existing_indexes:
        print(f"Creating new index '{index_name}' with dimension {embedding_dimension}")
        pc.create_index(
            name=index_name,
            dimension=embedding_dimension,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )
    
    return pc.Index(index_name)

def delete_index():
    """Delete the existing index (use with caution)"""
    index_name = os.getenv("PINECONE_INDEX", "assignment")
    existing_indexes = [index.name for index in pc.list_indexes()]
    
    if index_name in existing_indexes:
        pc.delete_index(index_name)
        print(f"Deleted index: {index_name}")
    else:
        print(f"Index '{index_name}' does not exist")

def recreate_index():
    """Recreate the index with correct dimensions"""
    delete_index()
    return get_index()
