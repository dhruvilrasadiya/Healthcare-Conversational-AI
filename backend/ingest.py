import os
import uuid
from typing import List, Tuple, Dict
from langchain.document_loaders import UnstructuredPDFLoader, TextLoader, Docx2txtLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from embeddings_utils import embed_texts
from pinecone_client import get_index
from PyPDF2 import PdfReader
import docx2txt


STORAGE_DIR = os.path.join(os.getcwd(), "storage")
os.makedirs(STORAGE_DIR, exist_ok=True)


def load_file(path: str) -> List[Dict]:
    """Load a file and return a list of documents with 'page_content' and 'metadata'."""
    path = os.path.abspath(path)
    ext = os.path.splitext(path)[-1].lower()
    docs = []

    if ext == ".pdf":
        reader = PdfReader(path)
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            docs.append({"page_content": text, "metadata": {"source": path, "page": i + 1}})

    elif ext == ".docx":
        text = docx2txt.process(path)
        docs.append({"page_content": text, "metadata": {"source": path}})

    elif ext == ".txt":
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        docs.append({"page_content": text, "metadata": {"source": path}})

    else:
        raise ValueError(f"Unsupported file type: {ext}")

    return docs


def chunk_documents(docs, chunk_size=1000, chunk_overlap=150):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = []
    for d in docs:
        pieces = splitter.split_text(d["page_content"])
        for i, p in enumerate(pieces):
            chunks.append({
                "content": p,
                "meta": {
                    "source": getattr(d, "metadata", {}).get("source", "unknown"),
                    "chunk": i,
                },
            })
    return chunks


def ingest_file(filepath: str, namespace: str = None):
    """Load, chunk, embed, and upsert into Pinecone. Returns document id."""
    docs = load_file(filepath)
    chunks = chunk_documents(docs)
    texts = [c["content"] for c in chunks]
    vectors = embed_texts(texts)

    index = get_index()
    if namespace is None:
        namespace = str(uuid.uuid4())

    to_upsert = []
    for i, vec in enumerate(vectors):
        _id = f"{namespace}::{i}"
        meta = chunks[i]["meta"]
        meta.update({"text": texts[i], "filename": os.path.basename(filepath)})
        to_upsert.append((_id, vec.tolist(), meta))

    # pinecone upsert in batches
    batch_size = 100
    for i in range(0, len(to_upsert), batch_size):
        batch = to_upsert[i : i + batch_size]
        index.upsert(vectors=batch)

    return namespace