# Healthcare Conversational AI

A medical document question-answering system that allows you to upload healthcare documents and ask questions about their content using Retrieval-Augmented Generation (RAG) with Ollama and Pinecone.

## Features

- Upload medical documents (PDF, TXT, DOCX)
- Chat interface for asking questions about your documents
- Semantic search using embeddings
- Specialized medical AI responses
- Source attribution for answers

## Architecture

- **Backend**: FastAPI server with Pinecone vector database
- **Frontend**: Streamlit web interface
- **Embeddings**: Ollama embedding models
- **LLM**: Medical-focused language model (MedExpert)
- **Vector Store**: Pinecone for efficient similarity search

## Prerequisites

- Python 3.8+
- Ollama installed locally
- Pinecone account and API key

## Installation & Setup

### 1. Clone the repository and install dependencies

```bash
git clone <your-repo-url>
cd healthcare-conversational-ai
pip install -r requirements.txt
```

### 2. Set up environment variables
Create a .env file in the root directory:
```
OLLAMA_URL=http://localhost:11434
OLLAMA_MODEL=OussamaELALLAM/MedExpert
EMBEDDING_MODEL=all-minilm
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_INDEX=pinecone_index
BACKEND_URL=http://localhost:8000
```

### 3. Download and set up the Ollama model

```
# Pull the medical model
ollama pull OussamaELALLAM/MedExpert
```
```
# Pull the embedding model (if different from default)
ollama pull all-minilm
```

### 4. Set up Pinecone database

Create a Pinecone account at https://www.pinecone.io/
Get your API key from the Pinecone console
The application will automatically create the index when first run

## Running the Application

### 1. Start the Ollama service (if not already running)
```bash 
ollama serve
```

### 2. Start the FastAPI backend server
```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```
The backend will be available at http://localhost:8000

### 3. Start the Streamlit frontend (in a new terminal)
```bash 
streamlit run streamlit_app.py
```
The frontend will be available at http://localhost:8501


## Usage

Open your browser and navigate to http://localhost:8501
Upload medical documents using the sidebar
Once processed, ask questions about the document content in the chat interface
The AI will provide answers based on the uploaded documents with source attribution


## API Endpoints

```POST /upload``` - Upload and process documents
```POST /query``` - Ask questions about documents
```GET /health``` - Health check endpoint

## Future Enhancements

- We plan to implement Optical Character Recognition (OCR) functionality to extract text from scanned medical documents and images.
- Multi-language Support: Support for medical documents in multiple languages
