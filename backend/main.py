import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from api_models import UploadResponse, IngestRequest, QueryRequest
from ingest import ingest_file
from pinecone_client import get_index
# from embeddings_utils import embed_texts
from embeddings_utils import robust_embed_texts as embed_texts
from llm_utils import build_prompt, generate_answer
from dotenv import load_dotenv
from typing import List


load_dotenv()


app = FastAPI(title="Healthcare Conversational AI Backend")


@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    # save file to storage
    storage_dir = os.path.join(os.getcwd(), "storage")
    os.makedirs(storage_dir, exist_ok=True)
    contents = await file.read()
    path = os.path.join(storage_dir, file.filename)
    with open(path, "wb") as f:
        f.write(contents)
    try:
        namespace = ingest_file(path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return UploadResponse(success=True, message="Ingested", doc_id=namespace)



@app.post("/query")
async def query_docs(req: QueryRequest):
    # embed query
    query_embedding = embed_texts([req.query])[0]
    index = get_index()
    # query pinecone
    res = index.query(vector=query_embedding.tolist(), top_k=req.top_k, include_metadata=True)
    retrieved = []
    for match in res.matches:
        meta = match.metadata if hasattr(match, "metadata") else match["metadata"]
        retrieved.append({"id": match.id, "score": match.score, "metadata": meta, "text": meta.get("text")})

    prompt = build_prompt(req.query, retrieved, chat_history=req.chat_history or [])
    answer = generate_answer(prompt)
    # include top passages
    sources = [ {"id": r["id"], "score": r["score"], "filename": r["metadata"].get("filename"), "text_excerpt": r["metadata"].get("text")[:800]} for r in retrieved]

    return JSONResponse({"answer": answer, "sources": sources})



@app.get("/health")
def health():
    return {"status": "ok"}