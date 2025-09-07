from pydantic import BaseModel
from typing import List, Optional

class UploadResponse(BaseModel):
    success: bool
    message: str
    doc_id: Optional[str]

class IngestRequest(BaseModel):
    filename: str
    content: Optional[str] = None
    
class QueryRequest(BaseModel):
    query: str
    top_k: int = 4
    chat_history: Optional[List[List[str]]] = None