
from pathlib import Path
from fastapi import APIRouter,UploadFile,File,Header,HTTPException
from pydantic import BaseModel,Field
from app.core.config import get_settings
from app.rag.workflow import ask_agent
from app.rag.vectorstore import add_documents
from app.servies.ingestion import load_file,chunk_documents,Supported
from app.servies.audit import write_audit

router=APIRouter(prefix="/api")
setting=get_settings()

class ChatRequest(BaseModel):
    question:str=Field(min_length=2,max_length=3000)

@router.get("/health")
def health():
    return {"status":"ok","service":setting.app_name}

@router.post("/chat")
def chat(payload:ChatRequest):
    try:
        result=ask_agent(payload.question)
        write_audit(payload.question,result["source_used"],result.get("trace",[]))
        return {
            "answer":result["answer"],
            "source_used":result["source_used"],
            "trace":result.get("trace",[]),
            "citations":result.get("citations",[]),
            "rewritten_query":result.get("current_query",payload.question)
        }

    except Exception as exe:
        raise HTTPException(status_code=500,detail=str(exe)) from exe

@router.post("/ingest")
async def ingest(file: UploadFile = File(...), x_admin_key: str = Header(default="")):
    if x_admin_key != setting.admin_api_key:
        raise HTTPException(status_code=401, detail="Invalid admin key")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in Supported:
        raise HTTPException(status_code=400, detail=f"Supported: {', '.join(sorted(Supported))}")
    upload_dir = Path(setting.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / Path(file.filename).name
    dest.write_bytes(await file.read())
    docs = load_file(dest)
    chunks = chunk_documents(docs)
    ids = add_documents(chunks)
    return {"message": "Document indexed", "file": dest.name, "chunks": len(chunks), "ids_created": len(ids)}


