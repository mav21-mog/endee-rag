from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
import tempfile, os, traceback
from rag_engine import ask, ingest_text, ingest_file, index_stats, drop_index, ensure_index

app = FastAPI(title="Endee RAG API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.get("/")
def serve_ui():
    return FileResponse("index.html")

class IngestTextRequest(BaseModel):
    text: str
    source: str = "manual"

class AskRequest(BaseModel):
    query: str

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ingest/text")
def ingest_text_endpoint(req: IngestTextRequest):
    try:
        n = ingest_text(req.text, source=req.source)
        return {"chunks_stored": n, "source": req.source}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ingest/file")
async def ingest_file_endpoint(file: UploadFile = File(...)):
    if not file.filename.endswith((".txt", ".md")):
        raise HTTPException(status_code=400, detail="Only .txt and .md files supported.")
    try:
        content = await file.read()
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as tmp:
            tmp.write(content)
            tmp_path = tmp.name
        n = ingest_file(tmp_path)
        os.unlink(tmp_path)
        return {"chunks_stored": n, "filename": file.filename}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ask")
def ask_endpoint(req: AskRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    try:
        return ask(req.query)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/stats")
def stats_endpoint():
    try:
        return index_stats()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/index")
def reset_index():
    try:
        drop_index()
        ensure_index()
        return {"message": "Index reset."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
