import os, hashlib, requests
from typing import Optional
from sentence_transformers import SentenceTransformer
from endee import Endee, Precision

ENDEE_BASE_URL   = os.getenv("ENDEE_BASE_URL", "http://0.0.0.0:8080/api/v1")
ENDEE_AUTH_TOKEN = os.getenv("ENDEE_AUTH_TOKEN", "")
OPENAI_API_KEY   = os.getenv("OPENAI_API_KEY", "")
INDEX_NAME = "rag_documents"
EMBEDDING_DIM, CHUNK_SIZE, CHUNK_OVERLAP, TOP_K = 384, 512, 64, 5

def get_client():
    c = Endee(ENDEE_AUTH_TOKEN) if ENDEE_AUTH_TOKEN else Endee()
    c.set_base_url(ENDEE_BASE_URL)
    return c

_embedder = None
def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedder

def embed(texts):
    return get_embedder().encode(texts, normalize_embeddings=True).tolist()

def ensure_index():
    c = get_client()
    try:
        c.get_index(name=INDEX_NAME); print(f"[endee] Index exists.")
    except:
        c.create_index(name=INDEX_NAME, dimension=EMBEDDING_DIM, space_type="cosine", precision=Precision.INT8)
        print(f"[endee] Created index.")

def drop_index():
    get_client().delete_index(name=INDEX_NAME)

def index_stats():
    return {"index": INDEX_NAME}

def chunk_text(text, source):
    chunks, start, idx = [], 0, 0
    text = text.strip()
    while start < len(text):
        chunk = text[start:min(start+CHUNK_SIZE, len(text))].strip()
        if chunk:
            cid = hashlib.md5(f"{source}:{idx}:{chunk[:32]}".encode()).hexdigest()
            chunks.append({"id": cid, "text": chunk, "source": source, "chunk_index": idx})
            idx += 1
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks

def ingest_text(text, source="manual"):
    ensure_index()
    index = get_client().get_index(name=INDEX_NAME)
    chunks = chunk_text(text, source)
    if not chunks:
        return 0
    vectors = embed([c["text"] for c in chunks])
    records = [{"id": c["id"], "vector": v, "meta": {"text": c["text"], "source": c["source"], "chunk_index": c["chunk_index"]}} for c, v in zip(chunks, vectors)]
    for i in range(0, len(records), 100):
        index.upsert(records[i:i+100])
    print(f"[endee] Ingested {len(chunks)} chunks from '{source}'.")
    return len(chunks)

def ingest_file(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()
    return ingest_text(text, source=os.path.basename(filepath))

def retrieve(query, top_k=TOP_K):
    index = get_client().get_index(name=INDEX_NAME)
    results = index.query(vector=embed([query])[0], top_k=top_k, ef=128, include_vectors=False)
    return [{"text": (r.get("meta") or {}).get("text",""), "source": (r.get("meta") or {}).get("source","unknown"), "chunk_index": (r.get("meta") or {}).get("chunk_index",0), "score": round(r.get("similarity",0.0),4)} for r in results]

def ask(query):
    contexts = retrieve(query)
    if not contexts:
        return {"answer": "Knowledge base is empty.", "sources": [], "contexts": []}
    if OPENAI_API_KEY:
        ctx = "\n\n---\n\n".join(f"[{c['source']}]\n{c['text']}" for c in contexts)
        prompt = f"Answer using ONLY this context:\n\n{ctx}\n\nQuestion: {query}\nAnswer:"
        r = requests.post("https://api.openai.com/v1/chat/completions", headers={"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"}, json={"model": "gpt-3.5-turbo", "messages": [{"role":"user","content":prompt}], "temperature":0.2, "max_tokens":512}, timeout=30)
        answer = r.json()["choices"][0]["message"]["content"].strip()
    else:
        best = contexts[0]
        answer = f"[Top match, score={best['score']}, source='{best['source']}']\n\n{best['text']}"
    return {"answer": answer, "sources": list({c["source"] for c in contexts}), "contexts": contexts}
