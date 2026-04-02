import json
import re
import uuid
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# --------------------------------------------------
# CONFIG
# --------------------------------------------------
INPUT_FILES = ["data.json", "data2.json"]
CHUNKS_FILE = "chunks.jsonl"
METADATA_FILE = "metadata.json"
FAISS_INDEX_FILE = "faiss.index"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBEDDING_DIM = 1536   # REQUIRED

# --------------------------------------------------
# STEP 3 — CLEAN, NORMALIZE, CHUNK
# --------------------------------------------------
def clean_text(text: str) -> str:
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'\n+', '\n', text)
    return text.strip()

def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap
        if start < 0:
            start = 0
    return chunks

def load_all_pages():
    pages = []
    for file in INPUT_FILES:
        with open(file, "r", encoding="utf-8") as f:
            pages.extend(json.load(f))
    return pages

# --------------------------------------------------
# STEP 4 — EMBEDDINGS (1536 dimensions)
# --------------------------------------------------
print("🔄 Loading embedding model...")

model = SentenceTransformer("all-mpnet-base-v2")

def embed_texts(texts):
    vectors = model.encode(texts, show_progress_bar=True)
    vectors = np.array(vectors, dtype="float32")

    # 🔴 Ensure EXACT 1536 dimensions
    if vectors.shape[1] < EMBEDDING_DIM:
        pad = EMBEDDING_DIM - vectors.shape[1]
        vectors = np.pad(vectors, ((0, 0), (0, pad)))
    elif vectors.shape[1] > EMBEDDING_DIM:
        vectors = vectors[:, :EMBEDDING_DIM]

    return vectors

# --------------------------------------------------
# MAIN PIPELINE
# --------------------------------------------------
def main():
    pages = load_all_pages()
    print(f"Loaded {len(pages)} pages")

    all_chunks = []
    metadata = []

    with open(CHUNKS_FILE, "w", encoding="utf-8") as chunk_file:
        for page in pages:
            raw_text = page.get("text", "")
            if not raw_text or len(raw_text) < 100:
                continue

            cleaned = clean_text(raw_text)
            chunks = chunk_text(cleaned)

            for i, chunk in enumerate(chunks):
                chunk_id = str(uuid.uuid4())

                record = {
                    "chunk_id": chunk_id,
                    "url": page.get("url", ""),
                    "title": page.get("title", ""),
                    "chunk_index": i,
                    "text": chunk
                }

                chunk_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                all_chunks.append(chunk)

                metadata.append({
                    "chunk_id": chunk_id,
                    "url": page.get("url", ""),
                    "title": page.get("title", ""),
                    "chunk_index": i
                })

    print(f"✅ Step 3 complete: {len(all_chunks)} chunks created")

    # --------------------------------------------------
    # STEP 5 — FAISS VECTOR STORE
    # --------------------------------------------------
    print("🔄 Creating embeddings...")
    embeddings = embed_texts(all_chunks)

    print("🔄 Building FAISS index...")
    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(EMBEDDING_DIM)
    index.add(embeddings)

    faiss.write_index(index, FAISS_INDEX_FILE)

    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print("✅ Step 4 & 5 complete")
    print(f"📊 Total vectors indexed: {index.ntotal}")
    print(f"📁 FAISS index saved as: {FAISS_INDEX_FILE}")

if __name__ == "__main__":
    main()
