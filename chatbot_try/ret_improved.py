import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# --------------------------------------------------
# CONFIG
# --------------------------------------------------
FAISS_INDEX_FILE = "faiss_768.index"
METADATA_FILE = "metadata.json"
TOP_K = 10  # Retrieve more candidates for better filtering
SCORE_THRESHOLD = 0.50  # Minimum similarity score (0-1 scale)

# --------------------------------------------------
# Load FAISS index and metadata
# --------------------------------------------------
print("🔄 Loading FAISS index and metadata...")

try:
    index = faiss.read_index(FAISS_INDEX_FILE)
    print(f"✅ Loaded existing 768-dim FAISS index with {index.ntotal} vectors")
except:
    print("⚠️  768-dim index not found. Creating it now...")
    # Load the old 1536-dim index and metadata
    old_index = faiss.read_index("faiss.index")
    
    with open(METADATA_FILE, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    
    # Load chunks to re-embed
    chunks = []
    with open("chunks.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            chunk = json.loads(line)
            chunks.append(chunk["text"])
    
    print(f"🔄 Re-embedding {len(chunks)} chunks with native 768 dimensions...")
    model = SentenceTransformer("all-mpnet-base-v2")
    
    # Create embeddings WITHOUT padding
    embeddings = model.encode(chunks, show_progress_bar=True, normalize_embeddings=True)
    embeddings = np.array(embeddings, dtype="float32")
    
    print(f"✅ Created embeddings with shape: {embeddings.shape}")
    
    # Create new FAISS index with native 768 dimensions
    index = faiss.IndexFlatIP(768)
    index.add(embeddings)
    
    # Save the new index
    faiss.write_index(index, FAISS_INDEX_FILE)
    print(f"✅ Saved new 768-dim index to {FAISS_INDEX_FILE}")

with open(METADATA_FILE, "r", encoding="utf-8") as f:
    metadata = json.load(f)

print(f"✅ Loaded FAISS index with {index.ntotal} vectors")

# --------------------------------------------------
# Load embedding model
# --------------------------------------------------
print("🔄 Loading embedding model...")
model = SentenceTransformer("all-mpnet-base-v2")
EMBEDDING_DIM = model.get_sentence_embedding_dimension()
print(f"✅ Embedding dimension: {EMBEDDING_DIM}")

# --------------------------------------------------
# Embed user query (native 768 dimensions)
# --------------------------------------------------
def embed_query(query: str) -> np.ndarray:
    # Encode with native dimensions - NO PADDING!
    vector = model.encode([query], normalize_embeddings=True, show_progress_bar=False)
    return np.array(vector, dtype="float32")

# --------------------------------------------------
# Search FAISS for top-K relevant chunks
# --------------------------------------------------
def search_faiss(query: str, top_k: int = TOP_K):
    query_vector = embed_query(query)

    distances, indices = index.search(query_vector, top_k)

    results = []
    for rank, idx in enumerate(indices[0]):
        if idx == -1:
            continue

        score = float(distances[0][rank])
        
        # Add confidence level
        if score >= 0.70:
            confidence = "HIGH"
        elif score >= SCORE_THRESHOLD:
            confidence = "MEDIUM"
        else:
            confidence = "LOW"

        result = {
            "rank": rank + 1,
            "score": score,
            "confidence": confidence,
            "chunk_id": metadata[idx]["chunk_id"],
            "url": metadata[idx]["url"],
            "title": metadata[idx]["title"],
            "chunk_index": metadata[idx]["chunk_index"],
            "passes_threshold": score >= SCORE_THRESHOLD
        }
        results.append(result)

    return results

# --------------------------------------------------
# Load chunk texts for display
# --------------------------------------------------
def load_chunk_texts():
    """Load the actual chunk texts from chunks.jsonl"""
    chunk_texts = {}
    try:
        with open("chunks.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                chunk = json.loads(line)
                chunk_texts[chunk["chunk_id"]] = chunk["text"]
    except FileNotFoundError:
        pass
    return chunk_texts

# --------------------------------------------------
# Test the retrieval
# --------------------------------------------------
if __name__ == "__main__":
    question = input("Enter your question: ")

    results = search_faiss(question, top_k=TOP_K)
    
    # Load chunk texts for display
    chunk_texts = load_chunk_texts()

    # Filter to only confident results
    confident_results = [r for r in results if r["passes_threshold"]]
    
    if confident_results:
        print(f"\n🔍 Top {len(confident_results)} Relevant Chunks (Score ≥ {SCORE_THRESHOLD}):\n")
    else:
        print(f"\n⚠️  No results above confidence threshold ({SCORE_THRESHOLD})")
        print(f"📊 Showing top {min(5, len(results))} results anyway:\n")
        confident_results = results[:5]

    for res in confident_results:
        # Confidence indicator
        if res["confidence"] == "HIGH":
            indicator = "🟢"
        elif res["confidence"] == "MEDIUM":
            indicator = "🟡"
        else:
            indicator = "🔴"
            
        print(f"{indicator} Rank: {res['rank']} | Score: {res['score']:.4f} | Confidence: {res['confidence']}")
        print(f"📄 Title: {res['title']}")
        print(f"🔗 URL: {res['url']}")
        print(f"📍 Chunk: {res['chunk_index']}")
        
        # Show snippet of actual text if available
        if res["chunk_id"] in chunk_texts:
            text_snippet = chunk_texts[res["chunk_id"]][:200].replace("\n", " ")
            print(f"📝 Preview: {text_snippet}...")
        
        print("-" * 80)

    # Provide suggestions if results are poor
    if not confident_results or all(r["score"] < 0.60 for r in confident_results):
        print("\n💡 Tips for better results:")
        print("   • Try rephrasing your question")
        print("   • Be more specific about what you're looking for")
        print("   • Use keywords from the domain you're searching")
