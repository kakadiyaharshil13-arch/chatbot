import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from typing import Dict, List, Optional
from dotenv import load_dotenv
from llm_integration import initialize_gemini, generate_answer

# Load environment variables from .env file
load_dotenv()

# --------------------------------------------------
# CONFIG
# --------------------------------------------------
FAISS_INDEX_FILE = "faiss_768.index"
METADATA_FILE = "metadata.json"
CHUNKS_FILE = "chunks.jsonl"
TOP_K = 5  # Number of chunks to retrieve
SCORE_THRESHOLD = 0.45  # Minimum similarity score for retrieval

# --------------------------------------------------
# Global variables (loaded once)
# --------------------------------------------------
index = None
metadata = None
chunk_texts = None
model = None

# --------------------------------------------------
# Initialize the chatbot system
# --------------------------------------------------
def initialize_chatbot(gemini_api_key: Optional[str] = None):
    """
    Initialize all components: FAISS index, metadata, embeddings model, and Gemini.
    """
    global index, metadata, chunk_texts, model
    
    print("🔄 Initializing chatbot system...")
    
    # Load FAISS index
    print(f"📂 Loading FAISS index from {FAISS_INDEX_FILE}...")
    index = faiss.read_index(FAISS_INDEX_FILE)
    print(f"✅ Loaded FAISS index with {index.ntotal} vectors")
    
    # Load metadata
    print(f"📂 Loading metadata from {METADATA_FILE}...")
    with open(METADATA_FILE, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    print(f"✅ Loaded {len(metadata)} metadata entries")
    
    # Load chunk texts
    print(f"📂 Loading chunk texts from {CHUNKS_FILE}...")
    chunk_texts = {}
    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        for line in f:
            chunk = json.loads(line)
            chunk_texts[chunk["chunk_id"]] = chunk["text"]
    print(f"✅ Loaded {len(chunk_texts)} chunk texts")
    
    # Load embedding model
    print("🔄 Loading embedding model...")
    model = SentenceTransformer("all-mpnet-base-v2")
    print(f"✅ Embedding model loaded (dimension: {model.get_sentence_embedding_dimension()})")
    
    # Initialize Gemini
    initialize_gemini(gemini_api_key)
    
    print("✅ Chatbot system initialized successfully!\n")

# --------------------------------------------------
# Embed user query
# --------------------------------------------------
def embed_query(query: str) -> np.ndarray:
    """Embed user query using the same model as the index."""
    vector = model.encode([query], normalize_embeddings=True, show_progress_bar=False)
    return np.array(vector, dtype="float32")

# --------------------------------------------------
# Retrieve relevant chunks
# --------------------------------------------------
def retrieve_chunks(query: str, top_k: int = TOP_K) -> List[Dict]:
    """
    Retrieve top-K relevant chunks from FAISS index.
    
    Args:
        query: User's question
        top_k: Number of chunks to retrieve
    
    Returns:
        List of retrieved chunks with metadata and text
    """
    # Embed the query
    query_vector = embed_query(query)
    
    # Search FAISS index
    distances, indices = index.search(query_vector, top_k)
    
    # Prepare results
    results = []
    for rank, idx in enumerate(indices[0]):
        if idx == -1:
            continue
        
        score = float(distances[0][rank])
        
        # Get metadata
        meta = metadata[idx]
        chunk_id = meta["chunk_id"]
        
        # Get chunk text
        text = chunk_texts.get(chunk_id, "")
        
        result = {
            "rank": rank + 1,
            "score": score,
            "chunk_id": chunk_id,
            "url": meta["url"],
            "title": meta["title"],
            "chunk_index": meta["chunk_index"],
            "text": text,
            "passes_threshold": score >= SCORE_THRESHOLD
        }
        
        results.append(result)
    
    return results

# --------------------------------------------------
# Main chatbot function
# --------------------------------------------------
def chat(query: str, include_sources: bool = True) -> Dict:
    """
    Main chatbot function: retrieve relevant chunks and generate answer.
    
    Args:
        query: User's question
        include_sources: Whether to include source information in response
    
    Returns:
        Dictionary with answer, sources, and metadata
    """
    # Retrieve relevant chunks
    retrieved_chunks = retrieve_chunks(query, top_k=TOP_K)
    
    # Filter chunks that pass the threshold
    confident_chunks = [c for c in retrieved_chunks if c["passes_threshold"]]
    
    # Check if we have enough confident results
    if not confident_chunks:
        return {
            "answer": "I apologize, but I couldn't find relevant information in my knowledge base to answer your question. Could you please rephrase your question or ask something else about 10turtle's services?",
            "sources": [],
            "retrieved_count": len(retrieved_chunks),
            "confident_count": 0,
            "success": False,
            "reason": "No confident results found"
        }
    
    # Generate answer using Gemini
    llm_result = generate_answer(query, confident_chunks)
    
    # Prepare response
    response = {
        "answer": llm_result["answer"],
        "sources": llm_result["sources"] if include_sources else [],
        "retrieved_count": len(retrieved_chunks),
        "confident_count": len(confident_chunks),
        "success": llm_result["success"],
        "model": llm_result["model"]
    }
    
    if not llm_result["success"]:
        response["error"] = llm_result.get("error", "Unknown error")
    
    return response

# --------------------------------------------------
# Test the chatbot
# --------------------------------------------------
if __name__ == "__main__":
    import os
    
    print("=" * 80)
    print("10TURTLE CHATBOT - TEST MODE")
    print("=" * 80)
    print()
    
    # Initialize the chatbot
    try:
        initialize_chatbot()
    except Exception as e:
        print(f"❌ Failed to initialize chatbot: {e}")
        print("\n💡 Make sure you have:")
        print("   1. Set GEMINI_API_KEY environment variable")
        print("   2. Files: faiss_768.index, metadata.json, chunks.jsonl")
        exit(1)
    
    # Interactive chat loop
    print("💬 Chatbot ready! Type 'quit' or 'exit' to stop.\n")
    
    while True:
        try:
            query = input("You: ").strip()
            
            if not query:
                continue
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Goodbye!")
                break
            
            print("\n🤔 Thinking...\n")
            
            # Get chatbot response
            response = chat(query)
            
            # Display answer
            print(f"🤖 Assistant: {response['answer']}\n")
            
            # Display sources
            if response.get('sources'):
                print(f"📚 Sources ({len(response['sources'])}):")
                for i, source in enumerate(response['sources'], 1):
                    print(f"   {i}. {source['title']} (score: {source['score']:.2f})")
                    print(f"      {source['url']}")
                print()
            
            # Display stats
            print(f"📊 Retrieved: {response['retrieved_count']} | Confident: {response['confident_count']}")
            print("-" * 80)
            print()
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}\n")
