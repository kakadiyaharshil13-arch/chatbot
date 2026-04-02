import os
from typing import List, Dict, Optional
import google.generativeai as genai

# --------------------------------------------------
# CONFIG
# --------------------------------------------------
GEMINI_MODEL = "gemini-2.5-flash"  # Fast and efficient model
TEMPERATURE = 0.7  # Balance between creativity and consistency
MAX_OUTPUT_TOKENS = 1024

# --------------------------------------------------
# Initialize Gemini
# --------------------------------------------------
def initialize_gemini(api_key: Optional[str] = None):
    """
    Initialize Gemini API with the provided API key.
    If no API key is provided, it will try to read from environment variable.
    """
    if api_key is None:
        api_key = os.getenv("GEMINI_API_KEY")
    
    if not api_key:
        raise ValueError(
            "Gemini API key not found. Please set GEMINI_API_KEY environment variable "
            "or pass it as a parameter. Get your API key from: https://aistudio.google.com/app/apikey"
        )
    
    genai.configure(api_key=api_key)
    print(f"✅ Gemini API initialized with model: {GEMINI_MODEL}")

# --------------------------------------------------
# Prompt Template for RAG
# --------------------------------------------------
def create_rag_prompt(query: str, context_chunks: List[Dict]) -> str:
    """
    Create a RAG-optimized prompt with retrieved context.
    
    Args:
        query: User's question
        context_chunks: List of retrieved chunks with metadata
    
    Returns:
        Formatted prompt for Gemini
    """
    # Format context from retrieved chunks
    context_parts = []
    for i, chunk in enumerate(context_chunks, 1):
        context_parts.append(
            f"[Source {i}]\n"
            f"Title: {chunk.get('title', 'N/A')}\n"
            f"URL: {chunk.get('url', 'N/A')}\n"
            f"Content: {chunk.get('text', '')}\n"
        )
    
    context = "\n---\n".join(context_parts)
    
    # Create the prompt
    prompt = f"""You are a helpful AI assistant for 10turtle, a creative agency. Your role is to answer questions based on the provided context from the company's website.

**Instructions:**
1. If your name is asked then respond with "I am a helpful assistant for 10turtle and my name is shelly"
2. Answer the user's question using ONLY the information from the context below
3. Be concise, friendly, and professional
4. If the context doesn't contain enough information to answer the question, say so honestly
5. Include relevant details like services, features, or contact information when applicable
6. Do NOT make up information that's not in the context
7. if user ask about the contact information, please provide the contact number as 8238663037 and mail id as "kakadiyaharshil@gmail.com"


**Context:**
{context}

**User Question:**
{query}

**Answer:**"""
    
    return prompt

# --------------------------------------------------
# Generate Answer with Gemini
# --------------------------------------------------
def generate_answer(query: str, context_chunks: List[Dict]) -> Dict:
    """
    Generate an answer using Gemini based on retrieved context.
    
    Args:
        query: User's question
        context_chunks: List of retrieved chunks with metadata
    
    Returns:
        Dictionary with answer and metadata
    """
    try:
        # Create the prompt
        prompt = create_rag_prompt(query, context_chunks)
        
        # Initialize the model
        model = genai.GenerativeModel(
            model_name=GEMINI_MODEL,
            generation_config={
                "temperature": TEMPERATURE,
                "max_output_tokens": MAX_OUTPUT_TOKENS,
            }
        )
        
        # Generate response
        response = model.generate_content(prompt)
        
        # Extract the answer
        answer = response.text.strip()
        
        # Prepare sources for citation
        sources = [
            {
                "title": chunk.get("title", "N/A"),
                "url": chunk.get("url", "N/A"),
                "chunk_index": chunk.get("chunk_index", 0),
                "score": chunk.get("score", 0.0)
            }
            for chunk in context_chunks
        ]
        
        return {
            "answer": answer,
            "sources": sources,
            "model": GEMINI_MODEL,
            "success": True
        }
        
    except Exception as e:
        return {
            "answer": f"I apologize, but I encountered an error while generating a response: {str(e)}",
            "sources": [],
            "model": GEMINI_MODEL,
            "success": False,
            "error": str(e)
        }

# --------------------------------------------------
# Test the LLM integration
# --------------------------------------------------
if __name__ == "__main__":
    # Test with sample data
    print("🔄 Testing Gemini LLM Integration...\n")
    
    # Initialize Gemini (will use GEMINI_API_KEY from environment)
    try:
        initialize_gemini()
    except ValueError as e:
        print(f"❌ {e}")
        print("\n💡 To test, set your API key:")
        print("   export GEMINI_API_KEY='your-api-key'  # Linux/Mac")
        print("   set GEMINI_API_KEY=your-api-key       # Windows CMD")
        print("   $env:GEMINI_API_KEY='your-api-key'    # Windows PowerShell")
        exit(1)
    
    # Sample context chunks (simulating retrieval results)
    sample_chunks = [
        {
            "title": "Custom Software Development Services",
            "url": "https://www.10turtle.com/service/custom-software",
            "text": "10turtle offers custom software development services including web applications, mobile apps, and enterprise solutions. Our team specializes in creating scalable, user-friendly software tailored to your business needs.",
            "chunk_index": 0,
            "score": 0.85
        },
        {
            "title": "Logo Design and Branding",
            "url": "https://www.10turtle.com/service/logo-design",
            "text": "We provide professional logo design and brand identity services. Our creative team helps businesses establish a strong visual identity through custom logos, brand guidelines, and marketing materials.",
            "chunk_index": 1,
            "score": 0.72
        }
    ]
    
    # Test query
    test_query = "What services does 10turtle offer?"
    
    print(f"Query: {test_query}\n")
    print("🔄 Generating answer with Gemini...\n")
    
    result = generate_answer(test_query, sample_chunks)
    
    if result["success"]:
        print("✅ Answer generated successfully!\n")
        print(f"📝 Answer:\n{result['answer']}\n")
        print(f"📚 Sources used: {len(result['sources'])}")
        for i, source in enumerate(result['sources'], 1):
            print(f"   {i}. {source['title']} (score: {source['score']:.2f})")
    else:
        print(f"❌ Error: {result.get('error', 'Unknown error')}")
