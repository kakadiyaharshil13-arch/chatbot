# 10turtle RAG Chatbot - Setup & Usage Guide

## 📋 Overview

A complete Retrieval-Augmented Generation (RAG) chatbot system for 10turtle using:
- **FAISS** for vector similarity search
- **Gemini AI** for natural language generation
- **FastAPI** for REST API backend
- **Sentence Transformers** for embeddings

## 🚀 Quick Start

### 1. Install Dependencies

```bash
# Activate your virtual environment
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install required packages
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
# Copy the example env file
copy .env.example .env  # Windows
# cp .env.example .env  # Linux/Mac

# Edit .env and add your Gemini API key
# Get your API key from: https://aistudio.google.com/app/apikey
```

**Edit `.env` file:**
```env
GEMINI_API_KEY=your_actual_api_key_here
```

### 3. Run the API Server

```bash
# Start the FastAPI server
python api.py

# Or use uvicorn directly
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at:
- **API**: http://localhost:8000
- **Interactive Docs**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/health

## 📁 Project Structure

```
chatbot_try/
├── llm_integration.py      # Gemini LLM integration
├── chatbot.py              # Unified chatbot function
├── api.py                  # FastAPI backend
├── ret_improved.py         # Retrieval system (standalone)
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variables template
├── .env                    # Your actual config (create this)
├── faiss_768.index         # FAISS vector index
├── metadata.json           # Chunk metadata
└── chunks.jsonl            # Chunk texts
```

## 🧪 Testing

### Test Individual Components

**1. Test LLM Integration:**
```bash
# Set your API key first
set GEMINI_API_KEY=your_key  # Windows CMD
$env:GEMINI_API_KEY="your_key"  # Windows PowerShell

python llm_integration.py
```

**2. Test Chatbot Function:**
```bash
python chatbot.py
```
This starts an interactive chat session in the terminal.

**3. Test API with curl:**
```bash
# Health check
curl http://localhost:8000/health

# Send a chat message
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d "{\"message\": \"What services does 10turtle offer?\"}"
```

## 📡 API Endpoints

### POST /chat
Send a message and get an AI response.

**Request:**
```json
{
  "message": "What services does 10turtle offer?",
  "session_id": "optional-session-id",
  "include_sources": true
}
```

**Response:**
```json
{
  "answer": "10turtle offers...",
  "sources": [
    {
      "title": "Custom Software Development",
      "url": "https://...",
      "chunk_index": 0,
      "score": 0.85
    }
  ],
  "retrieved_count": 5,
  "confident_count": 3,
  "success": true,
  "timestamp": "2026-01-10T10:30:00",
  "session_id": "session_123"
}
```

### GET /health
Check if the API is running.

### GET /history/{session_id}
Get conversation history for a session.

### DELETE /history/{session_id}
Clear conversation history for a session.

## 🔧 Configuration

Edit `.env` to customize:

```env
# Required
GEMINI_API_KEY=your_key_here

# Optional (defaults shown)
FAISS_INDEX_FILE=faiss_768.index
METADATA_FILE=metadata.json
CHUNKS_FILE=chunks.jsonl
TOP_K=5
SCORE_THRESHOLD=0.45
GEMINI_MODEL=gemini-1.5-flash
TEMPERATURE=0.7
MAX_OUTPUT_TOKENS=1024
```

## 💡 Usage Examples

### Python Client Example

```python
import requests

# Send a chat message
response = requests.post(
    "http://localhost:8000/chat",
    json={
        "message": "What is 10turtle?",
        "include_sources": True
    }
)

data = response.json()
print(f"Answer: {data['answer']}")
print(f"Sources: {len(data['sources'])}")
```

### JavaScript/Frontend Example

```javascript
async function sendMessage(message) {
    const response = await fetch('http://localhost:8000/chat', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify({
            message: message,
            include_sources: true
        })
    });
    
    const data = await response.json();
    console.log('Answer:', data.answer);
    console.log('Sources:', data.sources);
}
```

## 🐛 Troubleshooting

### API Key Issues
```
Error: GEMINI_API_KEY not found
```
**Solution**: Set the environment variable or add it to `.env` file.

### Import Errors
```
ModuleNotFoundError: No module named 'fastapi'
```
**Solution**: Install dependencies with `pip install -r requirements.txt`

### FAISS Index Not Found
```
FileNotFoundError: faiss_768.index
```
**Solution**: Run `python ret_improved.py` first to create the index.

## 📊 Performance Tips

1. **Use the 768-dim index** (`faiss_768.index`) for better accuracy
2. **Adjust `SCORE_THRESHOLD`** based on your quality requirements
3. **Increase `TOP_K`** for more context (but slower responses)
4. **Use `gemini-1.5-flash`** for faster responses
5. **Use `gemini-1.5-pro`** for better quality (slower)

## 🔒 Security Notes

- **Never commit `.env`** file to version control
- **Use environment variables** in production
- **Restrict CORS origins** in production (edit `api.py`)
- **Add authentication** for production deployment
- **Rate limit** API endpoints in production

## 📝 Next Steps

1. Add frontend chat widget (Step 10)
2. Deploy to production server
3. Add user authentication
4. Implement persistent chat history (database)
5. Add analytics and monitoring
