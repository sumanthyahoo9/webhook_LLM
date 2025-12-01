"""
Main script, the webhook receiver
"""
import hashlib
import os
import hmac # For security, verify GitHub signatures
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse
from dotenv import load_dotenv # Load the .env file
from processor import DocumentProcessor
from vector_store import VectorStore

load_dotenv() # Reads the environment variables/values into the script

app = FastAPI() # Creates the app instance
processor = DocumentProcessor()
vector_store = VectorStore()
print(f"Index: {vector_store.index}")
print(f"Index path exists: {os.path.exists(vector_store.index_path)}")
print(f"Total vectors: {vector_store.index.ntotal if vector_store.index else 0}")

GITHUB_WEBHOOK_SECRET = os.getenv("GITHUB_WEBHOOK_SECRET")

def verify_signature(payload: bytes, signature: str) -> bool:
    """Verify GitHub webhook signature"""
    if not GITHUB_WEBHOOK_SECRET:
        return True  # Skip in development
    
    # Creates a HMAC hash of payload
    mac = hmac.new(
        GITHUB_WEBHOOK_SECRET.encode(),
        msg=payload,
        digestmod=hashlib.sha256
    )
    expected = f"sha256={mac.hexdigest()}"
    # Constant time comparison
    return hmac.compare_digest(expected, signature)

@app.post("/webhook/github")
async def github_webhook(request: Request):
    """Receive GitHub webhook events"""
    payload = await request.body() # Raw bytes
    signature = request.headers.get("X-Hub-Signature-256", "") # GitHub's signature
    
    if not verify_signature(payload, signature):
        # Reject if invalid
        raise HTTPException(status_code=401, detail="Invalid signature")
    
    event_type = request.headers.get("X-GitHub-Event") # Push/Pull request etc
    data = await request.json() # Parse the JSON file

    # Only process push events
    if event_type == "push":
        repo_name = data["repository"]["full_name"]
        # Process the modified/added files
        for commit in data["commits"]:
            for file_path in commit.get("added", []) + commit.get("modified", []):
                # Process the code and markdown files ONLY
                if file_path.endswith((".py", ".md", ".txt", ".js")):
                    try:
                        chunks = processor.process_file(repo_name, file_path)
                        vector_store.add_documents(chunks)
                    except Exception as e:
                        print(f"Error processing {file_path}: {e}")
    
    print(f"Received event: {event_type}")
    print(f"Repository: {data.get('repository', {}).get('full_name')}")
    
    # TODO: Process the event (next step!)
    # PRint for debugging
    return JSONResponse({"status": "received"})

@app.get("/search")
async def search(query: str, k:int = 5):
    """
    Search endpoint for testing
    """
    query_embedding = processor.model.encode(query)
    results = vector_store.search(query_embedding, k)
    return {"query": query, "results": results}

@app.get("/")
def health_check():
    """
    Health check
    """
    return {"status": "running"}