"""
The main text processing script
"""
import os
import base64
from typing import List, Dict
import requests
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

class DocumentProcessor:
    """
    Class to process the documents
    """
    def __init__(self, chunk_size=500):
        self.model = SentenceTransformer(os.getenv("EMBEDDING_MODEL"))
        self.github_token = os.getenv("GITHUB_TOKEN")
        self.chunk_size = chunk_size # Characters per chunk
    
    def fetch_file_content(self, repo_full_name: str, file_path: str, branch: str = "main") -> str:
        """
        Fetch the raw file content from GitHub
        """
        url = f"https://api.github.com/repos/{repo_full_name}/contents/{file_path}?ref={branch}"
        headers = {"Authorization": f"token {self.github_token}"}
        response = requests.get(url, headers=headers)
        response.raise_for_status()

        # GitHub returns base64 encoded content
        content = base64.b64decode(response.json()["content"]).decode("utf-8")
        return content
    
    def chunk_text(self, text: str, file_path: str) -> List[Dict]:
        """
        Chunk the text into parts with metadata
        """
        chunks = []
        for i in range(0, len(text), self.chunk_size):
            chunk_text = text[i:i+self.chunk_size]
            chunks.append(
                {
                    "text": chunk_text,
                    "file_path": file_path,
                    "chunk_id": i//self.chunk_size
                }
            )
        return chunks
    
    def generate_embeddings(self, chunks: List[Dict]) -> List[Dict]:
        """
        Generate embeddings using the model
        """
        texts = [chunk["text"]for chunk in chunks]
        embeddings = self.model.encode(texts)
        for chunk, embedding in zip(chunks, embeddings):
            chunk["embedding"] = embedding
        return chunks
    
    def process_file(self, repo_full_name: str, file_path: str) -> List[Dict]:
        """
        Complete pipeline: fetch --> chunk --> embed
        """
        print(f"Processing: {file_path}")
        content = self.fetch_file_content(repo_full_name, file_path)
        chunks = self.chunk_text(content, file_path)
        chunks_with_embeddings = self.generate_embeddings(chunks)
        return chunks_with_embeddings