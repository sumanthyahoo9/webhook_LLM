"""
Vector store to inject the chunks
"""
import os
import json
from typing import List, Dict
from dotenv import load_dotenv
import faiss
import numpy as np

load_dotenv()
class VectorStore:
    """
    FAISS instance
    """
    def __init__(self, dimension=384):
        self.index_path = os.getenv("FAISS_INDEX_PATH")
        self.metadata_path = os.getenv("METADATA_PATH")
        self.dimension = dimension
        self.index = None
        self.metadata = []
        self._load_or_create_index()
    
    def _load_or_create_index(self):
        """
        Load existing index or create new one
        """
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        if os.path.exists(self.index_path):
            self.index = faiss.read_index(self.index_path)
            with open(self.metadata_path, "r") as f:
                self.metadata = json.load(f)
            print(f"Loaded index with {self.index.ntotal} vectors")
        else:
            # Create a new index, L2 distance
            self.index = faiss.IndexFlatL2(self.dimension)
            self._save_index() 
            print("Created new FAISS index")
    
    def add_documents(self, chunks: List[Dict]):
        """
        Add document chunks to the FAISS Index
        """
        embeddings = np.array([chunk["embedding"] for chunk in chunks]).astype("float32")
        self.index.add(embeddings)
        # Store the metadata (without embeddings to optimize for space)
        for chunk in chunks:
            metadata_entry = {
                "text": chunk["text"],
                "file_path": chunk["file_path"],
                "chunk_id": chunk["chunk_id"]
            }
            self.metadata.append(metadata_entry)
        self._save_index()
        print(f"Added {len(chunks)} chunks with a total number of {self.index.ntotal} vectors")
    
    def search(self, query_embedding: np.ndarray, k: int=5) -> List[Dict]:
        """
        Top-k similarity search
        """
        query_embedding = np.array([query_embedding]).astype("float32")
        distances, indices = self.index.search(query_embedding, k)
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(self.metadata):
                result = self.metadata[idx].copy()
                result["distance"] = float(dist)
                results.append(result)
        return results
    
    def _save_index(self):
        """
        Save the index and metadata to disk
        """
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        faiss.write_index(self.index, self.index_path)
        with open(self.metadata_path, "w") as f:
            json.dump(self.metadata, f, indent=2)
        