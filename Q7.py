from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import numpy as np
from openai import OpenAI
import os

# Initialize FastAPI app
app = FastAPI()

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

# Define request model
class SearchRequest(BaseModel):
    docs: List[str]
    query: str

# Define response model
class SearchResponse(BaseModel):
    matches: List[str]

# Initialize the OpenAI client from the environment; never commit credentials.
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY must be set before starting Q7")
client = OpenAI(api_key=OPENAI_API_KEY)

def get_embedding(text: str) -> List[float]:
    """Get embedding for a given text using OpenAI's API"""
    response = client.embeddings.create(
        input=text,
        model="text-embedding-3-small"
    )
    return response.data[0].embedding

def cosine_similarity(v1: List[float], v2: List[float]) -> float:
    """Calculate cosine similarity between two vectors"""
    v1_array = np.array(v1)
    v2_array = np.array(v2)
    return np.dot(v1_array, v2_array) / (np.linalg.norm(v1_array) * np.linalg.norm(v2_array))

@app.post("/similarity", response_model=SearchResponse)
async def find_similar_docs(request: SearchRequest):
    try:
        # Get query embedding
        query_embedding = get_embedding(request.query)
        
        # Get embeddings for all documents
        doc_embeddings = [get_embedding(doc) for doc in request.docs]
        
        # Calculate similarities
        similarities = [
            cosine_similarity(query_embedding, doc_embedding)
            for doc_embedding in doc_embeddings
        ]
        
        # Get indices of top 3 similar documents
        top_indices = np.argsort(similarities)[-3:][::-1]
        
        # Get the corresponding documents
        top_docs = [request.docs[i] for i in top_indices]
        
        return SearchResponse(matches=top_docs)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
