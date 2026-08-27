from fastapi import FastAPI, Query, HTTPException
from pydantic import BaseModel
from typing import Optional
import json
import re
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import numpy as np
from openai import OpenAI
import os

app = FastAPI()

# Enable CORS
from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pre-defined functions (mock implementations)
def get_ticket_status(ticket_id: int):
    return f"Status of ticket {ticket_id}"

def schedule_meeting(date: str, time: str, meeting_room: str):
    return f"Meeting scheduled on {date} at {time} in {meeting_room}"

def get_expense_balance(employee_id: int):
    return f"Expense balance for employee {employee_id}"

def calculate_performance_bonus(employee_id: int, current_year: int):
    return f"Performance bonus for employee {employee_id} in {current_year}"

def report_office_issue(issue_code: int, department: str):
    return f"Reported issue {issue_code} for {department} department"

def extract_parameters(query: str):
    # Ticket Status
    if "status of ticket" in query or "ticket status" in query:
        ticket_id = int(re.search(r'\d+', query).group())
        return "get_ticket_status", {"ticket_id": ticket_id}
    
    # Meeting Scheduling (supports "Schedule a meeting" and "Book meeting")
    elif "Schedule a meeting" in query or "Book meeting" in query:
        date = re.search(r'\d{4}-\d{2}-\d{2}', query).group()
        time = re.search(r'\d{2}:\d{2}', query).group()
        meeting_room = re.search(r'(Room \w+|Conf\d+)', query).group()
        return "schedule_meeting", {"date": date, "time": time, "meeting_room": meeting_room}
    
    # Expense Balance
    elif "expense balance" in query:
        employee_id = int(re.search(r'\d+', query).group())
        return "get_expense_balance", {"employee_id": employee_id}
    
    # Performance Bonus
    elif "performance bonus" in query:
        employee_id = int(re.search(r'\d+', query).group())
        current_year = int(re.search(r'\d{4}', query).group())
        return "calculate_performance_bonus", {"employee_id": employee_id, "current_year": current_year}
    
    # Office Issue Reporting
    elif "Report office issue" in query:
        issue_code = int(re.search(r'\d+', query).group())
        department = re.search(r'for the (\w+) department', query).group(1)
        return "report_office_issue", {"issue_code": issue_code, "department": department}
    
    else:
        raise ValueError("Invalid query")
# Endpoint to handle the query
@app.get("/execute")
async def execute(q: str = Query(..., description="The query to process")):
    try:
        function_name, arguments = extract_parameters(q)
        return {
            "name": function_name,
            "arguments": json.dumps(arguments)
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

class SearchRequest(BaseModel):
    docs: List[str]
    query: str

# Define response model
class SearchResponse(BaseModel):
    matches: List[str]

# Initialize the OpenAI client from the environment; never commit credentials.
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY must be set before starting Q8")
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

# Run the application
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
