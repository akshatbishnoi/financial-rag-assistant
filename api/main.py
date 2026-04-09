import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from agent.graph import run_agent
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(
    title="SEC Filing RAG API",
    description="Agentic RAG system over SEC 10-K filings",
    version="1.0.0"
)


# Request and response models
class QuestionRequest(BaseModel):
    question: str
    

class AnswerResponse(BaseModel):
    question: str
    answer: str
    status: str


@app.get("/")
def root():
    return {"message": "SEC Filing RAG API is running"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/companies")
def list_companies():
    """List all companies available in the system."""
    return {
        "companies": ["apple", "microsoft"],
        "filings": "SEC 10-K",
        "years": "2025"
    }


@app.post("/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):
    """
    Ask a question about SEC 10-K filings.
    The agent will retrieve relevant context and answer.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    try:
        answer = run_agent(request.question)
        return AnswerResponse(
            question=request.question,
            answer=answer,
            status="success"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)