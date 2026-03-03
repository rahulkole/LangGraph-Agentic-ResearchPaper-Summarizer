from fastapi import FastAPI, BackgroundTasks
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional
import uuid
import requests
import os
from datetime import datetime

from agent_graph import agent
from state import AgentState
from tools import extract_arxiv_id, download_paper, extract_text
import config

app = FastAPI(title="LangGraph Agentic Summarizer")

class PaperRequest(BaseModel):
    arxiv_url: str
    email: Optional[str] = None

async def run_agent(arxiv_url: str, email: str = None):
    """Run LangGraph agent"""
    
    arxiv_id = extract_arxiv_id(arxiv_url)
    print(f"\n📄 Processing: {arxiv_id}")
    
    # Download paper
    pdf_path = download_paper(arxiv_id)
    text = extract_text(pdf_path)
    title = text.split('\n')[0][:100]
    
    # Initialize state
    initial_state: AgentState = {
        "arxiv_url": arxiv_url,
        "paper_id": arxiv_id,
        "pdf_path": pdf_path,
        "full_text": text,
        "title": title,
        "sections": [],
        "extracted_info": {},
        "current_summary": None,
        "quality_score": 0,
        "gaps": [],
        "iteration": 0,
        "max_iterations": 3,
        "messages": [],
        "thoughts": []
    }
    
    # Run agent
    final_state = agent.invoke(initial_state)
    
    # Save summary
    filename = f"{arxiv_id}_summary.txt"
    with open(filename, "w", encoding="utf-8") as f:
        f.write(f"Title: {title}\n")
        f.write(f"URL: {arxiv_url}\n")
        f.write(f"Quality: {final_state['quality_score']}/10\n")
        f.write("="*50 + "\n\n")
        f.write(final_state['current_summary'])
        f.write("\n\n" + "="*50 + "\n")
        f.write("Agent Thoughts:\n")
        for t in final_state['thoughts']:
            f.write(f"- {t}\n")
    
    print(f" Done! Quality: {final_state['quality_score']}/10")
    
    # Trigger n8n
    if config.N8N_WEBHOOK_URL and email:
        requests.post(config.N8N_WEBHOOK_URL, json={
            "email": email,
            "paper_id": arxiv_id,
            "title": title,
            "quality": final_state['quality_score'],
            "download_url": f"http://localhost:8000/download/{arxiv_id}"
        })

@app.post("/summarize")
async def summarize(request: PaperRequest, background_tasks: BackgroundTasks):
    """Start agentic summarization"""
    background_tasks.add_task(run_agent, request.arxiv_url, request.email)
    return {"status": "started", "paper": request.arxiv_url}

@app.get("/download/{arxiv_id}")
async def download(arxiv_id: str):
    filename = f"{arxiv_id}_summary.txt"
    if os.path.exists(filename):
        return FileResponse(filename)
    return {"error": "Not found"}

@app.get("/")
async def root():
    return {
        "service": "LangGraph Agentic Summarizer",
        "nodes": ["identify_sections", "extract_info", "generate_summary", "evaluate_quality"],
        "framework": "LangGraph"
    }