from typing import List, Dict, Optional, TypedDict, Annotated
import operator

class AgentState(TypedDict):
    """State maintained throughout agentic process"""
    # Input
    arxiv_url: str
    paper_id: str
    
    # Paper data
    pdf_path: Optional[str]
    full_text: Optional[str]
    title: Optional[str]
    
    # Agent decisions
    sections: List[Dict]  # Identified sections
    extracted_info: Dict[str, Dict]  # Info from each section
    current_summary: Optional[str]
    quality_score: Optional[float]
    gaps: List[str]
    
    # Control flow
    iteration: int
    max_iterations: int
    messages: Annotated[List[Dict], operator.add]  # Chat history
    thoughts: List[str]  # Agent reasoning log