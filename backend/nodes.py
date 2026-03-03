from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema import HumanMessage, SystemMessage
from state import AgentState
from tools import find_section
import json
import config

# Initialize Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    google_api_key=config.GEMINI_API_KEY,
    temperature=0.2
)

# Node 1: Identify Sections
def identify_sections_node(state: AgentState) -> AgentState:
    """Agent decides what sections are important"""
    
    prompt = f"""
    You are an AI research agent. Identify the key sections in this paper.
    
    Paper text (first 2000 chars):
    {state['full_text'][:2000]}
    
    Return JSON with:
    {{
        "sections": [
            {{"title": "section name", "importance": "high/medium/low"}}
        ],
        "reasoning": "why these sections matter"
    }}
    """
    
    response = llm.invoke([HumanMessage(content=prompt)])
    
    try:
        result = json.loads(response.content)
        state['sections'] = result.get('sections', [])
        state['thoughts'].append(f"📚 Identified {len(state['sections'])} sections")
    except:
        state['sections'] = []
        state['thoughts'].append("⚠️ Failed to identify sections")
    
    return state

# Node 2: Extract Information
def extract_info_node(state: AgentState) -> AgentState:
    """Agent extracts key info from important sections"""
    
    # Get high-importance sections not yet extracted
    sections_to_extract = [
        s for s in state['sections'] 
        if s.get('importance') == 'high' 
        and s['title'] not in state['extracted_info']
    ]
    
    for section in sections_to_extract[:2]:  # Limit per iteration
        content = find_section(state['full_text'], section['title'])
        
        prompt = f"""
        Extract key information from this section.
        
        Section: {section['title']}
        Content: {content[:1500]}
        
        Return JSON with:
        {{
            "key_points": ["point1", "point2", "point3"],
            "key_numbers": ["any important values"]
        }}
        """
        
        response = llm.invoke([HumanMessage(content=prompt)])
        
        try:
            state['extracted_info'][section['title']] = json.loads(response.content)
            state['thoughts'].append(f"🔍 Extracted from {section['title']}")
        except:
            state['extracted_info'][section['title']] = {"key_points": []}
    
    return state

# Node 3: Generate Summary
def generate_summary_node(state: AgentState) -> AgentState:
    """Generate current summary from extracted info"""
    
    extracted_text = ""
    for section, data in state['extracted_info'].items():
        points = data.get('key_points', [])
        extracted_text += f"\n{section}:\n" + "\n".join([f"- {p}" for p in points[:2]])
    
    prompt = f"""
    Write a summary of this paper using the extracted information.
    
    Title: {state['title']}
    Extracted information: {extracted_text}
    
    Format:
    PROBLEM: (2-3 sentences)
    METHOD: (3-4 sentences)  
    KEY FINDINGS: (bullet points)
    LIMITATIONS: (1-2 sentences)
    CONTRIBUTION: (1-2 sentences)
    """
    
    response = llm.invoke([HumanMessage(content=prompt)])
    state['current_summary'] = response.content
    state['thoughts'].append("✍️ Generated summary")
    
    return state

# Node 4: Evaluate Quality
def evaluate_quality_node(state: AgentState) -> AgentState:
    """Agent evaluates summary and identifies gaps"""
    
    prompt = f"""
    Evaluate this paper summary. What's missing?
    
    Summary:
    {state['current_summary']}
    
    Return JSON with:
    {{
        "score": 0-10,
        "gaps": ["missing item 1", "missing item 2"],
        "feedback": "how to improve"
    }}
    """
    
    response = llm.invoke([HumanMessage(content=prompt)])
    
    try:
        result = json.loads(response.content)
        state['quality_score'] = result.get('score', 0)
        state['gaps'] = result.get('gaps', [])
        state['thoughts'].append(f"📊 Quality: {state['quality_score']}/10")
        
        if state['gaps']:
            state['thoughts'].append(f"⚠️ Gaps: {', '.join(state['gaps'][:2])}")
    except:
        state['quality_score'] = 0
        state['gaps'] = []
    
    return state

# Node 5: Decide Next Action (Conditional)
def should_continue(state: AgentState) -> str:
    """Decide next step based on quality"""
    
    if state['quality_score'] >= 7 or state['iteration'] >= state['max_iterations']:
        return "complete"
    
    # Check if we have more sections to extract
    extracted_titles = set(state['extracted_info'].keys())
    important_titles = {s['title'] for s in state['sections'] if s.get('importance') == 'high'}
    
    if important_titles - extracted_titles:
        return "extract_more"
    
    return "improve_summary"