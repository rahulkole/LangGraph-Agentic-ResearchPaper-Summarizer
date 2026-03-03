from langgraph.graph import StateGraph, END
from state import AgentState
from nodes import (
    identify_sections_node,
    extract_info_node,
    generate_summary_node,
    evaluate_quality_node,
    should_continue
)

def create_agent():
    """Build the LangGraph agent"""
    
    # Initialize graph
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("identify_sections", identify_sections_node)
    workflow.add_node("extract_info", extract_info_node)
    workflow.add_node("generate_summary", generate_summary_node)
    workflow.add_node("evaluate_quality", evaluate_quality_node)
    
    # Set entry point
    workflow.set_entry_point("identify_sections")
    
    # Add edges
    workflow.add_edge("identify_sections", "extract_info")
    workflow.add_edge("extract_info", "generate_summary")
    workflow.add_edge("generate_summary", "evaluate_quality")
    
    # Conditional edge based on quality
    workflow.add_conditional_edges(
        "evaluate_quality",
        should_continue,
        {
            "extract_more": "extract_info",
            "improve_summary": "generate_summary",
            "complete": END
        }
    )
    
    return workflow.compile()

# Initialize agent
agent = create_agent()