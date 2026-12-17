"""
IGPO Tool Server - Tool Definitions (Web Search Only)
"""

from typing import Dict, Any

# Web Search Tool Definition
WEB_SEARCH_TOOL = {
    "name": "web_search",
    "description": "Search the local knowledge corpus and return the top 3 passages.",
    "inputs": {
        "query": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "maxItems": 1,
            "description": "A list containing one search query"
        }
    },
    "example": {"query": ["What is the capital of France?"]}
}


def get_tools(config: Dict[str, Any] = None) -> Dict[str, Dict]:
    """Get available tools (web_search only)."""
    return {"web_search": WEB_SEARCH_TOOL}


def get_tool_names(config: Dict[str, Any] = None) -> list:
    """Get list of available tool names."""
    return ["web_search"]
