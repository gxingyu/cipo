"""
IGPO Tool Server - Web Search API

Supports:
- Serper API (Google search)
- Azure Bing Search API

Reference: DeepResearcher/scrl/handler/web_search_agent/search/search_api.py
"""

import json
import time
import http.client
import requests
from typing import List, Dict, Any, Optional


def web_search(query: str, config: Dict[str, Any]) -> List[Dict]:
    """
    Unified web search function.
    
    Args:
        query: Search query string
        config: Configuration dictionary with search engine settings
        
    Returns:
        List of search results with 'title', 'link', 'snippet' keys
    """
    if not query:
        raise ValueError("Search query cannot be empty")
    
    # Mock mode for testing without network
    if config.get('mock_mode', False):
        return mock_search_results(query)
    
    search_engine = config.get('search_engine', 'google')
    
    if search_engine == 'google':
        return serper_google_search(
            query=query,
            serper_api_key=config.get('serper_api_key', ''),
            top_k=config.get('search_top_k', 10),
            region=config.get('search_region', 'us'),
            lang=config.get('search_lang', 'en')
        )
    elif search_engine == 'bing':
        return azure_bing_search(
            query=query,
            subscription_key=config.get('azure_bing_search_subscription_key', ''),
            mkt=config.get('azure_bing_search_mkt', 'en-US'),
            top_k=config.get('search_top_k', 10)
        )
    elif search_engine == 'local':
        return local_retrieval_search(
            query=query,
            url=config.get('local_search_url', 'http://127.0.0.1:8000/retrieve'),
            topk_retrieval=config.get('local_search_topk_retrieval', 10),
            topk_rerank=config.get('local_search_topk_rerank', 3),
        )
    else:
        raise ValueError(f"Unknown search engine: {search_engine}")


def serper_google_search(
    query: str,
    serper_api_key: str,
    top_k: int = 10,
    region: str = "us",
    lang: str = "en",
    max_retries: int = 3,
    retry_delay: float = 1.0
) -> List[Dict]:
    """
    Search using Serper API (Google search).
    
    Get your API key from: https://serper.dev/
    
    Args:
        query: Search query
        serper_api_key: Serper API key
        top_k: Number of results to return
        region: Search region (e.g., 'us', 'cn')
        lang: Search language (e.g., 'en', 'zh')
        max_retries: Maximum retry attempts
        retry_delay: Delay between retries
        
    Returns:
        List of search results
    """
    if not serper_api_key:
        print("[WARNING] Serper API key not configured. Returning empty results.")
        return []
    
    for attempt in range(max_retries):
        try:
            conn = http.client.HTTPSConnection("google.serper.dev")
            payload = json.dumps({
                "q": query,
                "num": top_k,
                "gl": region,
                "hl": lang,
            })
            headers = {
                'X-API-KEY': serper_api_key,
                'Content-Type': 'application/json'
            }
            conn.request("POST", "/search", payload, headers)
            res = conn.getresponse()
            data = json.loads(res.read().decode("utf-8"))
            
            if not data:
                raise Exception("Empty response from Serper API")
            
            if "organic" not in data:
                print(f"[WARNING] No organic results for query: '{query}'")
                return []
            
            results = data["organic"]
            print(f"[Search] Serper search success: {len(results)} results")
            return results
            
        except Exception as e:
            print(f"[Search] Serper API error (attempt {attempt + 1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                time.sleep(retry_delay)
    
    print(f"[Search] Serper search failed after {max_retries} attempts")
    return []


def azure_bing_search(
    query: str,
    subscription_key: str,
    mkt: str = "en-US",
    top_k: int = 10,
    max_retries: int = 3,
    retry_delay: float = 1.0
) -> List[Dict]:
    """
    Search using Azure Bing Search API.
    
    Get your key from: https://azure.microsoft.com/en-us/services/cognitive-services/bing-web-search-api/
    
    Args:
        query: Search query
        subscription_key: Azure subscription key
        mkt: Market code (e.g., 'en-US', 'zh-CN')
        top_k: Number of results to return
        max_retries: Maximum retry attempts
        retry_delay: Delay between retries
        
    Returns:
        List of search results with 'title', 'link', 'snippet' keys
    """
    if not subscription_key:
        print("[WARNING] Azure Bing subscription key not configured. Returning empty results.")
        return []
    
    params = {'q': query, 'mkt': mkt, 'count': top_k}
    headers = {'Ocp-Apim-Subscription-Key': subscription_key}
    
    for attempt in range(max_retries):
        try:
            response = requests.get(
                "https://api.bing.microsoft.com/v7.0/search",
                headers=headers,
                params=params,
                timeout=30
            )
            response.raise_for_status()
            json_response = response.json()
            
            results = []
            if 'webPages' in json_response and 'value' in json_response['webPages']:
                for e in json_response['webPages']['value']:
                    results.append({
                        "title": e.get('name', ''),
                        "link": e.get('url', ''),
                        "snippet": e.get('snippet', '')
                    })
            
            print(f"[Search] Bing search success: {len(results)} results")
            return results
            
        except Exception as e:
            print(f"[Search] Bing API error (attempt {attempt + 1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                time.sleep(retry_delay)
    
    print(f"[Search] Bing search failed after {max_retries} attempts")
    return []


# For local wiki search (optional, requires separate setup)
def local_wiki_search(query: str, config: Dict[str, Any]) -> str:
    """
    Search local Wikipedia index.
    
    Requires a local wiki search server running at the configured URL.
    See: https://github.com/your-wiki-search-repo
    
    Args:
        query: Search query
        config: Configuration with wiki_search_url and wiki_search_topk
        
    Returns:
        Search results as string
    """
    wiki_url = config.get('wiki_search_url', 'http://127.0.0.1:8000/retrieve')
    topk = config.get('wiki_search_topk', 3)
    
    try:
        response = requests.post(
            wiki_url,
            json={"query": query, "topk": topk},
            timeout=30
        )
        response.raise_for_status()
        return response.text
    except Exception as e:
        print(f"[Search] Local wiki search error: {e}")
        return f"Error: Local wiki search failed - {str(e)}"


def local_retrieval_search(
    query: str,
    url: str = 'http://127.0.0.1:8000/retrieve',
    topk_retrieval: int = 10,
    topk_rerank: int = 3,
    max_retries: int = 3,
    retry_delay: float = 2.0
) -> List[Dict]:
    """
    Search using a local retrieval service (Search-R1 style).

    The service is expected at `url` (e.g. http://127.0.0.1:8000/retrieve).
    Request format:
        POST {"queries": [query], "topk_retrieval": N, "topk_rerank": K}
    Response format:
        {"result": [["doc_text_1", "doc_text_2", ...]]}

    Returns a list of dicts with 'title', 'link', 'snippet' keys so that
    the rest of the handler pipeline stays compatible.
    """
    last_error = None
    for attempt in range(max_retries):
        try:
            response = requests.post(
                url,
                json={
                    "queries": [query],
                    "topk": topk_retrieval,
                },
                timeout=120,
            )
            response.raise_for_status()
            data = response.json()

            # data["result"] is a list-of-lists: one list per query
            docs = data['result'][0]  # one query per request; accepts text or structured passages

            results = []
            for i, doc_text in enumerate(docs):
                if isinstance(doc_text, dict):
                    document = doc_text.get('document', doc_text)
                    doc_text = document['contents']
                # doc_text may start with a title like `"Title"\nContent`
                # Extract title from first line if present
                lines = doc_text.strip().split('\n', 1)
                if len(lines) == 2 and lines[0].startswith('"') and lines[0].endswith('"'):
                    title = lines[0].strip('"')
                    snippet = lines[1].strip()
                else:
                    title = f"Document {i + 1}"
                    snippet = doc_text.strip()
                results.append({
                    "title": title,
                    "link": "",          # local docs have no URL
                    "snippet": snippet,
                })

            print(f"[Search] Local retrieval success: {len(results)} results for '{query}'")
            if len(results) < topk_rerank:
                raise ValueError(f'Expected at least {topk_rerank} retrieved documents, got {len(results)}')
            return results[:topk_rerank]

        except Exception as e:
            last_error = e
            print(f"[Search] Local retrieval error (attempt {attempt + 1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                time.sleep(retry_delay)

    raise RuntimeError(f'Local retrieval failed after {max_retries} attempts') from last_error


def mock_search_results(query: str) -> List[Dict]:
    """
    Generate mock search results for testing without network.
    
    Args:
        query: Search query string
        
    Returns:
        List of mock search results
    """
    print(f"[Search] Mock mode: generating fake results for '{query}'")
    return [
        {
            "title": f"Mock Result 1 for: {query}",
            "link": f"https://example.com/result1?q={query.replace(' ', '+')}",
            "snippet": f"This is a mock search result for the query '{query}'. It contains relevant information about the topic."
        },
        {
            "title": f"Mock Result 2 for: {query}",
            "link": f"https://example.org/result2?q={query.replace(' ', '+')}",
            "snippet": f"Another mock result providing details about '{query}'. This simulates real search engine output."
        },
        {
            "title": f"Mock Result 3 for: {query}",
            "link": f"https://test.com/result3?q={query.replace(' ', '+')}",
            "snippet": f"Third mock result for '{query}'. Use mock_mode=True in config to enable this feature."
        }
    ]


if __name__ == "__main__":
    # Test search
    print("Testing Serper Google search...")
    results = serper_google_search("test query", "your_api_key_here", top_k=3)
    print(f"Results: {results}")
