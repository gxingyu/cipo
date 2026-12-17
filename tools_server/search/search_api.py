"""Query the local Wikipedia index."""
import time
from typing import Dict, List

import requests


def web_search(query, config):
    if not query or config.get("search_engine") != "local":
        raise ValueError("Expected a nonempty query and local search")
    return local_retrieval_search(
        query, url=config["local_search_url"],
        topk_retrieval=config["local_search_topk_retrieval"],
        topk_rerank=config["local_search_topk_rerank"],
    )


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
        POST {"queries": [query], "topk": N}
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
