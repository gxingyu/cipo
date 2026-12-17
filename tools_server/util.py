"""
IGPO Tool Server - Utilities (Web Search Only)
"""

import os
import json
import time
import uuid
import datetime
import threading
import traceback
from typing import List, Dict, Any


def string_to_uuid(input_string: str) -> str:
    """Convert string to deterministic UUID."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, str(input_string)))


class FileSystemReader:
    """Simple local file system reader."""
    
    def __init__(self, **kwargs):
        pass
    
    def read_file(self, file_path: str) -> bytes:
        with open(file_path, 'rb') as f:
            return f.read()
    
    def write_file(self, file_path: str, content: Any, append: bool = False) -> bool:
        if isinstance(content, str):
            content = content.encode('utf-8')
        os.makedirs(os.path.dirname(file_path) or '.', exist_ok=True)
        with open(file_path, 'ab' if append else 'wb') as f:
            f.write(content)
        return True
    
    def exists(self, file_path: str) -> bool:
        return os.path.exists(file_path) and not os.path.isdir(file_path)


class MessageClient:
    """Task submission client for web search."""
    
    def __init__(self, path: str = './cache/task_queue', **kwargs):
        self.path = path
        self._handler = None
    
    def submit_tasks(self, task_list: List[Dict]) -> List[Dict]:
        """Submit tasks and get results."""
        if not task_list:
            return task_list
        
        # Lazy init handler
        if self._handler is None:
            from tools_server.handler import Handler
            config = self._load_config()
            self._handler = Handler(config)
        
        try:
            return self._handler.handle_all(task_list)
        except Exception as e:
            if self._handler.config.get('strict_tool_errors', False):
                raise
            print(f"[MessageClient] Error: {e}")
            traceback.print_exc()
            for task in task_list:
                if 'content' not in task:
                    task['content'] = f"Error: {str(e)}"
            return task_list
    
    def _load_config(self) -> Dict:
        """Load config from yaml."""
        config_path = os.path.join(os.path.dirname(__file__), 'config.yaml')
        import yaml
        with open(config_path) as f:
            return yaml.safe_load(f)
