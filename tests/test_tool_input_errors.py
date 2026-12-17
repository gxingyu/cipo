"""Invalid sampled tool input must not abort an otherwise valid training batch."""

import pytest

from tools_server.handler import Handler


def task(arguments):
    return {'tool_call': {'name': 'web_search', 'arguments': arguments}}


@pytest.mark.parametrize('arguments', [
    {}, None, [], '', {'query': ''}, {'query': ' \t\n'},
    {'query': None}, {'query': 12}, {'query': {}}, {'query': []},
    {'query': ['']}, {'query': [None]}, {'query': [['nested']]},
    {'query': [{'nested': 'query'}]}, {'query': ['', 'outside budget']},
])
def test_invalid_inputs_return_observation_without_backend_call(tmp_path, monkeypatch, arguments):
    def unexpected_call(*args):
        raise AssertionError('Invalid model input reached retrieval backend')

    monkeypatch.setattr('tools_server.handler.web_search', unexpected_call)
    handler = Handler({'cache_dir': str(tmp_path), 'max_queries_per_call': 1,
                       'strict_tool_errors': True})
    result = handler.handle_all([task(arguments)])
    assert result[0]['content'].startswith('Invalid web_search arguments:')
    assert handler.search_cache == {}


def test_mixed_batch_keeps_valid_query_bytes_results_and_cache(tmp_path, monkeypatch):
    calls = []

    def search(query, config):
        calls.append(query)
        return [{'title': 'France', 'link': 'wiki:France', 'snippet': 'Paris'}]

    monkeypatch.setattr('tools_server.handler.web_search', search)
    handler = Handler({'cache_dir': str(tmp_path), 'max_queries_per_call': 1,
                       'strict_tool_errors': True})
    query = '  France capital?  '
    result = handler.handle_all([task({'query': ['']}), task({'query': [query]}),
                                 task({'query': query})])
    assert result[0]['content'].startswith('Invalid web_search arguments:')
    assert calls == [query]
    expected = [{'search_query': query, 'web_page_info_list': [
        {'title': 'France', 'url': 'wiki:France', 'quick_summary': 'Paris'}]}]
    assert result[1]['content'] == result[2]['content'] == expected
    assert handler._handle_web_search({'query': query}) == expected
    assert calls == [query]


def test_strict_backend_failure_still_aborts_batch(tmp_path, monkeypatch):
    def failed_search(*args):
        raise ConnectionError('retrieval unavailable')

    monkeypatch.setattr('tools_server.handler.web_search', failed_search)
    handler = Handler({'cache_dir': str(tmp_path), 'strict_tool_errors': True})
    with pytest.raises(ConnectionError, match='retrieval unavailable'):
        handler.handle_all([task({'query': ['']}), task({'query': ['valid query']})])
    assert handler.search_cache == {}
