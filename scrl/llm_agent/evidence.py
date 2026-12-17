"""EVIDENCE rollout metadata and same-action teacher-forced scoring inputs."""

from bisect import bisect_right
from functools import lru_cache
import json

import numpy as np
import torch

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor
from verl.utils.reward_score.search_outcome import assistant_response_mask


def occurrences(ids, pattern):
    return [i for i in range(len(ids) - len(pattern) + 1) if ids[i:i + len(pattern)] == pattern]


_VISIBLE_BYTES = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
_BYTE_DECODER = {chr(value): value for value in _VISIBLE_BYTES}
_BYTE_DECODER.update({chr(256 + i): value for i, value in
                     enumerate(x for x in range(256) if x not in _VISIBLE_BYTES)})


@lru_cache(maxsize=160000)
def _token_bytes(token):
    # Qwen2's reversible byte-level vocabulary. This maps original tokens to
    # byte offsets without decode/re-tokenize, including punctuation/tag merges.
    # The model vocabulary has padding IDs absent from the tokenizer. Its
    # decoder emits no text for these IDs, but the original token still stays
    # in every scoring input and keeps a zero-width byte offset here.
    if token is None:
        return b''
    return bytes(_BYTE_DECODER[character] for character in token)


def token_byte_offsets(tokenizer, ids):
    pieces = [_token_bytes(token) for token in tokenizer.convert_ids_to_tokens(ids)]
    ends = np.cumsum([len(piece) for piece in pieces]).tolist()
    return b''.join(pieces), [0] + ends[:-1], ends


def scoring_masks(tokenizer, prompt, response):
    """Mask the latest evidence and the following think/search action only.

    The rollout pre-fills <think>; its query states belong to the next action
    too, including the state predicting the first sampled token. No supplied
    opening-tag tokens are included in the scored likelihood/token denominator.
    """
    p, r = prompt.tolist(), response.tolist()
    evidence = torch.zeros(len(p) + len(r), dtype=torch.bool)
    queries = torch.zeros_like(evidence)
    scored = torch.zeros(len(r), dtype=torch.bool)
    prefix, pstarts, pends = token_byte_offsets(tokenizer, p)
    start = prefix.rfind(b'<tool_response>')
    if start < 0:
        return evidence, queries, scored
    close = prefix.find(b'</tool_response>', start)
    if close < 0:
        raise ValueError('EVIDENCE prompt has an unclosed evidence block')
    end = close + len(b'</tool_response>')
    for i, (left, right) in enumerate(zip(pstarts, pends)):
        evidence[i] = left < end and right > start
    # Qwen3.5's native template puts a newline after the supplied tag.
    think_prefix = prefix.rstrip()
    if not think_prefix.endswith(b'<think>'):
        raise ValueError('EVIDENCE rollout prompt must end with the original <think> prefix')
    # All sampled text before the answer/EOS is this turn's reasoning and tool
    # action, including partial actions truncated at the existing token budget.
    raw, _, rends = token_byte_offsets(tokenizer, r)
    if not raw:
        return evidence, queries, scored
    stops = [len(raw)]
    for marker in [b'<answer>', b'<|im_end|>', b'<|endoftext|>']:
        where = raw.find(marker)
        if where >= 0:
            stops.append(where)
    stop = bisect_right(rends, min(stops))
    scored[:stop] = True
    if stop:
        first_query = bisect_right(pends, len(think_prefix) - len(b'<think>'))
        queries[first_query:len(p) + stop] = True
    return evidence, queries, scored


def target_action_type(tokenizer, response):
    """Classify the sampled target, without changing tokens or scoring scope."""
    raw, _, _ = token_byte_offsets(tokenizer, response.tolist())
    if b'</think>' not in raw:
        return 'invalid'
    if b'<answer>' in raw:
        return 'answer' if b'</answer>' in raw else 'invalid'
    try:
        payload = raw.split(b'<tool_call>', 1)[1].split(b'</tool_call>', 1)
        if len(payload) != 2:
            return 'invalid'
        call = json.loads(payload[0])
        return 'search' if call.get('name') and 'arguments' in call else 'invalid'
    except (IndexError, ValueError, AttributeError, UnicodeDecodeError):
        return 'invalid'


def score_collected_turns(tokenizer, worker_group, turns, num_samples, world_size):
    records = [[] for _ in range(num_samples)]
    for turn in turns:
        for row in turn['activate_list']:
            if len(records[row]) != turn['step']:
                raise ValueError('Non-contiguous EVIDENCE rollout turn metadata')
            records[row].append({'turn': turn['step'], 'valid': False, 'reward': 0.0,
                                 'reason': 'no_following_action'})
    for turn in turns:
        step = turn['step']
        if step == 0:
            continue
        prompt, response = turn['prompt_input_ids'], turn['response_input_ids']
        p, r = prompt.shape[1], response.shape[1]
        sampled_attention = turn.get('response_attention_mask')
        if sampled_attention is None:
            sampled_attention = response != tokenizer.pad_token_id
        attention = torch.cat([turn['prompt_attention_mask'], sampled_attention.long()], -1)
        position = torch.cat([turn['prompt_position_ids'],
                              turn['prompt_attention_mask'].sum(-1, keepdim=True) + torch.arange(r)], -1)
        evidence, queries, scores = zip(*(scoring_masks(tokenizer, a, b) for a, b in zip(prompt, response)))
        evidence, queries, scores = map(torch.stack, (evidence, queries, scores))
        valid = scores.any(-1) & evidence.any(-1)
        valid_rows = valid.nonzero(as_tuple=True)[0]
        if not len(valid_rows):
            for row in turn['activate_list']:
                records[row][step - 1]['reason'] = 'no_scoreable_next_action'
            continue
        data = DataProto.from_dict({
            'input_ids': torch.cat([prompt, response], -1)[valid_rows],
            'responses': response[valid_rows], 'attention_mask': attention[valid_rows],
            'position_ids': position[valid_rows], 'evidence_token_mask': evidence[valid_rows],
            'action_query_mask': queries[valid_rows], 'log_ratio_score_mask': scores[valid_rows],
        })
        data, _ = pad_dataproto_to_divisor(data, world_size)
        result = worker_group.compute_log_ratio(data).batch
        for local, source in enumerate(valid_rows.tolist()):
            row = turn['activate_list'][source]
            value = float(result['log_ratio'][local])
            if not np.isfinite(value):
                raise ValueError('Non-finite EVIDENCE log ratio reward')
            records[row][step - 1] = {
                'turn': step - 1, 'target_turn': step, 'valid': True, 'reward': value,
                'target_action_type': target_action_type(tokenizer, response[source]),
                'unmapped_target_tokens': sum(token is None for token in
                    tokenizer.convert_ids_to_tokens(response[source].tolist())),
                'visible_logprob': float(result['visible_logprob'][local]),
                'masked_logprob': float(result['masked_logprob'][local]),
                'target_tokens': int(scores[source].sum()), 'evidence_tokens': int(evidence[source].sum()),
            }
    return records


def attach_turn_metadata(output, records, tokenizer, *, native_turn_ids=None):
    responses = output.batch['responses']
    padding = output.batch['attention_mask'][:, -responses.shape[1]:] if responses.shape[1] else responses
    if native_turn_ids is not None:
        turns = native_turn_ids
        if not torch.equal(turns.ge(0), output.batch['loss_mask'].bool()):
            raise ValueError('Native action span and loss mask disagree')
        for row, trajectory in enumerate(records):
            ids = turns[row][turns[row] >= 0]
            counts = torch.bincount(ids, minlength=len(trajectory)).tolist()
            if len(counts) != len(trajectory) or any(count <= 0 for count in counts[:-1]):
                raise ValueError('Native action positions lack EVIDENCE turn metadata')
            for count, entry in zip(counts, trajectory, strict=True):
                entry['action_token_count'] = count
                if count == 0:
                    if entry['valid']:
                        raise ValueError('Cannot attach log ratio to an empty action')
                    entry['empty_action'] = True
    else:
        actions = assistant_response_mask(responses, padding, tokenizer).bool()
        turns = torch.full_like(responses, -1)
        for row, trajectory in enumerate(records):
            starts = (actions[row] & ~torch.cat([torch.tensor([False]), actions[row, :-1]])).nonzero(as_tuple=True)[0]
            ends = (actions[row] & ~torch.cat([actions[row, 1:], torch.tensor([False])])).nonzero(as_tuple=True)[0]
            if not padding[row].any() and len(trajectory) == 1 and not trajectory[0]['valid']:
                trajectory[0]['empty_action'] = True
                trajectory[0]['action_token_count'] = 0
                continue
            if len(starts) != len(trajectory):
                raise ValueError(f'EVIDENCE action/turn alignment mismatch: {len(starts)} != {len(trajectory)} '
                                 f'(row={row}, response_tokens={int(padding[row].sum())})')
            for turn, (start, end) in enumerate(zip(starts, ends)):
                turns[row, start:end + 1] = turn
                trajectory[turn]['action_token_count'] = int(end - start + 1)
    output.batch['evidence_turn_ids'] = turns
    metadata = np.empty(len(records), dtype=object)
    metadata[:] = records
    output.non_tensor_batch['evidence_turns'] = metadata
    output.meta_info['evidence_empty_action_trajectories'] = sum(
        any(entry.get('empty_action', False) for entry in trajectory) for trajectory in records)
