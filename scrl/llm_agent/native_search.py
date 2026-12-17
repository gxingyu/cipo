"""Keep sampled search-action IDs and insert tool/template tokens explicitly."""

from dataclasses import dataclass, field

import torch
from torch.nn.utils.rnn import pad_sequence

from verl import DataProto


def pad_ids(rows, pad_id, *, side='right'):
    ids = [torch.as_tensor(row, dtype=torch.long) for row in rows]
    padded = pad_sequence(ids, batch_first=True, padding_value=pad_id, padding_side=side)
    if padded.shape[1] == 0:
        padded = torch.full((len(rows), 1), pad_id, dtype=torch.long)
    offsets = torch.arange(padded.shape[1])
    lengths = torch.tensor([len(row) for row in ids]).unsqueeze(1)
    attention = offsets < lengths if side == 'right' else offsets >= padded.shape[1] - lengths
    return padded, attention.long()


@dataclass
class SearchTranscript:
    prompt_ids: list[int]
    continuation_ids: list[int] = field(default_factory=list)
    turn_ids: list[int] = field(default_factory=list)

    def add_action(self, ids, step):
        self.continuation_ids.extend(ids)
        self.turn_ids.extend([step] * len(ids))

    def add_tool(self, tokenizer, messages):
        # Qwen ChatML renders a completed assistant message and then a user
        # tool observation. Verify the textual boundary on the actual messages.
        assistant_end = '<|im_end|>'
        prefix = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=False)
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if not prefix.endswith(assistant_end + '\n') or not rendered.startswith(prefix):
            raise ValueError('The native search path requires a prefix-stable ChatML tool template')
        suffix = '\n' + rendered[len(prefix):]
        if not self.continuation_ids or self.continuation_ids[-1] != tokenizer.convert_tokens_to_ids(assistant_end):
            suffix = assistant_end + suffix
        if not suffix.rstrip().endswith('<think>'):
            suffix += '<think>'
        ids = tokenizer.encode(suffix, add_special_tokens=False)
        self.continuation_ids.extend(ids)
        self.turn_ids.extend([-1] * len(ids))

    def context_ids(self):
        return self.prompt_ids + self.continuation_ids


def pack_transcripts(transcripts, pad_id):
    prompts, prompt_mask = pad_ids([row.prompt_ids for row in transcripts], pad_id, side='left')
    responses, response_mask = pad_ids([row.continuation_ids for row in transcripts], pad_id)
    turn_ids, _ = pad_ids([row.turn_ids for row in transcripts], -1)
    attention = torch.cat((prompt_mask, response_mask), dim=1)
    position = (attention.cumsum(dim=1) - 1).clamp_min_(0) * attention
    return DataProto.from_dict({
        'prompts': prompts,
        'responses': responses,
        'input_ids': torch.cat((prompts, responses), dim=1),
        'attention_mask': attention,
        'position_ids': position,
        'loss_mask': turn_ids.ge(0).long(),
    }), turn_ids
