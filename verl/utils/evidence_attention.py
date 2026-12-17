"""Scoring-only evidence access masks for Qwen2 and Qwen3.5.

All tokens/positions stay in the model. At each layer ordinary causal attention
is computed first; only the selected action query rows are recomputed with the
immediately preceding evidence K/V entries excluded. FlashAttention's bottom
right causal alignment is exact because those action queries form a suffix of
the retained keys. This avoids allocating a quadratic dense attention mask.
"""

from contextlib import contextmanager
from contextvars import ContextVar

import torch
from flash_attn import flash_attn_varlen_func
from flash_attn.bert_padding import pad_input, unpad_input

_STATE = ContextVar('evidence_attention_state', default=None)


def evidence_attention(module, query, key, value, attention_mask, scaling,
                       dropout=0.0, sliding_window=None, **kwargs):
    state = _STATE.get()
    if state is None or dropout or sliding_window is not None:
        raise ValueError('EVIDENCE scoring requires a frozen full-attention model and an active mask')
    padding, action_queries, evidence = state
    q, k, v = [x.transpose(1, 2).contiguous() for x in (query, key, value)]
    bsz, length = padding.shape
    qu, indices, cu, maximum, *_ = unpad_input(q, padding)
    ku = k.flatten(0, 1)[indices]
    vu = v.flatten(0, 1)[indices]
    ordinary = flash_attn_varlen_func(qu, ku, vu, cu, cu, maximum, maximum,
                                     dropout_p=0.0, softmax_scale=scaling, causal=True)
    output = pad_input(ordinary, indices, bsz, length)
    if evidence is None:
        return output, None

    queries, keys, values, locations, qlengths, klengths = [], [], [], [], [], []
    for row in range(bsz):
        qi = (action_queries[row] & padding[row].bool()).nonzero(as_tuple=True)[0]
        if not len(qi) or not evidence[row].any():
            continue
        ki = (padding[row].bool() & ~evidence[row] &
              (torch.arange(length, device=q.device) <= qi[-1])).nonzero(as_tuple=True)[0]
        if not torch.equal(ki[-len(qi):], qi):
            raise ValueError('EVIDENCE action queries must be a contiguous suffix after the evidence block')
        queries.append(q[row, qi]); keys.append(k[row, ki]); values.append(v[row, ki])
        locations.append((row, qi)); qlengths.append(len(qi)); klengths.append(len(ki))
    if queries:
        def cumulative(lengths):
            return torch.tensor([0] + lengths, dtype=torch.int32, device=q.device).cumsum(0, dtype=torch.int32)
        masked = flash_attn_varlen_func(
            torch.cat(queries), torch.cat(keys), torch.cat(values),
            cumulative(qlengths), cumulative(klengths), max(qlengths), max(klengths),
            dropout_p=0.0, softmax_scale=scaling, causal=True)
        offset = 0
        for row, qi in locations:
            output[row, qi] = masked[offset:offset + len(qi)]
            offset += len(qi)
    return output, None


@contextmanager
def evidence_scoring(model, padding, action_queries, evidence=None):
    """Replace only action-query outputs, preserving the original token positions."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    model_type = model.config.model_type
    if model_type not in ('qwen2', 'qwen3_5'):
        raise ValueError(f'Unsupported EVIDENCE evidence scorer model type: {model_type}')
    ALL_ATTENTION_FUNCTIONS.register('evidence_log_ratio', evidence_attention)
    configs = {id(m.config): m.config for m in model.modules() if hasattr(m, 'config')}
    previous = [(c, c._attn_implementation) for c in configs.values()]
    token = _STATE.set((padding, action_queries, evidence))
    hooks = []
    try:
        for config, _ in previous:
            config._attn_implementation = 'evidence_log_ratio'
        if model_type == 'qwen3_5' and evidence is not None:
            from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

            def mask_linear_queries(module, args, kwargs, ordinary):
                # Preserve the recurrent time steps and convolution offsets.
                # Recompute with evidence inputs zeroed, then copy only the
                # target query outputs. Other rows retain ordinary context.
                hidden = kwargs['hidden_states'].masked_fill(evidence[..., None], 0)
                masked = module.forward(**{**kwargs, 'hidden_states': hidden})
                return torch.where((action_queries & padding.bool())[..., None], masked, ordinary)

            hooks = [m.register_forward_hook(mask_linear_queries, with_kwargs=True)
                     for m in model.modules() if isinstance(m, Qwen3_5GatedDeltaNet)]
            if not hooks:
                raise ValueError('Qwen3.5 scorer found no gated-delta layers')
        yield padding if model_type == 'qwen3_5' else {'full_attention': None}
    finally:
        for hook in hooks:
            hook.remove()
        for config, implementation in previous:
            config._attn_implementation = implementation
        _STATE.reset(token)
