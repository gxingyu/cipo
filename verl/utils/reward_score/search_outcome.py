"""Shared QA outcome scoring and assistant masks for search experiments."""

import re
import string
from collections import Counter


def normalize_answer(text):
    text = str(text).lower().translate(str.maketrans('', '', string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())


def score_outcome(text, ground_truth):
    """Score the last generated answer against all aliases; malformed answers get 0."""
    matches = re.findall(r'<answer>(.*?)</answer>', text, flags=re.DOTALL)
    answer = matches[-1].strip() if matches else ''
    if isinstance(ground_truth, dict):
        aliases = ground_truth['target']
    else:
        aliases = ground_truth
    if isinstance(aliases, str):
        aliases = aliases.split('<|answer_split|>')
    prediction = normalize_answer(answer)
    em = f1 = 0.0
    for alias in aliases:
        target = normalize_answer(alias)
        if not target or not prediction or not matches:
            continue
        em = max(em, float(prediction == target))
        pred_tokens, target_tokens = prediction.split(), target.split()
        common = sum((Counter(pred_tokens) & Counter(target_tokens)).values())
        if common:
            f1 = max(f1, 2.0 * common / (len(pred_tokens) + len(target_tokens)))
    return {'em': em, 'f1': f1, 'format_valid': float(bool(matches and answer))}


def assistant_response_mask(responses, response_mask, tokenizer):
    """Keep assistant content/EOS, excluding observations, chat headers and padding.

    The first response follows an assistant generation header. Later assistants
    follow ChatML headers in the reconstructed multi-turn transcript.
    """
    header = tokenizer.encode('<|im_start|>assistant\n', add_special_tokens=False)
    end = tokenizer.encode('<|im_end|>', add_special_tokens=False)
    output = response_mask.clone().zero_()
    for row, response in enumerate(responses.tolist()):
        position = 0
        while position < len(response):
            stop = next((i for i in range(position, len(response) - len(end) + 1)
                         if response[i:i + len(end)] == end), None)
            if stop is None:
                output[row, position:] = 1
                break
            output[row, position:stop + len(end)] = 1
            position = next((i + len(header) for i in range(stop + len(end), len(response) - len(header) + 1)
                             if response[i:i + len(header)] == header), len(response))
    return output * response_mask
