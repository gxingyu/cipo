"""Recompute the seven benchmark means from a complete greedy evaluation."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import pyarrow.parquet as pq

from verl.utils.reward_score.search_outcome import score_outcome


def load_test():
    test = Path(__file__).resolve().parents[1] / 'data/test.parquet'
    if sha256(test.read_bytes()).hexdigest() != '30c21c7da1872af08d7db1aacb5f45a57d0a7f038dd7f7baed51231bf6c5e10e':
        raise ValueError('Expected the original data/test.parquet')
    return pq.read_table(test).to_pylist()


def score_file(predictions):
    groups = defaultdict(list)
    with predictions.open(encoding='utf-8') as stream:
        for i, (row, line) in enumerate(zip(load_test(), stream, strict=True)):
            record = json.loads(line)
            gold = row['reward_model']['ground_truth']
            if gold != record['ground_truth'] or row['prompt'][0]['content'].strip() not in record['input']:
                raise ValueError(f'Question or answer mismatch at row {i}')
            groups[row['data_source']].append(score_outcome(record['output'], gold))
    for name, scores in groups.items():
        print(f'{name:12} {len(scores):4}  ' + '  '.join(
            f'{k} {100 * mean(s[k] for s in scores):.4f}' for k in ('f1', 'em')))
    return {k: mean(mean(s[k] for s in scores) for scores in groups.values()) for k in ('f1', 'em')}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions', type=Path)
    metrics = score_file(parser.parse_args().predictions)
    print(f"Macro F1 {100 * metrics['f1']:.4f}%   Macro EM {100 * metrics['em']:.4f}%")
