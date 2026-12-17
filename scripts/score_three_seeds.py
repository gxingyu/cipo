"""Recompute the three-seed test table from one fixed-weight evaluation."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from scripts.score_test import load_test
from verl.utils.reward_score.search_outcome import score_outcome

SEEDS = (42, 43, 44)
BENCHMARKS = {
    'nq': 'NQ', 'tq': 'TQ', 'hotpotqa': 'HotpotQA', '2wiki': '2Wiki',
    'musique': 'MuSiQue', 'Bamboogle': 'Bamboogle', 'popqa': 'PopQA',
}
SAMPLING = {'temperature': 0.7, 'top_p': 1.0, 'top_k': -1, 'n': 1}


def score_seed(rows, predictions, seed, step):
    groups = defaultdict(list)
    with predictions.open(encoding='utf-8') as stream:
        for i, (row, line) in enumerate(zip(rows, stream, strict=True)):
            record = json.loads(line)
            dataset = row['data_source']
            gold = row['reward_model']['ground_truth']
            if (record['eval_seed'] != seed or record['step'] != step
                    or record['dataset'] != dataset
                    or record['question_id'] != str(row['extra_info']['index'])
                    or record['ground_truth'] != gold):
                raise ValueError(f'Mismatched prediction at seed {seed}, row {i}')
            # Tool observations may themselves contain answer tags.
            scores = score_outcome(record['assistant_output'], gold)
            if any(scores[k] != record[f'{k}_scores'] for k in ('f1', 'em')):
                raise ValueError(f'Inconsistent outcome at seed {seed}, row {i}')
            groups[dataset].append(scores)
    if groups.keys() != BENCHMARKS.keys():
        raise ValueError('Expected all seven test benchmarks')
    return {metric: {label: mean(s[metric] for s in groups[key])
                     for key, label in BENCHMARKS.items()} for metric in ('f1', 'em')}


def summarize(run):
    rows = load_test()
    per_seed = {}
    identity = None
    for seed in SEEDS:
        folder = run / 'validation' / f'seed-{seed}'
        metrics = json.loads((folder / 'metrics.json').read_text())
        step = metrics['checkpoint_step']
        current = (metrics['run_id'], step)
        if identity is None:
            identity = current
        if (current != identity or metrics['eval_seed'] != seed or metrics['val/num_examples'] != len(rows)
                or any(metrics[k] != v for k, v in SAMPLING.items())):
            raise ValueError(f'Inconsistent run, checkpoint or sampling settings for seed {seed}')
        per_seed[seed] = score_seed(rows, folder / f'{step}.jsonl', seed, step)

    # Average within each benchmark across seeds before macro averaging.
    averages = {metric: {label: mean(per_seed[s][metric][label] for s in SEEDS)
                         for label in BENCHMARKS.values()} for metric in ('f1', 'em')}
    for result in [*per_seed.values(), averages]:
        for scores in result.values():
            scores['Avg.'] = mean(scores.values())
    return dict(checkpoint_step=step, questions_per_seed=len(rows), sampling=SAMPLING,
                per_seed=per_seed, mean=averages)


def write_report(run, result):
    (run / 'scores.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    with (run / 'scores.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        labels = [*BENCHMARKS.values(), 'Avg.']
        writer.writerow(['Metric', 'Seed', *labels])
        for metric in ('f1', 'em'):
            for seed, scores in [*result['per_seed'].items(), ('mean', result['mean'])]:
                writer.writerow([metric.upper(), seed, *(f'{scores[metric][k]:.3f}' for k in labels)])
    print((run / 'scores.csv').read_text(), end='')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    write_report(args.run, summarize(args.run))
