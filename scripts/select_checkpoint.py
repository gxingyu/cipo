"""Select a checkpoint using only development scores in a completed run."""
import argparse
import json
from pathlib import Path


def select(run):
    scores = {}
    for step in range(40, 201, 40):
        metrics = json.loads((run / 'validation' / f'metric_step_{step}.json').read_text())
        if metrics['val/num_examples'] != 875:
            raise ValueError(f'Expected all 875 dev examples at step {step}')
        scores[step] = metrics['val/macro_f1']
    best = max(scores, key=scores.get)
    checkpoint = run / 'checkpoints' / f'global_step_{best}'
    if not (checkpoint / 'actor').is_dir():
        raise FileNotFoundError(checkpoint / 'actor')
    return checkpoint


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    print(select(parser.parse_args().run))
