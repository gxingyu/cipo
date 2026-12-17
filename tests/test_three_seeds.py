"""Exercise the real evaluation loop with a fake inference engine and local tokenizers."""
import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf

from scripts import score_three_seeds as report
from scrl.llm_agent.generation import request_seed
from tests.test_search_r1_baseline import FakeClient, tokenizer
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from verl.workers.reward_manager.naive import NaiveRewardManager


def test_seeded_search_keeps_question_keys_through_padding_and_turns(tokenizer, monkeypatch, tmp_path):
    from verl.workers.rollout.vllm_rollout.vllm_rollout_spmd import SamplingParams, vLLMRollout

    monkeypatch.setenv('PET_NODE_RANK', '0')
    monkeypatch.setattr('verl.utils.debug.performance._get_current_mem_info', lambda: (0,) * 4)
    cfg = OmegaConf.merge(OmegaConf.load('verl/trainer/config/ppo_trainer.yaml'),
                          OmegaConf.load('verl/trainer/config/search_comparison.yaml'))
    cfg.trainer.val_only = True
    cfg.trainer.validation_data_dir = str(tmp_path / 'validation')
    cfg.trainer.experiment_name = 'sample'
    cfg.data.data_writing_path = str(tmp_path)
    cfg.actor_rollout_ref.model.path = 'local'
    cfg.actor_rollout_ref.rollout.val_kwargs = dict(do_sample=True, **report.SAMPLING)
    calls = []

    def generate(prompts, sampling_params, use_tqdm):
        assert len(prompts) == len(sampling_params) == 8
        assert all((p.n, p.temperature, p.top_p, p.top_k) == (1, 0.7, 1.0, -1) for p in sampling_params)
        calls.append([p.seed for p in sampling_params])
        answer = 'Done.</think><answer>Paris</answer><|im_end|>'
        search = 'Search.</think><tool_call>{"name":"web_search","arguments":{"query":["France"]}}</tool_call><|im_end|>'
        texts = [answer] * 8
        if len(calls) % 2:
            texts[1] = search
        return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=tokenizer.encode(
            text, add_special_tokens=False))]) for text in texts]

    actor = vLLMRollout.__new__(vLLMRollout)
    actor.config = cfg.actor_rollout_ref.rollout
    actor.inference_engine = SimpleNamespace(generate=generate)
    actor.pad_token_id = tokenizer.pad_token_id
    actor.sampling_params = SamplingParams(max_tokens=512)
    trainer = RayPPOTrainer.__new__(RayPPOTrainer)
    trainer.config, trainer.tokenizer = cfg, tokenizer
    trainer.actor_rollout_wg, trainer.client = actor, FakeClient()
    trainer.global_steps = 160
    trainer.val_reward_fn = NaiveRewardManager(tokenizer, 0, reward_mode='search_r1', outcome_reward='em')
    prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': 'France capital?'}],
                                            tokenize=False, add_generation_prompt=True)
    batch = dict(tokenizer([prompt] * 2, padding=True, return_tensors='pt'))
    batch['position_ids'] = (batch['attention_mask'].cumsum(-1) - 1).clamp(min=0)
    batch['reward_model'] = np.array([{'ground_truth': 'Rome<|answer_split|>Paris'}] * 2, dtype=object)
    batch['data_source'] = np.array(['nq', 'tq'], dtype=object)
    batch['extra_info'] = np.array([{'index': 'a'}, {'index': 'b'}], dtype=object)
    trainer.val_dataloader = [batch]
    trainer._evaluate_seeds(report.SEEDS)
    assert len(calls) == 6 and len({call[0] for call in calls}) == 6
    for i, seed in enumerate(report.SEEDS):
        first = request_seed(seed, 'nq', 'a', 0)
        assert calls[2*i] == [first, request_seed(seed, 'tq', 'b', 0)] + [first] * 6
        assert calls[2*i+1] == [request_seed(seed, 'tq', 'b', 1)] * 8
        folder = tmp_path / 'validation' / f'seed-{seed}'
        rows = [json.loads(line) for line in (folder / '160.jsonl').read_text().splitlines()]
        assert [r['question_id'] for r in rows] == ['a', 'b']
        assert all(r['eval_seed'] == seed and r['f1_scores'] == 1 for r in rows)
        assert '<tool_response>' not in rows[1]['assistant_output']
    assert actor.sampling_params.seed is None and actor.sampling_params.temperature == 1
    cfg.trainer.val_only = False
    with pytest.raises(ValueError, match='evaluation-only'):
        trainer._evaluate_seeds(report.SEEDS)


def test_macro_uses_unrounded_group_means_and_rejects_mixed_seeds(tmp_path, monkeypatch):
    rows = [{'data_source': ds, 'extra_info': {'index': i},
             'reward_model': {'ground_truth': 'Rome<|answer_split|>New York'}}
            for i, ds in enumerate([*report.BENCHMARKS, 'nq'])]
    monkeypatch.setattr(report, 'load_test', lambda: rows)
    for seed in report.SEEDS:
        folder = tmp_path / 'validation' / f'seed-{seed}'
        folder.mkdir(parents=True)
        metrics = dict(run_id='run', checkpoint_step=160, eval_seed=seed, **report.SAMPLING)
        metrics['val/num_examples'] = len(rows)
        (folder / 'metrics.json').write_text(json.dumps(metrics))
        with (folder / '160.jsonl').open('w') as stream:
            for i, row in enumerate(rows):
                hit = seed == 42 and i == 0
                record = dict(eval_seed=seed, step=160, dataset=row['data_source'], question_id=str(i),
                              ground_truth=row['reward_model']['ground_truth'], em_scores=0,
                              output='<answer>Rome</answer>', f1_scores=2/3 if hit else 0,
                              assistant_output='<answer>wrong</answer><answer>York</answer>' if hit else '')
                print(json.dumps(record), file=stream)
    result = report.summarize(tmp_path)
    assert result['mean']['f1']['NQ'] == pytest.approx(1/9)
    assert result['mean']['f1']['Avg.'] == pytest.approx(1/63)
    report.write_report(tmp_path, result)
    with (tmp_path / 'scores.csv').open() as stream:
        table = list(csv.DictReader(stream))
    assert table[3]['Seed'] == 'mean' and table[3]['Avg.'] == '0.016'
    metrics['run_id'] = 'other'
    (folder / 'metrics.json').write_text(json.dumps(metrics))
    with pytest.raises(ValueError, match='Inconsistent run'):
        report.summarize(tmp_path)
    with (folder / '160.jsonl').open('a') as stream:
        print('{}', file=stream)
    with pytest.raises(ValueError, match='longer'):
        report.score_seed(rows, folder / '160.jsonl', 44, 160)
