"""Semantic regressions for the shared search trainer's outcome-only baseline."""

import copy
import os

import numpy as np
import pytest
import torch
from transformers import AutoTokenizer

from verl import DataProto
from verl.trainer.ppo.core_algos import compute_search_r1_outcome_advantage
from verl.utils.reward_score.search_outcome import assistant_response_mask, score_outcome
from verl.workers.reward_manager.naive import NaiveRewardManager
from scrl.llm_agent.generation import GenerationConfig, LLMGenerationManager


@pytest.fixture(scope='module')
def tokenizer():
    return AutoTokenizer.from_pretrained(os.path.join(os.environ.get('EVIDENCE_MODELS', 'models'), 'Qwen2.5-3B-Instruct'), local_files_only=True)


def test_group_advantage_survives_reordering_and_covers_all_actions():
    rewards = torch.tensor([[0., 0., 1.], [0., 0., 1.], [0., 0., 0.], [0., 0., 1.]])
    mask = torch.tensor([[1., 0., 1.], [1., 1., 1.], [1., 0., 1.], [1., 1., 1.]])
    advantages, _ = compute_search_r1_outcome_advantage(rewards, mask, ['a', 'b', 'a', 'b'])
    expected = torch.tensor(1. / np.sqrt(2.), dtype=advantages.dtype)
    assert torch.allclose(advantages[0, [0, 2]], expected.expand(2), atol=1e-5)
    assert torch.allclose(advantages[2, [0, 2]], -expected.expand(2), atol=1e-5)
    assert torch.count_nonzero(advantages[1]) == torch.count_nonzero(advantages[3]) == 0
    assert torch.all(advantages[mask == 0] == 0)


def test_shared_outcome_uses_aliases_and_has_no_negative_format_bonus():
    assert score_outcome('<answer>The U.S.A.</answer>', 'Britain<|answer_split|>USA')['em'] == 1
    assert score_outcome('<answer>London</answer>', 'Paris')['em'] == 0
    assert score_outcome('Paris', 'Paris') == {'em': 0., 'f1': 0., 'format_valid': 0.}


def test_trainer_dispatch_does_not_use_evidence_last_turn_credit():
    from verl.trainer.ppo.ray_trainer import compute_advantage

    data = DataProto.from_dict({
        'responses': torch.ones(2, 4, dtype=torch.long),
        'response_mask': torch.tensor([[1., 1., 0., 1.], [1., 1., 0., 1.]]),
        'loss_mask': torch.tensor([[1., 1., 0., 1.], [1., 1., 0., 1.]]),
        'token_level_rewards': torch.tensor([[0., 0., 0., 1.], [0., 0., 0., 0.]]),
    }, non_tensors={'uid': np.array(['same', 'same'], dtype=object)})
    result = compute_advantage(data, 'grpo', gamma=0, info_gain_norm_mode='no_norm',
                               multi_turn=True, reward_mode='search_r1')
    assert result.batch['advantages'][0, 0] > 0
    assert result.batch['advantages'][1, 0] < 0
    assert torch.all(result.batch['advantages'][:, 2] == 0)


@pytest.mark.parametrize('model_type', ['qwen2', 'qwen3_5'])
def test_rollout_seed_is_engine_seed_not_shared_request_seed(tokenizer, monkeypatch, model_type):
    from types import SimpleNamespace
    from omegaconf import OmegaConf
    from verl.workers.rollout.vllm_rollout import vllm_rollout_spmd

    captured = {}

    class Engine:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def sleep(self, level):
            pass

    monkeypatch.setattr(vllm_rollout_spmd, 'LLM', Engine)
    monkeypatch.setattr(torch.distributed, 'get_world_size', lambda: 8)
    config = OmegaConf.merge(OmegaConf.load('verl/trainer/config/ppo_trainer.yaml'),
                             OmegaConf.load('verl/trainer/config/search_comparison.yaml')).actor_rollout_ref.rollout
    config.prompt_length = 1024
    model_config = SimpleNamespace(model_type=model_type, max_position_embeddings=32768)
    if model_type == 'qwen3_5':
        model_config = SimpleNamespace(model_type=model_type,
                                       text_config=SimpleNamespace(max_position_embeddings=262144))
    rollout = vllm_rollout_spmd.vLLMRollout('local-model', config, tokenizer, model_config)
    assert captured['seed'] == 42
    assert rollout.sampling_params.seed is None
    assert rollout.sampling_params.temperature == 1


def test_observation_answer_cannot_leak_into_reward(tokenizer):
    text = ('<think>Search</think><tool_call>{}</tool_call><|im_end|>\n'
            '<|im_start|>user\n<tool_response><answer>Paris</answer></tool_response><|im_end|>\n'
            '<|im_start|>assistant\n<think>Unsure</think><answer>London</answer><|im_end|>')
    ids = tokenizer(text, return_tensors='pt', add_special_tokens=False)['input_ids']
    mask = assistant_response_mask(ids, torch.ones_like(ids), tokenizer)
    actions = tokenizer.decode(ids[0][mask[0].bool()])
    assert 'tool_response' not in actions and '<answer>Paris</answer>' not in actions
    assert '<answer>London</answer>' in actions
    assert score_outcome(actions, 'Paris')['em'] == 0


class FakeActor:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.calls = []

    def generate_sequences(self, batch):
        assert batch.meta_info['do_sample'] is False
        assert len(batch) % 8 == 0
        self.calls.append(len(batch))
        texts = self.tokenizer.batch_decode(batch.batch['input_ids'])
        responses = []
        for text in texts:
            if '<tool_response>' in text:
                responses.append('Done.</think><answer>Paris</answer><|im_end|>')
            else:
                responses.append('Need evidence.</think><tool_call>{"name":"web_search","arguments":{"query":["France capital"]}}</tool_call><|im_end|>')
        ids = self.tokenizer(responses, padding=True, return_tensors='pt', add_special_tokens=False)['input_ids']
        return DataProto.from_dict({'responses': ids}, meta_info={'temperature': 1.0})

    def compute_log_prob(self, *args, **kwargs):
        raise AssertionError('Outcome-only rollout must not call GT/IG/CPMI scoring')

    compute_log_prob_masked_evidence = compute_log_prob


class FakeClient:
    def __init__(self):
        self.calls = 0

    def submit_tasks(self, tasks):
        self.calls += len(tasks)
        return [dict(task, content=[{'title': 'France', 'snippet': 'Paris is its capital.'}]) for task in tasks]


def test_real_multi_turn_generator_preserves_labels_and_padding_metadata(tokenizer, monkeypatch):
    monkeypatch.setenv('PET_NODE_RANK', '0')
    actor = FakeActor(tokenizer)
    client = FakeClient()
    config = GenerationConfig(max_turns=5, num_gpus=8, n=2, reward_mode='search_r1')
    manager = LLMGenerationManager(tokenizer, actor, config, is_validation=True, client=client)
    prompts = [tokenizer.apply_chat_template([{'role': 'user', 'content': 'What is the capital of France?'}],
                                             tokenize=False, add_generation_prompt=True)] * 3
    tensors = tokenizer(prompts, padding=True, return_tensors='pt')
    tensors['position_ids'] = (tensors['attention_mask'].cumsum(-1) - 1).clamp(min=0)
    batch = DataProto.from_dict(dict(tensors), meta_info={'do_sample': False, 'validate': True})
    labels = [{'ground_truth': 'wrong alias<|answer_split|>Paris'} for _ in range(3)]
    before = copy.deepcopy(labels)
    _, output, process = manager.run_llm_loop(batch, 0, labels)
    assert labels == before
    assert len(output) == 6 and actor.calls == [8, 8]
    assert process == [[] for _ in range(6)]
    assert client.calls == 6
    output.non_tensor_batch['reward_model'] = np.array(labels, dtype=object).repeat(2)
    output.non_tensor_batch['data_source'] = np.array(['nq'] * 6, dtype=object)
    manager = NaiveRewardManager(tokenizer, 0, reward_mode='search_r1', outcome_reward='em')
    result = manager(output, return_dict=True, info_gain_rewards=process)
    assert torch.all(result['reward_tensor'].sum(-1) == 1)
    assert torch.count_nonzero(result['reward_tensor']) == 6


def test_retrieval_document_schema_and_failures(monkeypatch):
    from tools_server.search import search_api

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {'result': [[{'id': str(i), 'contents': '"France"\nParis'} for i in range(3)]]}

    monkeypatch.setattr(search_api.requests, 'post', lambda *args, **kwargs: Response())
    result = search_api.local_retrieval_search('capital?', topk_retrieval=3, topk_rerank=3)
    assert len(result) == 3 and result[0]['snippet'] == 'Paris'
    monkeypatch.setattr(search_api.requests, 'post', lambda *args, **kwargs: (_ for _ in ()).throw(TimeoutError()))
    with pytest.raises(RuntimeError):
        search_api.local_retrieval_search('capital?', max_retries=1)


@pytest.mark.parametrize('mode', ['search_r1', 'evidence'])
def test_empty_query_observation_allows_next_generation(tokenizer, monkeypatch, tmp_path, mode):
    from tools_server.handler import Handler
    from tools_server.util import MessageClient

    class EmptyQueryActor(FakeActor):
        def generate_sequences(self, batch):
            if self.calls:
                assert all('Invalid web_search arguments:' in text
                           for text in self.tokenizer.batch_decode(batch.batch['input_ids']))
            output = super().generate_sequences(batch)
            texts = [text.replace('France capital', '')
                     for text in self.tokenizer.batch_decode(output.batch['responses'])]
            output.batch['responses'] = self.tokenizer(
                texts, padding=True, return_tensors='pt', add_special_tokens=False)['input_ids']
            return output

    def unexpected_search(*args):
        raise AssertionError('Empty query reached backend')

    monkeypatch.setattr('tools_server.handler.web_search', unexpected_search)
    monkeypatch.setenv('PET_NODE_RANK', '0')
    client = MessageClient()
    client._handler = Handler({'cache_dir': str(tmp_path), 'max_queries_per_call': 1,
                               'strict_tool_errors': True})
    actor = EmptyQueryActor(tokenizer)
    config = GenerationConfig(max_turns=5, num_gpus=8, n=1, reward_mode=mode)
    manager = LLMGenerationManager(tokenizer, actor, config, is_validation=True, client=client)
    prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': 'France capital?'}],
                                            tokenize=False, add_generation_prompt=True)
    tensors = tokenizer([prompt], padding=True, return_tensors='pt')
    tensors['position_ids'] = (tensors['attention_mask'].cumsum(-1) - 1).clamp(min=0)
    batch = DataProto.from_dict(dict(tensors), meta_info={'do_sample': False, 'validate': True})
    _, output, _ = manager.run_llm_loop(batch, 0, [{'ground_truth': 'Paris'}])
    assert actor.calls == [8, 8] and len(output) == 1
    text = tokenizer.decode(output.batch['responses'][0])
    assert 'Invalid web_search arguments:' in text and '<answer>Paris</answer>' in text
    assert client._handler.search_cache == {}


@pytest.mark.parametrize('mode', ['search_r1', 'evidence'])
def test_trainer_validation_keeps_tail_and_uses_shared_greedy_scoring(tokenizer, monkeypatch, tmp_path, mode):
    from omegaconf import OmegaConf
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer

    monkeypatch.setenv('PET_NODE_RANK', '0')
    monkeypatch.setenv('EVIDENCE_ROOT', os.getcwd())
    monkeypatch.setenv('EVIDENCE_RUN_DIR', str(tmp_path))
    monkeypatch.setenv('EVIDENCE_EXPERIMENT_NAME', 'tail-test')
    config = OmegaConf.merge(OmegaConf.load('verl/trainer/config/ppo_trainer.yaml'),
                             OmegaConf.load('verl/trainer/config/search_comparison.yaml'))
    config.algorithm.reward_mode = mode
    trainer = RayPPOTrainer.__new__(RayPPOTrainer)
    trainer.config, trainer.tokenizer = config, tokenizer
    trainer.actor_rollout_wg, trainer.client = FakeActor(tokenizer), FakeClient()
    trainer.global_steps = 0
    trainer.val_reward_fn = NaiveRewardManager(tokenizer, 0, reward_mode=mode, outcome_reward='em')
    trainer.val_dataloader = []
    for count in [8, 9]:
        prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': 'France capital?'}],
                                                tokenize=False, add_generation_prompt=True)
        data = dict(tokenizer([prompt] * count, padding=True, return_tensors='pt'))
        data['position_ids'] = (data['attention_mask'].cumsum(-1) - 1).clamp(min=0)
        data['reward_model'] = np.array([{'ground_truth': 'wrong<|answer_split|>Paris'}] * count, dtype=object)
        data['data_source'] = np.array(['nq'] * count, dtype=object)
        trainer.val_dataloader.append(data)
    result = trainer._validate()
    assert result['val/num_examples'] == 17
    assert result['val/macro_em'] == result['val/macro_f1'] == 1
    import json
    rows = [json.loads(line) for line in (tmp_path / 'validation/0.jsonl').read_text().splitlines()]
    assert len(rows) == 17
    assert all(row['ground_truth'] == 'wrong<|answer_split|>Paris' for row in rows)


# EVIDENCE additions must preserve the completed Search-R1 outcome branch exactly.
def test_evidence_hand_calculation_zero_rewards_and_reordering():
    from verl.trainer.ppo.core_algos import compute_evidence_advantage
    reward = torch.tensor([[0., 0., 0., 0., 0., 1.], [0., 0., 0., 0., 0., 0.]])
    mask = torch.ones_like(reward)
    turns = torch.tensor([[0, 0, 1, 1, 2, 2]] * 2)
    records = np.empty(2, dtype=object)
    records[:] = [[{'valid': True, 'reward': 0.}, {'valid': True, 'reward': 2.}, {'valid': False, 'reward': 0.}],
                  [{'valid': True, 'reward': 4.}, {'valid': True, 'reward': 6.}, {'valid': False, 'reward': 0.}]]
    actual, _, details = compute_evidence_advantage(reward, mask, ['q', 'q'], turns, records)
    norm = (torch.tensor([0., 2., 4., 6.]) - 3) / (torch.tensor([0., 2., 4., 6.]).std() + 1e-6)
    base, _ = compute_search_r1_outcome_advantage(reward, mask, ['q', 'q'])
    expected = base + torch.tensor([[norm[0] + norm[1]] * 2 + [norm[1]] * 2 + [0.] * 2,
                                   [norm[2] + norm[3]] * 2 + [norm[3]] * 2 + [0.] * 2])
    assert torch.allclose(actual, expected)
    assert details[0][0]['normalized_reward'] < 0  # valid zero participates
    off, _, _ = compute_evidence_advantage(reward, mask, ['q', 'q'], turns, records, process_weight=0)
    assert torch.equal(off, base)
    order = torch.tensor([1, 0])
    swapped, _, _ = compute_evidence_advantage(reward[order], mask[order], ['q', 'q'], turns[order], records[[1, 0]])
    assert torch.equal(swapped[order], actual)


def test_evidence_no_evidence_and_constant_process_reduce_to_search_r1():
    from verl.trainer.ppo.core_algos import compute_evidence_advantage
    rewards = torch.tensor([[0., 1.], [0., 0.]])
    mask = torch.ones_like(rewards)
    turns = torch.tensor([[0, 1], [0, 1]])
    for valid in [False, True]:
        records = np.empty(2, dtype=object)
        records[:] = [[{'valid': valid, 'reward': 0.}, {'valid': False, 'reward': 0.}] for _ in range(2)]
        actual, _, _ = compute_evidence_advantage(rewards, mask, ['q', 'q'], turns, records)
        expected, _ = compute_search_r1_outcome_advantage(rewards, mask, ['q', 'q'])
        assert torch.equal(actual, expected)


def test_evidence_score_scope_and_latest_evidence(tokenizer):
    from scrl.llm_agent.evidence import scoring_masks
    prompt_text = '<tool_response>old</tool_response>\n<tool_response>new</tool_response>\n<think>'
    response_text = 'Use evidence.</think><tool_call>{"query":"Paris"}</tool_call><answer>excluded</answer><|im_end|>'
    p = torch.tensor(tokenizer.encode(prompt_text, add_special_tokens=False))
    r = torch.tensor(tokenizer.encode(response_text, add_special_tokens=False))
    evidence, queries, scored = scoring_masks(tokenizer, p, r)
    assert tokenizer.decode(torch.cat([p, r])[evidence]).strip() == '<tool_response>new</tool_response>'
    target = tokenizer.decode(r[scored])
    assert '<tool_call>' in target and 'Paris' in target and '<answer>' not in target
    assert queries[len(p) - 1]  # prefilled think predicts first sampled token
    empty, _, _ = scoring_masks(tokenizer, torch.tensor(tokenizer.encode('<think>')), r)
    assert not empty.any()


def test_evidence_unassigned_model_ids_have_decoder_consistent_offsets(tokenizer):
    from scrl.llm_agent.evidence import token_byte_offsets, scoring_masks, target_action_type
    unassigned = len(tokenizer)
    assert tokenizer.convert_ids_to_tokens(unassigned) is None
    assert tokenizer.decode([unassigned], skip_special_tokens=False) == ''
    before = tokenizer.encode('Use ', add_special_tokens=False)
    after = tokenizer.encode('evidence.</think><answer>Paris</answer>', add_special_tokens=False)
    original = [unassigned] + before + [unassigned, unassigned] + after + [unassigned]
    raw, starts, ends = token_byte_offsets(tokenizer, original)
    assert raw == tokenizer.decode(original, skip_special_tokens=False).encode()
    assert len(starts) == len(ends) == len(original)
    assert starts[0] == ends[0] == 0
    response = torch.tensor(original)
    prompt = torch.tensor(tokenizer.encode('<tool_response>Paris.</tool_response>\n<think>',
                                           add_special_tokens=False))
    evidence, queries, scored = scoring_masks(tokenizer, prompt, response)
    assert evidence.any() and queries.any() and scored.any()
    assert '<answer>' not in tokenizer.decode(response[scored])
    assert target_action_type(tokenizer, response) == 'answer'
    assert response.tolist() == original
    _, _, empty = scoring_masks(tokenizer, prompt, torch.tensor([unassigned] * 3))
    assert not empty.any()
    assert target_action_type(tokenizer, torch.tensor([unassigned] * 3)) == 'invalid'


def test_evidence_scoring_rpc_retains_unassigned_ids(tokenizer):
    from scrl.llm_agent.evidence import score_collected_turns
    unknown = len(tokenizer)
    prompt = torch.tensor([tokenizer.encode('<tool_response>Paris.</tool_response>\n<think>',
                                            add_special_tokens=False)])
    response = torch.tensor([tokenizer.encode('Use ', add_special_tokens=False) + [unknown] +
                             tokenizer.encode('evidence.</think><answer>Paris</answer>', add_special_tokens=False)])
    class Worker:
        def compute_log_ratio(self, data):
            assert len(data) == 8
            assert (data.batch['input_ids'] == unknown).any(-1).all()
            assert (data.batch['responses'] == unknown).any(-1).all()
            return DataProto.from_dict({'log_ratio': torch.full((8,), .5),
                'visible_logprob': torch.full((8,), -1.), 'masked_logprob': torch.full((8,), -1.5)})
    turns = [{'step': 0, 'activate_list': [0]}, {'step': 1, 'activate_list': [0],
             'prompt_input_ids': prompt, 'response_input_ids': response,
             'prompt_attention_mask': torch.ones_like(prompt),
             'prompt_position_ids': torch.arange(prompt.shape[1]).unsqueeze(0)}]
    records = score_collected_turns(tokenizer, Worker(), turns, 1, 8)
    assert records[0][0]['valid'] and records[0][0]['reward'] == .5
    assert records[0][0]['unmapped_target_tokens'] == 1
    assert records[0][0]['target_action_type'] == 'answer'


class EvidenceFakeActor(FakeActor):
    def compute_log_ratio(self, batch):
        assert len(batch) % 8 == 0
        assert batch.batch['evidence_token_mask'].any(-1).all()
        assert batch.batch['log_ratio_score_mask'].any(-1).all()
        values = torch.linspace(-0.2, 0.2, len(batch))
        return DataProto.from_dict({'log_ratio': values, 'visible_logprob': values - 1.,
                                    'masked_logprob': torch.full_like(values, -1.)})


def test_evidence_real_generator_metadata_and_shared_outcome(tokenizer, monkeypatch):
    from verl.trainer.ppo.ray_trainer import compute_advantage
    monkeypatch.setenv('PET_NODE_RANK', '0')
    actor = EvidenceFakeActor(tokenizer)
    manager = LLMGenerationManager(tokenizer, actor,
        GenerationConfig(max_turns=5, num_gpus=8, n=2, reward_mode='evidence'), client=FakeClient())
    prompts = [tokenizer.apply_chat_template([{'role': 'user', 'content': 'France capital?'}],
                 tokenize=False, add_generation_prompt=True)] * 3
    tensors = tokenizer(prompts, padding=True, return_tensors='pt')
    tensors['position_ids'] = (tensors['attention_mask'].cumsum(-1) - 1).clamp(min=0)
    batch = DataProto.from_dict(dict(tensors), meta_info={'do_sample': False})
    _, output, process = manager.run_llm_loop(batch, 0, [{'ground_truth': 'Paris'}] * 3)
    assert len(output) == 6 and actor.calls == [8, 8]
    assert all(len(x) == 2 and x[0]['valid'] and not x[1]['valid'] for x in output.non_tensor_batch['evidence_turns'])
    output.non_tensor_batch['reward_model'] = np.array([{'ground_truth': 'Paris'}] * 6, dtype=object)
    output.non_tensor_batch['data_source'] = np.array(['nq'] * 6, dtype=object)
    output.non_tensor_batch['uid'] = np.array(['a', 'a', 'b', 'b', 'c', 'c'], dtype=object)
    def forbidden(*args, **kwargs):
        raise AssertionError('EVIDENCE must not use legacy decode/re-tokenize dense rewards')
    rm = NaiveRewardManager(tokenizer, 0, compute_score=forbidden, reward_mode='evidence', outcome_reward='em')
    reward = rm(output, return_dict=True, info_gain_rewards=process)['reward_tensor']
    output.batch['token_level_rewards'] = reward
    output.batch['response_mask'] = (output.batch['evidence_turn_ids'] >= 0).float()
    output.batch['loss_mask'] = output.batch['response_mask']
    result = compute_advantage(output, 'grpo', reward_mode='evidence', gamma=1, multi_turn=True)
    assert torch.all(reward.sum(-1) == 1)
    assert torch.isfinite(result.batch['advantages']).all()
    assert torch.all(result.batch['advantages'][output.batch['response_mask'] == 0] == 0)
    assert result.batch['advantages'].abs().sum() > 0
