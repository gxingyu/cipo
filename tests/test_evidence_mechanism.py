import os

import numpy as np
import pytest
import torch
from transformers import AutoTokenizer

from scrl.llm_agent.generation import GenerationConfig, LLMGenerationManager
from scrl.llm_agent.native_search import pad_ids
from tests.test_search_r1_baseline import EvidenceFakeActor, FakeClient
from verl import DataProto
from verl.trainer.ppo.core_algos import compute_evidence_advantage
from verl.workers.reward_manager.naive import NaiveRewardManager


@pytest.fixture(scope='module')
def tokenizer():
    return AutoTokenizer.from_pretrained(os.path.join(os.environ.get('EVIDENCE_MODELS', 'models'), 'Qwen2.5-3B-Instruct'),
                                        local_files_only=True)


@pytest.mark.parametrize('mode', ['search_r1', 'evidence'])
def test_rollout_keeps_the_exact_sampled_ids_and_context(tokenizer, monkeypatch, mode):
    monkeypatch.setenv('PET_NODE_RANK', '0')
    tool_call = 'Find it.</think><tool_call>{"name":"web_search","arguments":{"query":"France capital"}}</tool_call>'
    first = tokenizer.encode(tool_call, add_special_tokens=False) + [tokenizer.eos_token_id]
    # These two sampled IDs decode to "think" but tokenize as one ID.
    second = [339, 766] + tokenizer.encode(' of Paris.</think><answer>Paris</answer>', add_special_tokens=False)
    assert tokenizer.encode(tokenizer.decode(second), add_special_tokens=False) != second
    # For this tokenizer the stop token <|endoftext|> also serves as pad ID.
    stop = [tokenizer.pad_token_id]

    class NativeFakeActor(EvidenceFakeActor):
        contexts = []

        def generate_sequences(self, batch):
            context = batch.batch['input_ids'][0][batch.batch['attention_mask'][0].bool()]
            self.contexts.append(context.tolist())
            choices = [first] * len(batch) if len(self.contexts) == 1 else [second, stop, []] * 3
            choices = choices[:len(batch)]
            ids, _ = pad_ids(choices, self.tokenizer.pad_token_id)
            return DataProto.from_dict({'responses': ids,
                                        'sampled_response_lengths': torch.tensor([len(x) for x in choices])},
                                       meta_info={'temperature': 1.0})

    actor = NativeFakeActor(tokenizer)
    manager = LLMGenerationManager(tokenizer, actor,
        GenerationConfig(max_turns=2, num_gpus=8, n=1, reward_mode=mode, native_search_actions=True),
        client=FakeClient())
    template = tokenizer.apply_chat_template([{'role': 'user', 'content': 'France capital?'}],
                                             tokenize=False, add_generation_prompt=True)
    tensors = dict(tokenizer([template] * 3, return_tensors='pt'))
    tensors['position_ids'] = (tensors['attention_mask'].cumsum(-1) - 1).clamp_min(0)
    batch = DataProto.from_dict(tensors)
    text, output, signal = manager.run_llm_loop(batch, 0, [{'ground_truth': 'Paris'}] * 3)
    ids, masks = output.batch['responses'], output.batch['loss_mask'].bool()
    assert [row[mask].tolist() for row, mask in zip(ids, masks)] == [first + second, first + stop, first]
    assert actor.contexts[1][:len(actor.contexts[0]) + len(first)] == actor.contexts[0] + first
    for i, sampled in enumerate((second, stop, [])):
        assert output.batch['input_ids'][i][output.batch['attention_mask'][i].bool()].tolist() == actor.contexts[1] + sampled
        assert '<tool_response>' in text[i]
        assert tokenizer.decode(output.batch['prompts'][i]).endswith('<think>')
    output.non_tensor_batch['reward_model'] = np.array([{'ground_truth': 'Paris'}] * 3, dtype=object)
    output.non_tensor_batch['data_source'] = np.array(['nq'] * 3, dtype=object)
    manager = NaiveRewardManager(tokenizer, 0, reward_mode=mode, outcome_reward='em')
    scores = manager(output, return_dict=True, info_gain_rewards=signal)['reward_tensor']
    assert scores.sum(dim=1).tolist() == [1., 0., 0.]
    if mode == 'evidence':
        details = output.non_tensor_batch['evidence_turns']
        assert details[2][-1]['empty_action']
        assert details[1][-1]['action_token_count'] == 1
        advantages, _, _ = compute_evidence_advantage(scores, masks, ['q'] * 3, output.batch['evidence_turn_ids'],
                                                   details, advantage_mode='bounded_local')
        assert torch.isfinite(advantages).all()
        assert not advantages[~masks].any()


def example_groups():
    outcomes = torch.tensor([[0., 0, x] for x in [0, 0, 0, 1, 1, 1]])
    spans = torch.tensor([[0, -1, 1]] * len(outcomes))
    details = [[{'valid': True, 'reward': i / 4, 'target_action_type': 'answer'}, {'valid': False, 'reward': 0.}]
               for i in range(len(outcomes))]
    return outcomes, spans >= 0, ['failed', 'failed', 'mixed', 'mixed', 'correct', 'correct'], spans, details


def test_fallback_only_changes_terminal_actions_in_all_failed_groups():
    args = example_groups()
    base, _, _ = compute_evidence_advantage(*args, advantage_mode='bounded_local')
    actual, _, report = compute_evidence_advantage(*args, advantage_mode='bounded_local', failed_group_scale=0.25,
                                               failed_group_scores=[0., 0.8, 0., 1., 1., 1.])
    expected = torch.zeros_like(base)
    expected[:2, -1] = torch.tensor([-0.1, 0.1])
    torch.testing.assert_close(actual - base, expected)
    assert sum(t['fallback_contribution'] != 0 for row in report for t in row) == 2


def test_uniform_nonbinary_fallback_scores_give_exact_zero():
    # float32 accumulation of eight copies of 0.2 can shift the group mean.
    scalar_rewards = torch.zeros((8, 1), dtype=torch.float32)
    mask = torch.ones_like(scalar_rewards, dtype=torch.bool)
    terminal = {'turn': 0, 'valid': False, 'action_token_count': 1}
    advantages, _, report = compute_evidence_advantage(
        scalar_rewards, mask, ['same'] * 8, torch.zeros_like(scalar_rewards, dtype=torch.long),
        [[terminal.copy()] for _ in range(8)], advantage_mode='bounded_local',
        failed_group_scores=[0.2] * 8, failed_group_scale=0.25)
    assert torch.count_nonzero(advantages) == 0
    assert all(row[0]['fallback_contribution'] == 0 for row in report)


def test_shuffle_preserves_each_calibration_pool_and_outcome_sign():
    args = example_groups()
    _, _, reference = compute_evidence_advantage(*args, advantage_mode='bounded_local')
    actual, _, shuffled = compute_evidence_advantage(*args, advantage_mode='bounded_local', shuffle_seed=3)
    again, _, _ = compute_evidence_advantage(*args, advantage_mode='bounded_local', shuffle_seed=3)
    assert torch.equal(actual, again)
    for start in (0, 2, 4):
        original = [row[0]['normalized_reward'] for row in reference[start:start + 2]]
        assigned = [row[0]['shuffled_normalized_reward'] for row in shuffled[start:start + 2]]
        assert sorted(original) == sorted(assigned)
    assert torch.equal(actual[:, 0].sign(), actual[:, -1].sign())


def turn_credit_inputs():
    rewards = torch.tensor([[0., 0, 0, e] for e in (0, 1, 0, 1)])
    turns = torch.arange(4).expand_as(rewards)
    records = [[{'valid': True, 'reward': value, 'target_action_type': kind}
                for value, kind in ((float(i), 'search'), (4.0 + i, 'search'), (i / 2., 'answer'))]
               + [{'valid': False, 'reward': 0.}] for i in range(len(rewards))]
    return rewards, torch.ones_like(rewards, dtype=torch.bool), ['q'] * 4, turns, records


def test_search_mean_keeps_answer_scores_and_averages_each_search_turn():
    args = turn_credit_inputs()
    base, _, original = compute_evidence_advantage(*args, advantage_mode='bounded_local')
    actual, _, averaged = compute_evidence_advantage(*args, advantage_mode='bounded_local',
                                                turn_credit_mode='search_turn_mean')
    assert torch.equal(actual[:, 2:], base[:, 2:])
    assert not torch.equal(actual[:, :2], base[:, :2])
    first_turn_means = []
    for turn in (0, 1):
        scores = [trajectory[turn]['normalized_reward'] for trajectory in original]
        expected = sum(scores) / len(scores)
        first_turn_means.append(expected)
        assert all(row[turn]['process_advantage'] == pytest.approx(expected) for row in averaged)
    assert first_turn_means[0] != first_turn_means[1]
    assert torch.equal(actual.sign(), base.sign())


def test_turn_shuffle_preserves_scores_at_every_source_turn():
    args = turn_credit_inputs()
    base, _, original = compute_evidence_advantage(*args, advantage_mode='bounded_local')
    actual, _, shuffled = compute_evidence_advantage(*args, advantage_mode='bounded_local', shuffle_seed=3,
                                                 turn_credit_mode='shuffle_by_turn')
    for turn in (0, 1, 2):
        assert sorted(row[turn]['normalized_reward'] for row in original) == sorted(
            row[turn]['shuffled_normalized_reward'] for row in shuffled)
    assert not torch.equal(base, actual)
    assert torch.equal(actual[:, -1], base[:, -1])
    assert torch.equal(actual.sign(), base.sign())
