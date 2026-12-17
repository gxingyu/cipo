"""Behavioral checks for the approved 40-step EVIDENCE A/B experiments."""
import copy

import numpy as np
import pytest
import torch

from verl import DataProto
from verl.trainer.ppo.core_algos import compute_evidence_advantage, compute_search_r1_outcome_advantage


def sample():
    rewards = torch.zeros(4, 6)
    rewards[:2, -1] = 1
    mask = torch.ones_like(rewards)
    ids = torch.tensor([[0, 0, 1, 1, 2, 2]] * 4)
    records = np.empty(4, dtype=object)
    records[:] = [[{'valid': True, 'reward': float(i), 'target_action_type': 'search'},
                   {'valid': True, 'reward': float(10 + i), 'target_action_type': 'answer'},
                   {'valid': False, 'reward': 0.}] for i in range(4)]
    return rewards, mask, ids, records


def test_a_scales_only_old_process_and_trainer_dispatch():
    from verl.trainer.ppo.ray_trainer import compute_advantage
    reward, mask, ids, records = sample()
    base, _ = compute_search_r1_outcome_advantage(reward, mask, ['q'] * 4)
    old, _, _ = compute_evidence_advantage(reward, mask, ['q'] * 4, ids, records)
    data = DataProto.from_dict({'responses': torch.ones_like(ids), 'response_mask': mask,
                               'loss_mask': mask, 'token_level_rewards': reward, 'evidence_turn_ids': ids},
                              non_tensors={'uid': np.array(['q'] * 4), 'evidence_turns': records})
    actual = compute_advantage(data, 'grpo', reward_mode='evidence', multi_turn=True,
                               evidence_process_weight=0.1).batch['advantages']
    assert torch.allclose(actual, base + 0.1 * (old - base), atol=1e-6)
    assert torch.equal(actual[:, -2:], base[:, -2:])


def test_b_is_local_bounded_and_cannot_reward_failed_trajectories():
    reward, mask, ids, records = sample()
    base, _ = compute_search_r1_outcome_advantage(reward, mask, ['q'] * 4)
    actual, _, details = compute_evidence_advantage(reward, mask, ['q'] * 4, ids, records,
                                               advantage_mode='success_local')
    assert torch.equal(actual[2:], base[2:])
    assert torch.equal(actual[:, -2:], base[:, -2:])
    assert (actual * base >= 0).all()
    assert torch.all(actual[:2].abs() >= 0.7 * base[:2].abs() - 1e-6)
    assert torch.all(actual[:2].abs() <= 1.3 * base[:2].abs() + 1e-6)
    # Each action-type pool is invariant to its own constant offset. No return accumulation.
    shifted = copy.deepcopy(records)
    for trajectory in shifted:
        trajectory[1]['reward'] += 100
    other, _, _ = compute_evidence_advantage(reward, mask, ['q'] * 4, ids, shifted,
                                        advantage_mode='success_local')
    assert torch.equal(actual, other)
    for trajectory in details:
        assert trajectory[0]['process_advantage'] == trajectory[0]['normalized_reward']
        assert trajectory[1]['process_advantage'] == trajectory[1]['normalized_reward']
    order = torch.tensor([2, 0, 3, 1])
    shuffled, _, _ = compute_evidence_advantage(reward[order], mask[order], ['q'] * 4,
                                           ids[order], records[order.numpy()], advantage_mode='success_local')
    assert torch.equal(shuffled[torch.argsort(order)], actual)


def test_b_constant_outcomes_and_sparse_types_do_not_create_advantages():
    reward, mask, ids, records = sample()
    for correct in [0, 1]:
        constant = torch.zeros_like(reward)
        constant[:, -1] = correct
        actual, _, _ = compute_evidence_advantage(constant, mask, ['q'] * 4, ids, records,
                                              advantage_mode='success_local')
        assert not actual.any()
    for i, trajectory in enumerate(records):
        trajectory[0]['target_action_type'] = 'invalid'
        trajectory[1]['target_action_type'] = 'answer' if i == 0 else 'invalid'
    actual, _, _ = compute_evidence_advantage(reward, mask, ['q'] * 4, ids, records,
                                         advantage_mode='success_local')
    base, _ = compute_search_r1_outcome_advantage(reward, mask, ['q'] * 4)
    assert torch.equal(actual, base)


def test_b_is_actually_wired_through_trainer():
    from verl.trainer.ppo.ray_trainer import compute_advantage
    reward, mask, ids, records = sample()
    data = DataProto.from_dict({'responses': torch.ones_like(ids), 'response_mask': mask,
                               'loss_mask': mask, 'token_level_rewards': reward, 'evidence_turn_ids': ids},
                              non_tensors={'uid': np.array(['q'] * 4), 'evidence_turns': records})
    actual = compute_advantage(data, 'grpo', reward_mode='evidence', multi_turn=True,
                               evidence_advantage_mode='success_local', evidence_success_scale=0.2)
    expected, _, _ = compute_evidence_advantage(reward, mask, ['q'] * 4, ids, records,
                                           advantage_mode='success_local', success_scale=0.2)
    assert torch.equal(actual.batch['advantages'], expected)


def test_bounded_local_changes_failed_turns_in_process_score_direction():
    reward, mask, ids, records = sample()
    for trajectory, score in zip(records, [3., 1., 0., 2.]):
        trajectory[0]['reward'] = score
        trajectory[1]['reward'] = score + 10
    base, _ = compute_search_r1_outcome_advantage(reward, mask, ['q'] * 4)
    actual, _, details = compute_evidence_advantage(
        reward, mask, ['q'] * 4, ids, records, advantage_mode='bounded_local')
    old, _, _ = compute_evidence_advantage(
        reward, mask, ['q'] * 4, ids, records, advantage_mode='success_local')
    assert torch.equal(actual[:2], old[:2])
    assert actual[2, 0] < base[2, 0] < 0  # Failed, low process score: more penalty.
    assert base[3, 0] < actual[3, 0] < 0  # Failed, high process score: less penalty.
    assert torch.equal(actual[:, -2:], base[:, -2:])
    assert (actual * base >= 0).all()
    assert torch.all((actual - base).abs() <= .3 * base.abs() + 1e-6)
    for trajectory in details:
        for entry in trajectory:
            z = entry.get('normalized_reward', 0.)
            assert entry['process_advantage'] == z
            assert entry['process_contribution'] == .3 * abs(entry['outcome_advantage']) * z


def test_bounded_local_zero_scale_and_constant_groups_retain_baseline():
    reward, mask, ids, records = sample()
    base, _ = compute_search_r1_outcome_advantage(reward, mask, ['q'] * 4)
    actual, _, _ = compute_evidence_advantage(
        reward, mask, ['q'] * 4, ids, records, advantage_mode='bounded_local', success_scale=0.)
    assert torch.equal(actual, base)
    for correct in [0, 1]:
        constant = torch.zeros_like(reward)
        constant[:, -1] = correct
        actual, _, _ = compute_evidence_advantage(
            constant, mask, ['q'] * 4, ids, records, advantage_mode='bounded_local')
        assert not actual.any()


def test_bounded_local_sparse_invalid_pools_and_observations_do_not_change():
    reward, mask, ids, records = sample()
    for i, trajectory in enumerate(records):
        trajectory[0]['target_action_type'] = 'search' if i == 0 else 'invalid'
        trajectory[1]['reward'] = 5.
    mask[:, 1] = 0
    base, _ = compute_search_r1_outcome_advantage(reward, mask, ['q'] * 4)
    actual, _, _ = compute_evidence_advantage(
        reward, mask, ['q'] * 4, ids, records, advantage_mode='bounded_local')
    assert torch.equal(actual, base)
    assert not actual[:, 1].any()


def test_bounded_local_reordering_and_trainer_dispatch():
    from verl.trainer.ppo.ray_trainer import compute_advantage
    reward, mask, ids, records = sample()
    expected, _, _ = compute_evidence_advantage(
        reward, mask, ['q'] * 4, ids, records, advantage_mode='bounded_local')
    order = torch.tensor([2, 0, 3, 1])
    shuffled, _, _ = compute_evidence_advantage(
        reward[order], mask[order], ['q'] * 4, ids[order], records[order.numpy()],
        advantage_mode='bounded_local')
    assert torch.equal(shuffled[torch.argsort(order)], expected)
    data = DataProto.from_dict(
        {'responses': torch.ones_like(ids), 'response_mask': mask, 'loss_mask': mask,
         'token_level_rewards': reward, 'evidence_turn_ids': ids},
        non_tensors={'uid': np.array(['q'] * 4), 'evidence_turns': records})
    result = compute_advantage(data, 'grpo', reward_mode='evidence', multi_turn=True,
                               evidence_advantage_mode='bounded_local')
    assert torch.equal(result.batch['advantages'], expected)


def test_bounded_local_rejects_nonbinary_outcomes():
    reward, mask, ids, records = sample()
    reward[0, -1] = .5
    with pytest.raises(ValueError, match='binary EM'):
        compute_evidence_advantage(reward, mask, ['q'] * 4, ids, records,
                               advantage_mode='bounded_local')
