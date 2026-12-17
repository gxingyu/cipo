"""Empty continuations must not be mistaken for missing EVIDENCE turn metadata."""

import os

import numpy as np
import pytest
import torch
from transformers import AutoTokenizer

from verl import DataProto
from verl.trainer.ppo.core_algos import compute_evidence_advantage, compute_search_r1_outcome_advantage
from verl.utils.reward_score.search_outcome import assistant_response_mask
from verl.workers.reward_manager.naive import NaiveRewardManager
from scrl.llm_agent.evidence import attach_turn_metadata
from scrl.llm_agent.generation import GenerationConfig, LLMGenerationManager
from tests.test_search_r1_baseline import EvidenceFakeActor, FakeClient


@pytest.fixture(scope='module', params=['Qwen2.5-3B-Instruct', 'Qwen3.5-4B'])
def tokenizer(request):
    return AutoTokenizer.from_pretrained(os.path.join(os.environ.get('EVIDENCE_MODELS', 'models'), request.param),
                                        local_files_only=True)


class StopActor(EvidenceFakeActor):
    def __init__(self, tokenizer, stop_text, all_empty=False):
        super().__init__(tokenizer)
        self.stop_text, self.all_empty = stop_text, all_empty

    def generate_sequences(self, batch):
        self.calls.append(len(batch))
        texts = [self.stop_text if i % 2 == 0 or self.all_empty else
                 'Done.</think><answer>Paris</answer><|im_end|>' for i in range(len(batch))]
        ids = self.tokenizer(texts, padding=True, return_tensors='pt', add_special_tokens=False)['input_ids']
        return DataProto.from_dict({'responses': ids}, meta_info={'temperature': 1.0})


def generate(tokenizer, monkeypatch, stop_text, *, all_empty=False):
    monkeypatch.setenv('PET_NODE_RANK', '0')
    actor = StopActor(tokenizer, stop_text, all_empty)
    manager = LLMGenerationManager(tokenizer, actor,
        GenerationConfig(max_turns=5, num_gpus=8, n=1, reward_mode='evidence'), client=FakeClient())
    prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': 'France capital?'}],
                                           tokenize=False, add_generation_prompt=True)
    tensors = tokenizer([prompt] * 2, padding=True, return_tensors='pt')
    tensors['position_ids'] = (tensors['attention_mask'].cumsum(-1) - 1).clamp(min=0)
    batch = DataProto.from_dict(dict(tensors), meta_info={'do_sample': False})
    _, output, process = manager.run_llm_loop(batch, 0, [{'ground_truth': 'Paris'}] * 2)
    output.non_tensor_batch['reward_model'] = np.array([{'ground_truth': 'Paris'}] * 2, dtype=object)
    output.non_tensor_batch['data_source'] = np.array(['nq'] * 2, dtype=object)
    reward = NaiveRewardManager(tokenizer, 0, reward_mode='evidence', outcome_reward='em')(
        output, return_dict=True, info_gain_rewards=process)['reward_tensor']
    mask = assistant_response_mask(output.batch['responses'],
        output.batch['attention_mask'][:, -output.batch['responses'].shape[1]:], tokenizer)
    return output, reward, mask


@pytest.mark.parametrize('stop_text', ['', '<|endoftext|>'])
def test_real_generator_empty_continuation_reward_and_advantage(tokenizer, monkeypatch, stop_text):
    output, reward, mask = generate(tokenizer, monkeypatch, stop_text)
    assert reward.sum(-1).tolist() == [0., 1.]
    baseline, _ = compute_search_r1_outcome_advantage(reward, mask, ['q', 'q'])
    for mode in ['legacy_additive', 'success_local', 'bounded_local']:
        actual, _, details = compute_evidence_advantage(
            reward, mask, ['q', 'q'], output.batch['evidence_turn_ids'],
            output.non_tensor_batch['evidence_turns'], advantage_mode=mode)
        assert torch.equal(actual, baseline)
        assert torch.isfinite(actual).all()
        assert details[0][0]['outcome_advantage'] < 0
        assert not actual[mask == 0].any()
    if 'Qwen3.5' in tokenizer.name_or_path:
        empty = output.non_tensor_batch['evidence_turns'][0][0]
        assert empty['empty_action'] and empty['action_token_count'] == 0
        assert not mask[0].any()
        assert output.meta_info['evidence_empty_action_trajectories'] == 1


def test_all_empty_responses_have_padding_only_and_zero_advantage(tokenizer, monkeypatch):
    output, reward, mask = generate(tokenizer, monkeypatch, '<|endoftext|>', all_empty=True)
    assert output.batch['responses'].shape[1] >= 1
    assert not reward.any()
    actual, _, _ = compute_evidence_advantage(
        reward, mask, ['q', 'q'], output.batch['evidence_turn_ids'],
        output.non_tensor_batch['evidence_turns'], advantage_mode='bounded_local')
    assert torch.isfinite(actual).all() and not actual.any()
    if 'Qwen3.5' in tokenizer.name_or_path:
        assert not mask.any() and output.meta_info['evidence_empty_action_trajectories'] == 2


def test_nonempty_turn_mismatch_is_still_rejected(tokenizer):
    response = torch.tensor([tokenizer.encode('answer<|im_end|>', add_special_tokens=False)])
    output = DataProto.from_dict({'responses': response, 'attention_mask': torch.ones_like(response)})
    with pytest.raises(ValueError, match='alignment mismatch'):
        attach_turn_metadata(output, [[{'valid': False}, {'valid': False}]], tokenizer)
    empty = torch.full((1, 2), tokenizer.pad_token_id)
    output = DataProto.from_dict({'responses': empty, 'attention_mask': torch.zeros_like(empty)})
    with pytest.raises(ValueError, match='alignment mismatch'):
        attach_turn_metadata(output, [[{'valid': True}]], tokenizer)


def test_empty_marker_cannot_hide_a_nonempty_turn():
    reward = torch.tensor([[0., 0.], [0., 1.]])
    records = [[{'valid': False, 'reward': 0., 'empty_action': True}],
               [{'valid': False, 'reward': 0.}]]
    with pytest.raises(ValueError, match='tokenless single terminal'):
        compute_evidence_advantage(reward, torch.ones_like(reward), ['q', 'q'],
                               torch.zeros_like(reward, dtype=torch.long), records)
