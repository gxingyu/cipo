# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from collections import defaultdict

import torch
import json
from verl import DataProto
from verl.utils.reward_score import _default_compute_score


class NaiveRewardManager:
    """The reward manager."""

    def __init__(self, tokenizer, num_examine, compute_score=None, reward_fn_key="data_source",
                 reward_mode="igpo", outcome_reward=None) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine  # the number of batches of decoded responses to print to the console
        self.compute_score = compute_score or _default_compute_score
        self.reward_fn_key = reward_fn_key
        self.reward_mode = reward_mode
        self.outcome_reward = outcome_reward

    def _shared_outcome(self, data, return_dict, info_gain_rewards, is_validation):
        from verl.utils.reward_score.search_outcome import assistant_response_mask, score_outcome

        responses = data.batch['responses']
        attention = data.batch['attention_mask'][:, -responses.shape[1]:] if responses.shape[1] else responses
        action_mask = data.batch.get('loss_mask', None)
        if action_mask is None:
            action_mask = assistant_response_mask(responses, attention, self.tokenizer)
        rewards = torch.zeros_like(responses, dtype=torch.float32)
        metrics = defaultdict(list)
        for row in range(len(data)):
            item = data[row]
            generated = responses[row][action_mask[row].bool()]
            text = self.tokenizer.decode(generated, skip_special_tokens=False)
            if is_validation:
                metrics['assistant_output'].append(text)
            outcome = score_outcome(text, item.non_tensor_batch['reward_model']['ground_truth'])
            for key, value in outcome.items():
                metrics[key].append(value)
            positions = action_mask[row].nonzero(as_tuple=True)[0]
            metrics['empty_action'].append(float(not len(positions)))
            if not len(positions):
                if any(outcome.values()):
                    raise ValueError('A tokenless trajectory cannot have a nonzero outcome')
                continue  # EM/F1=0; keep the sample, with no artificial reward/loss token.
            if self.reward_mode not in ('search_r1', 'evidence') and not is_validation:
                length = int(attention[row].sum())
                transcript = self.tokenizer.decode(responses[row, :length], skip_special_tokens=False)
                dense = self.compute_score(
                    data_source=item.non_tensor_batch[self.reward_fn_key], prompt_str='',
                    solution_str=transcript, ground_truth=item.non_tensor_batch['reward_model']['ground_truth'],
                    val_type='em', info_gain_reward=info_gain_rewards[row] if info_gain_rewards else [],
                    tokenizer=self.tokenizer, is_validation=False,
                )
                if len(dense) != length:
                    raise ValueError(f'Reward token alignment mismatch: {len(dense)} != {length}')
                # Legacy turn boundaries follow tool observations. Anchor each
                # process signal to the preceding generated action, so applying
                # the shared action mask cannot silently discard EVIDENCE rewards.
                dense[-1] = 0  # replace the legacy terminal outcome below
                for boundary, value in enumerate(dense):
                    if value:
                        preceding = positions[positions <= boundary]
                        if not len(preceding):
                            raise ValueError('Process reward precedes the first action')
                        rewards[row, preceding[-1]] += value
            rewards[row, positions[-1]] = outcome[self.outcome_reward]
        if is_validation:
            return {'reward_tensor': rewards, 'f1_scores': metrics['f1'],
                    'noformatf1_scores': metrics['f1'], 'em_scores': metrics['em'],
                    'format_scores': metrics['format_valid'],
                    'assistant_output': metrics['assistant_output']}
        if return_dict:
            return {'reward_tensor': rewards, 'reward_extra_info': dict(metrics)}
        return rewards

    def __call__(self, data: DataProto, return_dict=False, val_type='f1', info_gain_rewards=None, is_validation=False):
        """We will expand this function gradually based on the available datasets"""
        if self.outcome_reward is not None:
            return self._shared_outcome(data, return_dict, info_gain_rewards, is_validation)
        data_str = str(data)
        if is_validation:
            f1_scores = []
            em_scores = []
            noformatf1_scores = []
        # If there is rm score, we directly return rm score. Otherwise, we compute via rm_score_fn
        if "rm_scores" in data.batch.keys():
            if return_dict:
                return {"reward_tensor": data.batch["rm_scores"]}
            else:
                return data.batch["rm_scores"]

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_extra_info = defaultdict(list)

        already_print_data_sources = {}

        for i in range(len(data)):
            data_item = data[i]  # DataProtoItem

            prompt_ids = data_item.batch["prompts"]

            prompt_length = prompt_ids.shape[-1]

            valid_prompt_length = data_item.batch["attention_mask"][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]

            response_ids = data_item.batch["responses"]
            valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            # decode
            prompt_str = self.tokenizer.decode(valid_prompt_ids, skip_special_tokens=False)
            response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=False)

            ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]

            data_source = data_item.non_tensor_batch[self.reward_fn_key]

            extra_info = data_item.non_tensor_batch.get("extra_info", None)

            # info_gain_reward - add null check
            info_gain_reward = info_gain_rewards[i] if info_gain_rewards is not None else []

            score = self.compute_score(
                data_source=data_source,
                prompt_str = prompt_str,
                solution_str=response_str,
                ground_truth=ground_truth,
                extra_info=extra_info,
                val_type=val_type,
                info_gain_reward=info_gain_reward,
                tokenizer=self.tokenizer,
                is_validation=is_validation,
            )

            if is_validation:
                f1_scores.append(score['f1'])
                em_scores.append(score['em'])
                noformatf1_scores.append(score['noformatf1'])
                reward_tensor[i, :valid_response_length] = torch.tensor(score['scores'])
            else:
                reward_tensor[i, :valid_response_length] = torch.tensor(score)

            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

            if already_print_data_sources[data_source] < self.num_examine and val_type == 'f1':
                already_print_data_sources[data_source] += 1
                print("[prompt]", prompt_str)
                print("[response]", response_str)
                print("[data_source]", data_source, "[ground_truth]", ground_truth)
                if isinstance(score, dict):
                    # Validation mode: score is dict
                    for key, value in score.items():
                        if key != 'scores':  # Skip verbose token-level scores
                            print(f"[{key}]", value)
                else:
                    # Training mode: score is list (token-level rewards)
                    # Only print non-zero count and last value (usually F1 score)
                    if isinstance(score, list) and len(score) > 0:
                        non_zero_count = sum(1 for s in score if s != 0)
                        last_value = score[-1] if score else 0
                        print(f"[score] {non_zero_count} non-zero rewards, final={last_value:.4f}")
                    else:
                        print("[score]", score)
                
                # Print turn count and info_gain_reward (for both training and validation)
                if info_gain_reward:
                    num_turns = len(info_gain_reward) + 1
                    print(f"[turns]", num_turns)
                    print(f"[info_gain_reward]", info_gain_reward)

        if is_validation:
            return {
                "f1_scores": f1_scores,
                "em_scores": em_scores,
                "noformatf1_scores": noformatf1_scores,
                "reward_tensor": reward_tensor,
            }
        if return_dict:
            return {
                "reward_tensor": reward_tensor,
                "reward_extra_info": reward_extra_info,
            }
        else:
            return reward_tensor
