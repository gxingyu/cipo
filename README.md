# Contextual Information Policy Optimization for Search Agents

## Abstract
Search agents extend large language models beyond static parametric memory by enabling them to acquire and use external evidence during multi-step reasoning. For knowledge-intensive tasks involving complex or evolving information, their reliability depends not only on retrieving relevant evidence but also on using it to guide subsequent reasoning. However, existing methods primarily reward final-answer correctness or intermediate progress, without directly assessing whether post-retrieval actions are grounded in the retrieved evidence. This misalignment encourages prior-driven reasoning: agents form conclusions based on internal knowledge and use retrieval mainly to confirm them, resulting in confirmation bias and inefficient evidence use.
To address this issue, we propose Contextual Information Policy Optimization (CIPO), an evidence-oriented reinforcement learning framework that explicitly aligns policy optimization with external evidence use. CIPO assigns dense, turn-level credit to reasoning actions influenced by retrieved information, while combining this evidence-use signal with a global outcome reward to preserve answer correctness. With this manner, CIPO discourages evidence-detached guesses and promotes reasoning trajectories in which retrieved facts can guide or revise subsequent reasoning. Importantly, CIPO requires neither human process annotations nor an additional reward model or extra trajectory rollouts. Extensive experiments on seven in-domain and out-of-domain benchmarks show that CIPO reduces the prevalence of prior-driven reasoning and achieves state-of-the-art performance on most tasks.

## Method Overview
We propose CIPO, an evidence-oriented reinforcement learning framework for search agents. CIPO compares post-retrieval actions under evidence-visible and evidence-masked conditions to derive EALR rewards, combines them with outcome supervision to compute turn-level advantages and optimizes the policy using this combined learning signal.

![image-20260204220201360](images/method.png)

## Quick Start

### 0. Data Preparation

- `data/train.parquet` - Training data
- `data/dev.parquet` - Validation data
- `data/test.parquet` - Test data

### 1. Installation

```bash
conda create -n cipo python=3.10
conda activate cipo

pip install -r requirements.txt

pip install -e .
```

### 2. Retrieval Service

If you would like to call a local retriever as the search engine, you can install the environment as follows. (We recommend using a seperate environment.)

```bash
conda create -n retriever python=3.10
conda activate retriever

# we recommend installing torch with conda for faiss-gpu
conda install pytorch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 pytorch-cuda=12.1 -c pytorch -c nvidia
pip install transformers datasets pyserini

## install the gpu version faiss to guarantee efficient RL rollout
conda install -c pytorch -c nvidia faiss-gpu=1.8.0

## API function
pip install uvicorn fastapi
```

 Launch a local retrieval server:

```bash
conda activate retriever
bash tool_server/retrieval_launch.sh
```

### 3. Training

> **Supported Models**: We currently support Qwen series models (e.g., Qwen2.5-7B-Instruct and Qwen2.5-3B-Instruct).

Edit `train_cipo.sh` to configure training parameters, then run:

```bash
bash train_cipo.sh
```

Key Parameters:

| Parameter | Description |
|-----------|-------------|
| `MODEL_PATH` | Path to your model or Hugging Face model name (e.g., `Qwen/Qwen2.5-7B-Instruct`) |
| `OUTPUT` | Directory for saving checkpoints |
| `EVAL_LOG_PATH` | Directory for saving validation results |
| `data.train_files` | Path to training data (parquet format) |
| `data.val_files` | Path to validation data (parquet format) |
| `algorithm.gamma` | Discount factor for reward computation |
| `+algorithm.curriculum_f1_init/final` | Initial and final weight for outcome reward in curriculum learning |
| `trainer.save_freq` | Save checkpoint every N training steps |
| `trainer.test_freq` | Run validation every N training steps |
| `agent_grpo.n` | Number of rollouts per sample (GRPO group size) |
| `max_turns` | Maximum number of search turns allowed per episode |

### 4. Evaluation

Edit `evaluate.sh` to configure evaluation parameters, then run:

```bash
bash evaluate.sh
```

Key Parameters:


| Parameter | Description |
|-----------|-------------|
| `MODEL_PATH` | Path to your trained checkpoint |
| `TEST_FILES` | Path to test data (parquet format) |
| `OUTPUT_DIR` | Directory for saving evaluation results |
| `EVAL_LOG_PATH` | Directory for saving evaluation logs |
| `MAX_TURNS` | Maximum number of search turns allowed per episode |

