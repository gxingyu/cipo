# Contextual Information Policy Optimization for Search Agents

CIPO measures how much a search result changes the probability of the agent’s next action. It scores the same sampled action twice, with the latest result visible and masked, then adjusts the advantage of the search that produced that result. At λ = 0.3 the correction is bounded by 30% of the original advantage magnitude.

[![CIPO scores the same next action under two evidence conditions and assigns bounded credit to the preceding search](images/cipo-method.png)](images/cipo-method.pdf)

## Released weights

| Hugging Face checkpoint | Training step | Macro F1 | Macro EM |
|---|---:|---:|---:|
| [CIPO-Qwen2.5-3B-Instruct](https://huggingface.co/guosss/CIPO-Qwen2.5-3B-Instruct) | 160 | 41.15% | 33.10% |
| [CIPO-Qwen3.5-4B](https://huggingface.co/guosss/CIPO-Qwen3.5-4B) | 200 | 55.52% | 45.97% |

These reference scores come from greedy evaluation of the original training checkpoints on all 3,197 rows of `data/test.parquet`, in file order. Each of the seven benchmarks contributes equally to each macro score. The development and test splits overlap, including all 125 Bamboogle questions. The released weights are BF16 exports. See each model repository for its license.

## 1. Set up the trainer

Run commands from the repository root on Linux. The reference setup used one node with eight 80 GB GPUs, Python 3.12, PyTorch 2.10 with CUDA 12.8, and vLLM 0.17. Install Git and the matching CUDA toolkit for building extensions. The launcher imports the bundled [verl](https://github.com/verl-project/verl) code directly.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-search-comparison.txt
python -m pip install --no-build-isolation flash-attn==2.8.3 causal-conv1d==1.6.1
python -m pip install --no-deps 'huggingface-hub==1.8.0' 'tokenizers==0.22.2' \
  'transformers @ git+https://github.com/huggingface/transformers.git@f048e845684894fe60440bb8506f26ffaf7b69ac'
```

The final command deliberately overrides the Transformers version constraint declared by vLLM 0.17 to match the Qwen3.5 training environment. Keep it last. The legacy root scripts and `requirements.txt` use a different training recipe.

## 2. Start local retrieval

In a second terminal, use a separate Python 3.10 environment. The download script fetches [Search-R1](https://github.com/PeterGriffinJin/Search-R1) Wikipedia passages, the E5 FlatIP index and the E5-base-v2 encoder. Allow space for both index parts and the merged index (about 129 GB together), the corpus and its dataset cache. The server loads the 64.6 GB index into host RAM before sharding it across the visible GPUs in FP16.

```bash
python3.10 -m venv .venv-retrieval
source .venv-retrieval/bin/activate
python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r tools_server/requirements-retrieval.txt
python tools_server/prepare_retrieval.py
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python tools_server/search/retrieval_server.py \
  --index_path retrieval_assets/e5_Flat.index --corpus_path retrieval_assets/wiki-18.jsonl \
  --retriever_model retrieval_assets/e5-base-v2 --shard_flat --batch_size 32
```

Leave the server running. In the trainer terminal, check that `curl -fsS http://127.0.0.1:8000/health` returns `{"status":"ok"}`. Each tool call retrieves three passages. The agent may search up to five times and then give a final answer.

## 3. Evaluate released weights

Choose either model. Use a fresh output directory for each run. The same eight-GPU trainer handles evaluation, with training disabled and one greedy trajectory per question.

```bash
model=CIPO-Qwen2.5-3B-Instruct
# Alternatively, set model=CIPO-Qwen3.5-4B
hf download "guosss/$model" --local-dir "models/$model"
bash scripts/run_search.sh test "models/$model" "outputs/test-$model"
python -m scripts.score_test "outputs/test-$model/validation/0.jsonl"
```

Step 0 denotes weights loaded directly from Hugging Face. The trainer writes predictions and `metric_step_0.json` under `validation/`. The scoring command checks the original test file, row count, question order and references. It scores the last complete `<answer>` span against all answer aliases, then reports per-benchmark and macro token F1 and exact match. GPU kernels and retrieval ties may affect individual generations.

## 4. Train from a base model

The repository includes 80,000 training questions and 875 development questions. Run one job at a time. The default recipe uses seed 42, 64 questions × 8 trajectories per step, a learning rate of 1e-6, and 200 training iterations. A non-finite gradient can cause an optimizer update to be skipped. The [shared configuration](verl/trainer/config/search_comparison.yaml) and [launcher](scripts/run_search.sh) specify the full settings.

```bash
base=Qwen2.5-3B-Instruct
# Alternatively, set base=Qwen3.5-4B
hf download "Qwen/$base" --local-dir "models/$base"
run="outputs/cipo-$base"
bash scripts/run_search.sh cipo "models/$base" "$run"
checkpoint=$(python scripts/select_checkpoint.py "$run")
bash scripts/run_search.sh test "models/$base" "outputs/retrained-$base" "$checkpoint"
python -m scripts.score_test "outputs/retrained-$base/validation/${checkpoint##*_}.jsonl"
```

Training evaluates the initial policy and saves checkpoints at steps 40, 80, 120, 160 and 200. The selection script chooses the highest development macro F1 among these five saved steps. It uses the earlier step on ties. Training logs, rollout samples, per-turn scores and sharded checkpoints stay in the run directory. No tracking account is needed.

For the outcome-only Search-R1 comparison, run `bash scripts/run_search.sh search_r1 "models/$base" "outputs/search-r1-$base"`. To vary the CIPO correction, set `CIPO_LAMBDA` in the interval [0, 1) before launching a new training run. The default is 0.3.

## Checks

With both base tokenizers under `models/`, run the following regression tests without launching training or a retrieval server.

```bash
python -m pytest -q tests/test_{cipo_ablation,cipo_alignment,cipo_mechanism,search_r1_baseline,tool_input_errors}.py
```
