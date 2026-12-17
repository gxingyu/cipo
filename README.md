# Reproduction instructions

Run the commands in Bash from the top level of this directory. The reference configuration uses Linux, one node with eight 80 GB GPUs and 32 CPU cores, and enough host memory for a 64.6 GB vector index and optimizer offload. Use a separate process for retrieval.

## 1. Install the training environment

Install Python 3.12, Git and a CUDA 12.8 toolkit with a compatible driver. Obtain a local checkout of the upstream Transformers library at revision `f048e845684894fe60440bb8506f26ffaf7b69ac`. Set `TRANSFORMERS_SRC` to its absolute directory. Run the final install command last to override the Transformers version constraint in vLLM 0.17 for Qwen3.5.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-search-comparison.txt
python -m pip install --no-build-isolation flash-attn==2.8.3 causal-conv1d==1.6.1
test "$(git -C "${TRANSFORMERS_SRC:?Set TRANSFORMERS_SRC}" rev-parse HEAD)" = f048e845684894fe60440bb8506f26ffaf7b69ac &&
  python -m pip install --no-deps 'huggingface-hub==1.8.0' 'tokenizers==0.22.2' "$TRANSFORMERS_SRC"
```

## 2. Prepare the models and data

Use the original Qwen2.5-3B-Instruct or Qwen3.5-4B checkpoint. Place the complete model directory, including the configuration, tokenizer and weights, under `models/`. To download the public base models and run the offline tests for both tokenizers, use the following commands.

```bash
for base in Qwen2.5-3B-Instruct Qwen3.5-4B; do
  hf download "Qwen/$base" --local-dir "models/$base"
done
python -m pytest -q tests
```

Keep the supplied Parquet files unchanged. Training uses `data/train.parquet` (80,000 questions). Checkpoint selection uses `data/dev.parquet` (875 questions). Evaluation uses `data/test.parquet` (3,197 questions). The development and test sets share some questions, including all 125 Bamboogle questions.

## 3. Start retrieval in a second terminal

Use Python 3.10 and a separate environment. The preparation script downloads the Wikipedia corpus, the two parts of the E5 FlatIP index and the E5-base-v2 encoder. Reserve about 129 GB for the index parts and merged index, plus space for the corpus, cache and training checkpoints.

```bash
python3.10 -m venv .venv-retrieval
source .venv-retrieval/bin/activate
python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r tools_server/requirements-retrieval.txt
python tools_server/prepare_retrieval.py
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python tools_server/search/retrieval_server.py \
  --index_path retrieval_assets/e5_Flat.index \
  --corpus_path retrieval_assets/wiki-18.jsonl \
  --retriever_model retrieval_assets/e5-base-v2 --shard_flat --batch_size 32
```

Leave this process running. In the training terminal, wait until `curl -fsS http://127.0.0.1:8000/health` returns `{"status":"ok"}`. Each search returns three passages. The agent can search up to five times before its last answer opportunity.

## 4. Train and select a checkpoint

Run one job at a time. Use a fresh output directory for each run. Set `base` to either model name from step 2. To run the outcome-only comparison, repeat steps 4 and 5 with `mode=search_r1`.

```bash
source .venv/bin/activate
base=Qwen2.5-3B-Instruct
mode=evidence
run="outputs/$mode-$base"
EVIDENCE_LAMBDA=0.3 bash scripts/run_search.sh "$mode" "models/$base" "$run"
checkpoint=$(python scripts/select_checkpoint.py "$run")
```

The configuration uses seed 42, 64 questions per batch, eight trajectories per question, a learning rate of 1e-6 and 200 training iterations. Non-finite gradients can cause skipped optimizer updates. The evidence correction uses bounded local credit with a coefficient of 0.3. The launcher fixes the prompt date for reproducibility.

The trainer evaluates the initial policy and saves checkpoints at steps 40, 80, 120, 160 and 200. The selection script picks the saved step with the highest development macro F1 and resolves ties in favor of the earlier step.

## 5. Evaluate and score

In the same shell, evaluate the selected checkpoint with one greedy trajectory per test question.

```bash
test_run="outputs/test-$mode-$base"
bash scripts/run_search.sh test "models/$base" "$test_run" "${checkpoint:?Select a checkpoint first}"
python -m scripts.score_test "$test_run/validation/${checkpoint##*_}.jsonl"
```

The scorer checks the original file, row count, question order and reference answers. It scores the last complete `<answer>` span against all aliases. Report the unweighted means of the seven benchmark F1 and exact-match scores over the full test split. The JSONL predictions and per-step metrics are in the evaluation run's `validation/` directory.
