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

## 4. Train each method

Run one job at a time. Use a fresh output directory for each run. Set `base` to either model name from step 2. To run the outcome-only comparison, repeat steps 4 and 5 with `mode=search_r1`.

```bash
source .venv/bin/activate
base=Qwen2.5-3B-Instruct
mode=evidence
run="outputs/$mode-$base"
EVIDENCE_LAMBDA=0.3 bash scripts/run_search.sh "$mode" "models/$base" "$run"
```

The configuration uses seed 42, 64 questions per batch, eight trajectories per question, a learning rate of 1e-6 and 200 training iterations. Non-finite gradients can cause skipped optimizer updates. The evidence correction uses bounded local credit with a coefficient of 0.3. The launcher fixes the prompt date for reproducibility.

The trainer evaluates the initial policy and saves checkpoints at steps 40, 80, 120, 160 and 200. The selection script picks the saved step with the highest development macro F1 and resolves ties in favor of the earlier step.

## 5. Evaluate the selected checkpoint with three inference seeds

Keep the retrieval server running. In the training terminal, run the following commands once per method. Use the same `base` and training directory `run` as in step 4 and a fresh output directory for each evaluation.

```bash
source .venv/bin/activate
base=Qwen2.5-3B-Instruct
run="outputs/evidence-$base"
checkpoint=$(python scripts/select_checkpoint.py "$run")
test_run="outputs/three-seeds-${run##*/}"
bash scripts/run_three_seeds.sh "models/$base" "$test_run" "${checkpoint:?Select a checkpoint first}"
```

For the outcome-only comparison, set `run="outputs/search_r1-$base"` before selecting its checkpoint.

The launcher loads the selected weights once and keeps them fixed. Each inference seed (42, 43, 44) runs through all 3,197 questions in `data/test.parquet` in file order. Each pass samples one trajectory per question with temperature 0.7, top-p 1.0 and top-k disabled. Each generation request derives its random seed from the inference seed, benchmark, question ID and turn. The three passes produce 9,591 trajectories per method.

Scoring uses the last complete `<answer>...</answer>` in the assistant output, excluding retrieved text. A missing answer scores zero. Each question receives the maximum normalized word-level F1 over its reference aliases. For each benchmark, compute mean F1 over its questions separately for each seed, then average the three means. `Avg.` is the unweighted mean of the seven **unrounded** benchmark scores.

Use the **`F1,mean` row of `$test_run/scores.csv`** for the results table. Values are on a 0–1 scale and rounded to three decimal places only for display. The CSV also includes individual seeds and exact match. `scores.json` preserves full precision. To verify and regenerate both files from the saved predictions in `validation/seed-{42,43,44}/` without decoding again, run `python -m scripts.score_three_seeds "$test_run"`.
