"""
debug_cipo_forward.py
=====================
从训练集取 1 条样本，跑完整的 CIPO CPMI 前向传播验证流程：
  1. 加载 Qwen2.5-7B-Instruct tokenizer + 模型（单 GPU，bfloat16）
  2. 对该样本构造完整的多轮对话（调用本地检索服务）
  3. 手动执行 CPMI 计算逻辑，打印：
     - 每轮的 evidence token 范围
     - <think> span token 范围
     - l_evd / l_prior / cpmi 值
  4. 打印最终 info_gain_rewards

运行方式（igpo 目录下）：
    PYTHONPATH=. python3 debug_cipo_forward.py
"""

import os, sys, json, re, math, torch
import pandas as pd
import requests

os.environ.setdefault("PET_NODE_RANK", "0")
os.environ.setdefault("VLLM_ATTENTION_BACKEND", "XFORMERS")

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

# ── 路径配置 ──────────────────────────────────────────────────────────
MODEL_PATH = "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-hmart-waimaiad/canyin/guoxingyu08/github.com/qwen/Qwen2.5-7B-Instruct"
TRAIN_FILE  = os.path.join(ROOT, "data/train.parquet")
RETRIEVE_URL = "http://127.0.0.1:8000/retrieve"
# ─────────────────────────────────────────────────────────────────────

from transformers import AutoTokenizer, AutoModelForCausalLM

print("=" * 60)
print("Step 1: loading tokenizer + model (bfloat16, single GPU)")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, dtype=torch.bfloat16, device_map=device,
    trust_remote_code=True
)
model.eval()
print(f"  model device: {device}, dtype: {model.dtype}")

# ── Tokenize helper tags ──────────────────────────────────────────────
# IMPORTANT: In Qwen tokenizer, '<tool_response>' before '\n' merges '>\n' into one token.
# So we search for the PREFIX '<tool_response' (without '>') to reliably find the open tag.
# The close tag '</tool_response>' is followed by '<|im_end|>' which doesn't cause merging,
# so it can be matched with the full sequence.
tool_resp_open_prefix_ids = tokenizer.encode("<tool_response", add_special_tokens=False)  # 3 tokens
tool_resp_close_ids       = tokenizer.encode("</tool_response>", add_special_tokens=False)
close_think_ids           = tokenizer.encode("</think>", add_special_tokens=False)
pad_id = tokenizer.pad_token_id

print(f"  tool_resp_open_prefix : {tool_resp_open_prefix_ids}  {repr(tokenizer.decode(tool_resp_open_prefix_ids))}")
print(f"  tool_resp_close       : {tool_resp_close_ids}  {repr(tokenizer.decode(tool_resp_close_ids))}")
print(f"  close_think           : {close_think_ids}  {repr(tokenizer.decode(close_think_ids))}")

MAX_NEW   = 512
MAX_TURNS = 4

# ── helper: compute per-response-token log-probs ─────────────────────
@torch.no_grad()
def compute_log_probs(input_ids: torch.Tensor,
                      attention_mask: torch.Tensor,
                      response_len: int) -> torch.Tensor:
    """Return [response_len] log-probs for the last `response_len` response tokens."""
    out = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = out.logits  # [1, seq, vocab]
    log_probs = torch.log_softmax(logits, dim=-1)
    seq_len  = input_ids.shape[1]
    resp_start = seq_len - response_len
    # logits[:, t-1, :] predicts token at position t
    resp_lp = log_probs[0, resp_start - 1: seq_len - 1, :]           # [R, vocab]
    resp_ids = input_ids[0, resp_start:].unsqueeze(-1)                # [R, 1]
    token_log_probs = resp_lp.gather(-1, resp_ids).squeeze(-1)        # [R]
    return token_log_probs

# ── find evidence span via '<tool_response' prefix ───────────────────
def find_last_evidence_span(ids_list):
    """
    Returns (start, end_exclusive) token indices of the LAST
    <tool_response>...</tool_response> block in ids_list.

    We match the open tag using the 3-token prefix '<tool_response' (without '>')
    because in context Qwen tokenizer merges '>\n' into a single token '>\n' (id 397).
    """
    open_pfx  = tool_resp_open_prefix_ids   # e.g. [27, 14172, 9655]
    close_seq = tool_resp_close_ids          # e.g. [522, 14172, 9655, 29]
    pfx_len   = len(open_pfx)
    cls_len   = len(close_seq)

    opens = [p for p in range(len(ids_list) - pfx_len + 1)
             if ids_list[p:p + pfx_len] == open_pfx]
    if not opens:
        return None, None
    last_open = opens[-1]
    # skip prefix + 1 token (the '>'  or  '>\n' token)
    search_from = last_open + pfx_len + 1
    for p in range(search_from, len(ids_list) - cls_len + 1):
        if ids_list[p:p + cls_len] == close_seq:
            return last_open, p + cls_len
    return None, None


def find_think_span(ids_list):
    """Return (start, end_exclusive) of <think>...</think> in the response.
    Start is first non-pad token. End is after </think>."""
    start = 0
    while start < len(ids_list) and ids_list[start] == pad_id:
        start += 1
    cls_len = len(close_think_ids)
    for p in range(start, len(ids_list) - cls_len + 1):
        if ids_list[p:p + cls_len] == close_think_ids:
            return start, p + cls_len
    return start, len(ids_list)


# ── Load 1 sample ─────────────────────────────────────────────────────
print("\nStep 2: loading 1 training sample")
df = pd.read_parquet(TRAIN_FILE)
row = df.iloc[0]
question     = row["prompt"][0]["content"]
ground_truth = row["reward_model"]["ground_truth"]
print(f"  Q: {question}")
print(f"  A: {ground_truth}")

# ── Build initial messages ─────────────────────────────────────────────
from tools_server.initialize_prompts import SYSTEM_PROMPT
messages = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user",   "content": question},
]

info_gain_rewards = []   # list of dicts

print("\nStep 3: multi-turn generation + CPMI computation")
print("=" * 60)

for step in range(MAX_TURNS):
    print(f"\n--- Turn {step} ---")

    # Build prompt text
    prompt_text = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    ) + "<think>"

    enc = tokenizer(prompt_text, return_tensors="pt").to(device)
    prompt_ids  = enc["input_ids"]       # [1, P]
    prompt_attn = enc["attention_mask"]  # [1, P]
    P = prompt_ids.shape[1]

    # Generate response
    with torch.no_grad():
        out = model.generate(
            input_ids=prompt_ids,
            attention_mask=prompt_attn,
            max_new_tokens=MAX_NEW,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=pad_id,
        )
    resp_ids_1d = out[0, P:]   # [R], no batch dim
    resp_text   = tokenizer.decode(resp_ids_1d, skip_special_tokens=False)
    print(f"  Response ({len(resp_ids_1d)} tokens): {repr(resp_text[:250])} ...")

    full_text = "<think>" + resp_text
    is_final  = "<answer>" in full_text and "</answer>" in full_text
    has_tool  = "<tool_call>" in full_text and "</tool_call>" in full_text

    if not is_final and not has_tool:
        print("  → malformed response (no answer/tool_call), stopping")
        break

    # ── CPMI computation for this turn ────────────────────────────────
    prompt_ids_list = prompt_ids[0].tolist()

    # Debug: check if <tool_response> text is in prompt
    decoded_prompt = tokenizer.decode(prompt_ids_list, skip_special_tokens=False)
    tr_pos = decoded_prompt.find("<tool_response>")
    print(f"  Prompt tokens: {len(prompt_ids_list)},  '<tool_response>' present: {tr_pos >= 0}")

    ev_start, ev_end = find_last_evidence_span(prompt_ids_list)
    print(f"  Evidence span: [{ev_start}, {ev_end})")

    if ev_start is not None:
        resp_2d      = resp_ids_1d.unsqueeze(0)                         # [1, R]
        R            = resp_2d.shape[1]
        resp_attn    = (resp_2d != pad_id).long()                       # [1, R]
        full_ids_    = torch.cat([prompt_ids,  resp_2d],     dim=1)    # [1, P+R]
        full_attn_   = torch.cat([prompt_attn, resp_attn],   dim=1)    # [1, P+R]

        th_start, th_end = find_think_span(resp_ids_1d.tolist())
        think_len = th_end - th_start
        think_text = tokenizer.decode(resp_ids_1d[th_start:th_end], skip_special_tokens=False)
        print(f"  <think> span in response: [{th_start}, {th_end})  len={think_len}")
        print(f"  <think> text (first 100): {repr(think_text[:100])}")

        if think_len > 0:
            # l_evd – normal forward (evidence visible)
            lp_evd = compute_log_probs(full_ids_, full_attn_, R)

            # l_prior – mask evidence tokens (set attention=0 for evidence positions)
            masked_attn = full_attn_.clone()
            masked_attn[0, ev_start:ev_end] = 0
            lp_prior = compute_log_probs(full_ids_, masked_attn, R)

            l_evd_mean  = lp_evd[th_start:th_end].sum().item() / think_len
            l_prior_mean = lp_prior[th_start:th_end].sum().item() / think_len
            cpmi = l_evd_mean - l_prior_mean

            print(f"  l_evd  (mean over <think>): {l_evd_mean:.4f}")
            print(f"  l_prior(mean over <think>): {l_prior_mean:.4f}")
            indicator = "✓ POSITIVE (evidence is informative)" if cpmi > 0 else "✗ NEGATIVE (evidence less useful)"
            print(f"  CPMI = {cpmi:.4f}  {indicator}")

            info_gain_rewards.append({
                "turn": step, "cpmi": cpmi,
                "l_evd": l_evd_mean, "l_prior": l_prior_mean,
                "think_len": think_len,
                "ev_start": ev_start, "ev_end": ev_end,
            })
        else:
            print("  <think> span is empty, skipping CPMI")
    else:
        print("  No evidence in prompt this turn → skipping CPMI")

    if is_final:
        ans = re.search(r"<answer>(.*?)</answer>", full_text, re.DOTALL)
        if ans:
            print(f"  FINAL ANSWER: {ans.group(1).strip()!r}")
            print(f"  GROUND TRUTH: {ground_truth!r}")
        break

    # ── Call retrieval service ────────────────────────────────────────
    tc_match = re.search(r"<tool_call>(.*?)</tool_call>", full_text, re.DOTALL)
    if not tc_match:
        print("  No tool_call found, stopping")
        break

    try:
        tc = json.loads(tc_match.group(1).strip())
        raw_q = tc.get("arguments", {}).get("query", "")
        # Model may output query as a JSON list string; take the first element
        if isinstance(raw_q, list):
            query = raw_q[0]
        elif isinstance(raw_q, str) and raw_q.strip().startswith("["):
            try:
                qlist = json.loads(raw_q.replace("'", '"'))
                query = qlist[0] if qlist else raw_q
            except Exception:
                query = raw_q
        else:
            query = raw_q

        print(f"  Calling retrieval: search('{query[:80]}')")
        resp = requests.post(
            RETRIEVE_URL,
            json={"queries": [query], "topk": 3},
            timeout=30
        )
        result_list = resp.json().get("result", [[]])
        passages = result_list[0] if result_list else []
        snippet = "\n".join(f"Doc {i+1}: {p[:400]}" for i, p in enumerate(passages))
        print(f"  Retrieved {len(passages)} docs | snippet: {snippet[:200]}...")

        # Append assistant turn + tool response to messages
        # Extract the <think>...</think> block from the generated response
        think_block = re.search(r"<think>(.*?)</think>", full_text, re.DOTALL)
        asst_content = ("<think>" + think_block.group(1) + "</think>") if think_block else ""
        messages.append({
            "role": "assistant",
            "content": asst_content,
            "tool_calls": [{"type": "function", "function": tc}]
        })
        messages.append({
            "role": "tool",
            "name": tc.get("name", "web_search"),
            "content": snippet
        })

    except Exception as e:
        print(f"  Retrieval error: {e}")
        break

# ── Summary ───────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("CPMI Reward Summary:")
if info_gain_rewards:
    for r in info_gain_rewards:
        print(f"  Turn {r['turn']}: CPMI={r['cpmi']:.4f}  "
              f"l_evd={r['l_evd']:.4f}  l_prior={r['l_prior']:.4f}  "
              f"think_len={r['think_len']}  ev_span=[{r['ev_start']},{r['ev_end']})")
    print(f"\nTotal CPMI turns: {len(info_gain_rewards)}")
    print("✓  CIPO forward pass VERIFIED!")
else:
    print("  No CPMI rewards observed.")
    print("  Possible reasons:")
    print("    - Model gave final answer without any tool call (turn 0 answer)")
    print("    - Retrieval failed → no evidence injected into prompt")
    print("    - Bug in evidence span detection (check debug output above)")
