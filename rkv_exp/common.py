"""Shared helpers for the R-KV reproduction.

Paths, prompt construction, model loading (FullKV / R-KV / SnapKV via the
official monkeypatch), per-generate state reset (fix for upstream issue #67),
and an optional batch-chunked redundancy computation that is mathematically
identical to the official one but uses less temporary GPU memory.
"""
import hashlib
import json
import os
import sys

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RKV_REPO = os.path.join(PROJ, "R-KV", "HuggingFace")
DATA_DIR = os.path.join(RKV_REPO, "data")
EVAL_DIR = os.path.join(RKV_REPO, "evaluation")

# Large files (outputs, locks, logs) live on /work; override with RKV_ROOT.
RKV_ROOT = os.environ.get("RKV_ROOT", os.path.join("/work", os.environ.get("USER", "user"), "rkv"))
# Model: a local snapshot directory or a Hugging Face model id. All our runs used snapshot
# 6a6f4aa4197940add57724a7707d069478df56b1 of deepseek-ai/DeepSeek-R1-Distill-Llama-8B.
MODEL_PATH = os.environ.get("RKV_MODEL", "deepseek-ai/DeepSeek-R1-Distill-Llama-8B")

if RKV_REPO not in sys.path:
    sys.path.insert(0, RKV_REPO)

# Same template as the official run_math.py.
PROMPT_TEMPLATE = (
    "You are given a math problem.\n\nProblem: {question}\n\n You need to solve the "
    "problem step by step. First, you need to provide the chain-of-thought, then "
    "provide the final answer.\n\n Provide the final answer in the format: "
    "Final answer:  \\boxed{{}}"
)
QUESTION_KEY = {"aime24": "question", "math": "problem"}
DEFAULT_MAX_LENGTH = {"aime24": 32768, "math": 16384}

# Defaults used for every run unless a queue overrides them.
DEFAULT_CFG = {
    "mix_lambda": 0.1,
    "window_size": 8,
    "divide_length": 128,
    "first_tokens": 4,
    "retain_ratio": 0.2,
    "retain_direction": "last",
    "temperature": 0.6,
    "top_p": 0.95,
    "chat_template": True,
    "attn": "flash_attention_2",
    "seed_base": 661,
    "sim_chunk": 0,  # 0 = official cal_similarity; >0 = batch-chunked (identical math)
}


def load_problems(dataset):
    path = os.path.join(DATA_DIR, f"{dataset}.jsonl")
    with open(path) as f:
        return [json.loads(line) for line in f]


def build_prompt(tokenizer, dataset, example, chat_template=True):
    prompt = PROMPT_TEMPLATE.format(question=example[QUESTION_KEY[dataset]])
    if chat_template:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
    return prompt


def full_cfg(cfg):
    out = dict(DEFAULT_CFG)
    out.update(cfg)
    if out.get("max_length") is None:
        out["max_length"] = DEFAULT_MAX_LENGTH[out["dataset"]]
    if out["method"] == "fullkv":
        out["budget"] = None
    return out


def cfg_tag(cfg):
    """Directory name for one experimental configuration."""
    c = full_cfg(cfg)
    if c["method"] == "fullkv":
        name = "fullkv"
    else:
        name = f"{c['method']}_b{c['budget']}"
        if c["method"] == "rkv":
            name += f"_lam{c['mix_lambda']:g}"
    name += f"_n{c['num_samples']}"
    if c.get("extra_tag"):
        name += f"_{c['extra_tag']}"
    return f"{c['dataset']}/{name}"


def model_key(cfg):
    """Configs with the same key can share one loaded model."""
    c = full_cfg(cfg)
    keys = ["method", "budget", "mix_lambda", "window_size", "divide_length",
            "first_tokens", "retain_ratio", "retain_direction", "attn"]
    return tuple((k, c[k]) for k in keys)


def sample_seed(dataset, problem_idx, sample_start, seed_base):
    """Seed for the batch whose first sample index is `sample_start`.
    The same (problem, sample_start) gets the same seed under every method,
    so methods share random numbers (useful for paired comparisons)."""
    h = hashlib.sha256(f"{dataset}|{problem_idx}|{sample_start}|{seed_base}".encode())
    return int.from_bytes(h.digest()[:4], "little") & 0x7FFFFFFF


# --------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------
_ORIG = {}


def _save_originals():
    from transformers.models.llama import modeling_llama as ml
    if not _ORIG:
        _ORIG["init"] = ml.LlamaAttention.__init__
        _ORIG["fwd"] = ml.LlamaAttention.forward
        _ORIG["lm_fwd"] = ml.LlamaForCausalLM.forward


def _restore_originals():
    from transformers.models.llama import modeling_llama as ml
    ml.LlamaAttention.__init__ = _ORIG["init"]
    ml.LlamaAttention.forward = _ORIG["fwd"]
    ml.LlamaForCausalLM.forward = _ORIG["lm_fwd"]


def apply_sim_chunk(chunk):
    """Replace cal_similarity inside the R-KV module by a version that processes
    the batch in chunks of `chunk` sequences. Every operation in cal_similarity
    is independent across batch elements, so the result is the same; only the
    peak size of the temporary n x n tensors changes."""
    import torch
    from rkv import utils as rkv_utils
    from rkv.compression import r1_kv
    orig = rkv_utils.cal_similarity
    if chunk and chunk > 0:
        def chunked(key_states, **kw):
            b = key_states.shape[0]
            if b <= chunk:
                return orig(key_states, **kw)
            return torch.cat([orig(key_states[i:i + chunk], **kw) for i in range(0, b, chunk)], dim=0)
        r1_kv.cal_similarity = chunked
    else:
        r1_kv.cal_similarity = orig


def load_model(cfg):
    """Load tokenizer + model for one configuration (FullKV = unpatched HF)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from rkv.monkeypatch import replace_llama

    c = full_cfg(cfg)
    _save_originals()
    _restore_originals()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=True, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    if c["method"] != "fullkv":
        compression_config = {
            "method": c["method"],
            "method_config": {
                "budget": c["budget"],
                "window_size": c["window_size"],
                "mix_lambda": c["mix_lambda"],
                "retain_ratio": c["retain_ratio"],
                "retain_direction": c["retain_direction"],
                "first_tokens": c["first_tokens"],
            },
            "compression": None,
            "update_kv": True,
        }
        replace_llama(compression_config)
        apply_sim_chunk(c["sim_chunk"])

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        device_map="cuda", use_cache=True, attn_implementation=c["attn"],
    )
    model.eval()
    model.config.update({
        "divide_method": "step_length",
        "divide_length": c["divide_length"],
        "compression_content": "all",
    })
    if c["method"] != "fullkv":
        model.newline_token_ids = [tokenizer.encode(s)[-1] for s in ["\n", ".\n", ")\n", "\n\n", ".\n\n", ")\n\n"]]
        model.after_think_token_ids = [tokenizer.encode("</think>")[-1]]
    return tokenizer, model


def reset_compression_state(model):
    """Fix for upstream issue #67: `model.length` and `config.compression`
    persist across generate() calls, shifting when compression fires for every
    problem after the first. Resetting both reproduces a fresh process."""
    if hasattr(model, "length"):
        del model.length
    if getattr(model.config, "method", None) is not None:
        model.config.compression = None


class CompressionProbe:
    """Counts compression events and the largest KV length seen in layer 0."""

    def __init__(self, model):
        self.events = 0
        self.max_len = 0
        self.active = False
        layers = model.model.layers
        kvc = getattr(layers[0].self_attn, "kv_cluster", None)
        if kvc is None:
            return
        self.active = True
        orig = kvc.update_kv
        budget = kvc.budget

        def wrapped(k, q, v):
            n = k.shape[-2]
            if n > self.max_len:
                self.max_len = n
            if n >= budget:
                self.events += 1
            return orig(k, q, v)

        kvc.update_kv = wrapped

    def reset(self):
        self.events = 0
        self.max_len = 0
