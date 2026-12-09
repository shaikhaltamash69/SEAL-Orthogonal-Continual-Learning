"""
tests/test_self_edit_behavior.py

BEHAVIOUR tests for synthetic_mode == "self_edit". No source-text inspection anywhere:
every assertion is on values that the real code produces when it runs on a tiny random
Qwen2 + real PEFT LoRA, with a deterministic, invertible stub tokenizer. No network.

Fixtures replace only (a) the tokenizer, (b) `model.generate` in the tests that need a
KNOWN generated text, and (c) `evaluate_all_facts` in the full-run tests.
"""
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, Qwen2Config

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import src.self_edit_loop as sel  # noqa: E402
from src.logger import RunLogger  # noqa: E402
from src.self_edit_loop import ReplayLoRASEALLoop, SEALSelfEditLoop  # noqa: E402

# --------------------------------------------------------------------------- #
#  Test doubles                                                                #
# --------------------------------------------------------------------------- #
OFFSET = 10  # ids 0..9 are special tokens; chr(9) -> id 10 ... (invertible for ASCII)


class Enc(dict):
    def to(self, device):
        return self


class StubTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    bos_token_id = 2

    def __init__(self, chat_template=None):
        self.chat_template = chat_template

    @staticmethod
    def enc(text):
        return [min(max(ord(c) - 9, 0), 180) + OFFSET for c in text]

    def decode(self, ids, skip_special_tokens=True):
        if torch.is_tensor(ids):
            ids = ids.tolist()
        return "".join(chr(int(i) - OFFSET + 9) for i in ids if int(i) >= OFFSET)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        assert tokenize is False and add_generation_prompt is True
        return "<|user|>" + messages[0]["content"] + "<|assistant|>"

    def __call__(self, text, return_tensors=None, padding=False, truncation=False,
                 max_length=None, **kw):
        ids = [self.bos_token_id] + self.enc(text) + [self.eos_token_id]
        if truncation and max_length and len(ids) > max_length:
            ids = ids[: max_length - 1] + [self.eos_token_id]
        if padding == "max_length" and max_length:
            ids = ids + [self.pad_token_id] * (max_length - len(ids))
        if return_tensors == "pt":
            t = torch.tensor([ids])
            return Enc(input_ids=t, attention_mask=(t != self.pad_token_id).long())
        return Enc(input_ids=ids)


def tiny_model():
    torch.manual_seed(0)
    cfg = Qwen2Config(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, vocab_size=200,
                      max_position_embeddings=1024)
    base = AutoModelForCausalLM.from_config(cfg)
    lora = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, bias="none",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                      task_type="CAUSAL_LM")
    return get_peft_model(base, lora)


PASSAGE = "Zorblax University opened its observatory in 1987 and named it after Quillon."
TITLE = "Zorblax Observatory"
ANSWER_SENTINEL = "ZQXANSWERSENTINEL"


def make_fact(i=0):
    return {
        "id": f"fact_{i:03d}",
        "title": f"{TITLE} {i}",
        "passage": f"{PASSAGE} Detail number {i}.",
        "qa_pairs": [{"question": f"What is detail {i}?", "answer": f"{ANSWER_SENTINEL}{i}"}],
    }


def make_loop(tmp_path, cls=SEALSelfEditLoop, tokenizer=None, **cfg):
    config = {"run_id": "t", "results_dir": str(tmp_path), "model_name": "tiny",
              "synthetic_mode": "self_edit", "sft_epochs": 1, "lr": 1e-3,
              "max_length": 512, "eval_match": "contains"}
    config.update(cfg)
    loop = object.__new__(cls)
    loop.config = config
    loop.model = tiny_model()
    loop.model.eval()
    loop.tokenizer = tokenizer or StubTokenizer()
    loop.device = torch.device("cpu")
    loop.logger = RunLogger(config["run_id"], config["results_dir"])
    loop.logger.log_config(config)
    if cls is ReplayLoRASEALLoop:
        loop.replay_buffer = []
    return loop


class GenSpy:
    """Replaces model.generate. Records the decoded prompt and the kwargs; returns a reply."""

    def __init__(self, loop, reply=lambda prompt: "- Statement one is long enough to pass.",
                 n_new=None):
        self.loop, self.reply, self.n_new = loop, reply, n_new
        self.prompts, self.kwargs, self.calls = [], [], 0
        loop.model.generate = self  # instance attribute shadows the method

    def __call__(self, **kw):
        self.calls += 1
        ids = kw["input_ids"]
        prompt = self.loop.tokenizer.decode(ids[0])
        self.prompts.append(prompt)
        self.kwargs.append({k: v for k, v in kw.items() if k not in ("input_ids", "attention_mask")})
        new = StubTokenizer.enc(self.reply(prompt)) if self.n_new is None else [50] * self.n_new
        return torch.cat([ids, torch.tensor([new], dtype=ids.dtype)], dim=1)


class ForwardCapture:
    """Records input_ids of every real forward pass of the model (what SFT trains on)."""

    def __init__(self, loop):
        self.seqs = []
        self.tok = loop.tokenizer

        def hook(module, args, kwargs):
            ids = kwargs.get("input_ids", args[0] if args else None)
            self.seqs.append(self.tok.decode(ids[0]))

        loop.model.register_forward_pre_hook(hook, with_kwargs=True)


def run_log(loop):
    with open(Path(loop.logger.log_path)) as f:
        return json.load(f)


def mock_evaluate(model, tokenizer, fact_pool, evaluated_fact_ids, device, eval_match,
                  return_details=False):
    acc = {fid: 0.5 for fid in evaluated_fact_ids}
    if return_details:
        by = {f["id"]: f for f in fact_pool}
        return acc, {fid: [True] * len(by[fid]["qa_pairs"]) for fid in evaluated_fact_ids}
    return acc


def run_replay(loop, facts):
    with patch.object(sel, "evaluate_all_facts", side_effect=mock_evaluate):
        return loop.run(fact_pool=facts, order=[f["id"] for f in facts],
                        baseline_accuracy={f["id"]: 0.0 for f in facts})


# --------------------------------------------------------------------------- #
#  T1  prompt content and leakage guard (through the real step / run paths)    #
# --------------------------------------------------------------------------- #
def test_T1_prompt_has_title_and_passage_and_never_the_answers_vanilla_path(tmp_path):
    loop = make_loop(tmp_path)
    spy = GenSpy(loop)
    fact = make_fact(0)
    loop.self_edit_step(fact, 0)
    assert spy.calls == 1
    p = spy.prompts[0]
    assert fact["title"] in p and fact["passage"] in p
    assert "implications" in p
    assert ANSWER_SENTINEL not in p and "What is detail" not in p


def test_T1b_prompt_never_contains_answers_replay_path(tmp_path):
    loop = make_loop(tmp_path, cls=ReplayLoRASEALLoop)
    spy = GenSpy(loop)
    facts = [make_fact(i) for i in range(3)]
    run_replay(loop, facts)
    assert spy.calls == 3
    for p, f in zip(spy.prompts, facts):
        assert f["title"] in p and f["passage"] in p
        assert ANSWER_SENTINEL not in p and "What is detail" not in p


# --------------------------------------------------------------------------- #
#  T2  decoding arguments actually passed to generate                          #
# --------------------------------------------------------------------------- #
def test_T2_generate_receives_greedy_args_even_if_model_config_says_sampling(tmp_path):
    loop = make_loop(tmp_path)
    gc = loop.model.generation_config  # emulate Qwen's shipped generation_config.json
    gc.do_sample, gc.temperature, gc.top_p, gc.top_k, gc.repetition_penalty = True, 0.7, 0.8, 20, 1.05
    spy = GenSpy(loop)
    loop._self_edit_generate(PASSAGE, TITLE)
    kw = spy.kwargs[0]
    assert kw["do_sample"] is False
    assert kw["max_new_tokens"] == 256  # default
    assert kw["repetition_penalty"] == 1.0
    assert kw.get("temperature") is None and kw.get("top_p") is None and kw.get("top_k") is None


def test_T2b_max_new_tokens_follows_config(tmp_path):
    loop = make_loop(tmp_path, self_edit_max_new_tokens=17)
    spy = GenSpy(loop)
    loop._self_edit_generate(PASSAGE, TITLE)
    assert spy.kwargs[0]["max_new_tokens"] == 17


def test_T2c_real_generation_equals_independent_greedy_reference(tmp_path):
    loop = make_loop(tmp_path, self_edit_max_new_tokens=40)
    gc = loop.model.generation_config
    gc.do_sample, gc.temperature, gc.top_p, gc.top_k, gc.repetition_penalty = True, 0.7, 0.8, 20, 1.05
    out = loop._self_edit_generate(PASSAGE, TITLE)
    # independent reference: build the same prompt text from the stub and run plain greedy
    tok = loop.tokenizer
    spy_prompt = {}
    real_generate = type(loop.model).generate

    def capture(self_, **kw):
        spy_prompt["ids"] = kw["input_ids"]
        return real_generate(self_, **kw)

    ids = None
    with patch.object(type(loop.model), "generate", capture):
        loop._self_edit_generate(PASSAGE, TITLE)
    ids = spy_prompt["ids"]
    with torch.no_grad():
        ref = real_generate(loop.model, input_ids=ids, attention_mask=torch.ones_like(ids),
                            max_new_tokens=40, do_sample=False, repetition_penalty=1.0,
                            temperature=None, top_p=None, top_k=None,
                            pad_token_id=tok.eos_token_id)
    assert out["raw_text"] == tok.decode(ref[0][ids.shape[1]:]).strip()


# --------------------------------------------------------------------------- #
#  T3  determinism                                                             #
# --------------------------------------------------------------------------- #
def test_T3_generation_is_deterministic_across_rng_states(tmp_path):
    loop = make_loop(tmp_path, self_edit_max_new_tokens=40)
    torch.manual_seed(1)
    a = loop._self_edit_generate(PASSAGE, TITLE)
    torch.manual_seed(12345)
    b = loop._self_edit_generate(PASSAGE, TITLE)
    assert a["raw_text"] == b["raw_text"] and a["new_tokens"] == b["new_tokens"]
    assert a["prompt_hash"] == b["prompt_hash"]


# --------------------------------------------------------------------------- #
#  T4  no side effects                                                         #
# --------------------------------------------------------------------------- #
def _param_digest(model):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


@pytest.mark.parametrize("was_training", [True, False])
def test_T4_generation_changes_no_weights_no_rng_and_restores_mode(tmp_path, was_training):
    loop = make_loop(tmp_path, self_edit_max_new_tokens=20)
    loop.model.train(was_training)
    before, rng = _param_digest(loop.model), torch.get_rng_state().clone()
    loop._self_edit_generate(PASSAGE, TITLE)
    assert _param_digest(loop.model) == before
    assert torch.equal(torch.get_rng_state(), rng)
    assert loop.model.training is was_training


# --------------------------------------------------------------------------- #
#  T5 / T6  what SFT actually trains on                                        #
# --------------------------------------------------------------------------- #
REPLY = "- Quillon is the namesake of the Zorblax observatory."


def test_T5_sft_trains_on_generated_text_only(tmp_path):
    loop = make_loop(tmp_path)
    GenSpy(loop, reply=lambda p: REPLY)
    cap = ForwardCapture(loop)
    fact = make_fact(0)
    loop.self_edit_step(fact, 0)
    assert cap.seqs, "SFT never ran a forward pass"
    assert cap.seqs[0] == REPLY
    assert fact["passage"] not in cap.seqs[0] and fact["title"] not in cap.seqs[0]


def test_T6_include_passage_true_trains_on_passage_then_generated(tmp_path):
    loop = make_loop(tmp_path, self_edit_include_passage=True)
    GenSpy(loop, reply=lambda p: REPLY)
    cap = ForwardCapture(loop)
    fact = make_fact(0)
    loop.self_edit_step(fact, 0)
    assert cap.seqs[0] == f"Title: {fact['title']}\n\n{fact['passage']}\n\n{REPLY}"


def test_T6b_include_passage_defaults_to_false(tmp_path):
    loop = make_loop(tmp_path)
    GenSpy(loop, reply=lambda p: REPLY)
    out = loop._self_edit_generate(PASSAGE, TITLE)
    assert out["include_passage"] is False and out["training_text"] == REPLY


# --------------------------------------------------------------------------- #
#  T7  fallback                                                                #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("reply,expect_fallback", [
    ("", True), ("short text", True), ("x" * 19, True), ("y" * 20, False),
])
def test_T7_fallback_threshold_text_and_log(tmp_path, reply, expect_fallback):
    loop = make_loop(tmp_path)
    GenSpy(loop, reply=lambda p: reply)
    cap = ForwardCapture(loop)
    fact = make_fact(0)
    loop.self_edit_step(fact, 0)
    meta = run_log(loop)["steps"]["0"]["metadata"]
    assert meta["self_edit_fallback"] is expect_fallback
    if expect_fallback:
        assert cap.seqs[0] == f"Title: {fact['title']}\n\n{fact['passage']}"
        assert meta["self_edit_fallback_reason"] in ("empty_generation", "below_min_chars_20")
        assert (meta["self_edit_fallback_reason"] == "empty_generation") is (reply == "")
        assert meta["self_edit_raw"] == reply
    else:
        assert cap.seqs[0] == reply
        assert meta["self_edit_fallback_reason"] is None


def test_T7b_min_chars_is_configurable(tmp_path):
    loop = make_loop(tmp_path, self_edit_min_chars=5)
    GenSpy(loop, reply=lambda p: "abcdef")
    assert loop._self_edit_generate(PASSAGE, TITLE)["fallback"] is False


# --------------------------------------------------------------------------- #
#  T8  logging in a full run                                                   #
# --------------------------------------------------------------------------- #
def test_T8_full_replay_run_logs_every_key_and_matches_what_forward_saw(tmp_path):
    loop = make_loop(tmp_path, cls=ReplayLoRASEALLoop)
    GenSpy(loop, reply=lambda p: f"- Fact about {p.split('Title: ')[1].split(chr(10))[0]} recorded.")
    cap = ForwardCapture(loop)
    facts = [make_fact(i) for i in range(3)]
    run_replay(loop, facts)
    log = run_log(loop)
    assert log["steps"].keys() == {"0", "1", "2"}
    first_seq_index = {0: 0, 1: 1, 2: 3}  # sequences per step: 1, 2, 3 (epochs=1)
    assert len(cap.seqs) == 1 + 2 + 3
    for i, f in enumerate(facts):
        step = log["steps"][str(i)]
        m = step["metadata"]
        expected = f"- Fact about {f['title']} recorded."
        assert step["synthetic_data"] == expected
        assert cap.seqs[first_seq_index[i]] == expected
        assert m["self_edit_raw"] == expected
        assert m["self_edit_fallback"] is False and m["self_edit_fallback_reason"] is None
        assert m["self_edit_new_tokens"] == len(expected) and isinstance(m["self_edit_new_tokens"], int)
        assert m["self_edit_hit_limit"] is False
        assert m["self_edit_include_passage"] is False
        assert m["self_edit_train_truncated"] is False
        assert isinstance(m["self_edit_prompt_hash"], str) and len(m["self_edit_prompt_hash"]) == 64


def test_T8b_prompt_hash_is_sha256_of_the_prompt_and_changes_with_passage(tmp_path):
    loop = make_loop(tmp_path)
    spy = GenSpy(loop)
    a = loop._self_edit_generate(PASSAGE, TITLE)
    b = loop._self_edit_generate(PASSAGE + " More.", TITLE)
    assert a["prompt_hash"] == hashlib.sha256(spy.prompts[0].encode()).hexdigest()
    assert a["prompt_hash"] != b["prompt_hash"]


# --------------------------------------------------------------------------- #
#  T9  replay buffer                                                           #
# --------------------------------------------------------------------------- #
def test_T9_replay_buffer_holds_generated_text_and_is_replayed_in_order(tmp_path):
    loop = make_loop(tmp_path, cls=ReplayLoRASEALLoop)
    GenSpy(loop, reply=lambda p: f"- Fact about {p.split('Title: ')[1].split(chr(10))[0]} recorded.")
    cap = ForwardCapture(loop)
    facts = [make_fact(i) for i in range(3)]
    run_replay(loop, facts)
    texts = [f"- Fact about {f['title']} recorded." for f in facts]
    assert loop.replay_buffer == texts
    assert cap.seqs[3:6] == [texts[2], texts[0], texts[1]]  # step 2: current + replay


def test_T9b_passage_mode_is_unchanged_and_never_generates(tmp_path):
    loop = make_loop(tmp_path, cls=ReplayLoRASEALLoop, synthetic_mode="passage")
    spy = GenSpy(loop)
    cap = ForwardCapture(loop)
    facts = [make_fact(i) for i in range(3)]
    run_replay(loop, facts)
    texts = [f"Title: {f['title']}\n\n{f['passage']}" for f in facts]
    assert spy.calls == 0
    assert loop.replay_buffer == texts
    assert cap.seqs[3:6] == [texts[2], texts[0], texts[1]]
    assert "metadata" not in run_log(loop)["steps"]["0"]


def test_T9c_passage_mode_generate_synthetic_data(tmp_path):
    loop = make_loop(tmp_path, synthetic_mode="passage")
    spy = GenSpy(loop)
    assert loop.generate_synthetic_data(PASSAGE, TITLE) == f"Title: {TITLE}\n\n{PASSAGE}"
    assert spy.calls == 0


# --------------------------------------------------------------------------- #
#  T10  hit_limit                                                              #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("n_new,expect", [(16, True), (15, False), (3, False)])
def test_T10_hit_limit_only_when_generation_used_the_whole_budget(tmp_path, n_new, expect):
    loop = make_loop(tmp_path, self_edit_max_new_tokens=16)
    GenSpy(loop, n_new=n_new)
    out = loop._self_edit_generate(PASSAGE, TITLE)
    assert out["new_tokens"] == n_new and out["hit_limit"] is expect


# --------------------------------------------------------------------------- #
#  T11  chat template                                                          #
# --------------------------------------------------------------------------- #
def test_T11_chat_template_applied_only_when_tokenizer_has_one(tmp_path):
    loop = make_loop(tmp_path, tokenizer=StubTokenizer(chat_template="x"))
    spy = GenSpy(loop)
    loop._self_edit_generate(PASSAGE, TITLE)
    assert spy.prompts[0].startswith("<|user|>") and spy.prompts[0].endswith("<|assistant|>")
    assert PASSAGE in spy.prompts[0]
    loop2 = make_loop(tmp_path / "b", tokenizer=StubTokenizer(chat_template=None))
    spy2 = GenSpy(loop2)
    loop2._self_edit_generate(PASSAGE, TITLE)
    assert "<|user|>" not in spy2.prompts[0] and PASSAGE in spy2.prompts[0]


# --------------------------------------------------------------------------- #
#  T12  truncation flag                                                        #
# --------------------------------------------------------------------------- #
def test_T12_train_truncated_flag(tmp_path):
    loop = make_loop(tmp_path, max_length=60)
    GenSpy(loop, reply=lambda p: "z" * 100)
    assert loop._self_edit_generate(PASSAGE, TITLE)["train_truncated"] is True
    GenSpy(loop, reply=lambda p: "z" * 30)
    assert loop._self_edit_generate(PASSAGE, TITLE)["train_truncated"] is False
