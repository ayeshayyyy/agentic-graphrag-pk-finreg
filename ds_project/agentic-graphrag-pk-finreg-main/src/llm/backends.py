"""Generation backends behind one interface.

* ``HFLLM``      transformers + bitsandbytes 4-bit, fp16 compute (T4 has no bf16). Used on Colab/Kaggle.
* ``OllamaLLM``  local CPU smoke tests through an Ollama server (same Qwen2.5 family).
* ``CannedLLM``  deterministic, for tests and CI.

``generate_json`` asks for JSON matching a pydantic model. With HF it uses Outlines constrained
decoding when available and otherwise falls back to prompt + parse + validate with one repair
retry, so the caller always gets either a valid object or ``None``.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable
from typing import TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def extract_json(text: str) -> str | None:
    """Return the first balanced JSON object in ``text``."""
    start = text.find("{")
    while start >= 0:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
        start = text.find("{", start + 1)
    return None


def parse_model(text: str, model: type[T]) -> T | None:
    raw = extract_json(text)
    if raw is None:
        return None
    try:
        return model.model_validate_json(raw)
    except ValidationError:
        try:  # tolerate trailing commas / single quotes from small models
            fixed = re.sub(r",\s*([}\]])", r"\1", raw)
            return model.model_validate(json.loads(fixed))
        except (ValueError, ValidationError):
            return None


class LLM:
    name = "base"
    stats: dict

    def __init__(self) -> None:
        self.stats = {"calls": 0, "gen_seconds": 0.0, "json_fail": 0}

    # -- to implement ---------------------------------------------------------------------
    def _complete(self, system: str, user: str, max_new_tokens: int) -> str:
        raise NotImplementedError

    def _complete_json(self, system: str, user: str, model: type[T], max_new_tokens: int) -> str | None:
        return None  # no constrained decoding by default

    # -- public ---------------------------------------------------------------------------
    def generate(self, system: str, user: str, max_new_tokens: int = 512) -> str:
        t = time.time()
        out = self._complete(system, user, max_new_tokens)
        self.stats["calls"] += 1
        self.stats["gen_seconds"] += time.time() - t
        return out

    def generate_json(self, system: str, user: str, model: type[T], max_new_tokens: int = 512) -> T | None:
        t = time.time()
        raw = self._complete_json(system, user, model, max_new_tokens)
        self.stats["calls"] += 1
        if raw is not None:
            obj = parse_model(raw, model)
            if obj is not None:
                self.stats["gen_seconds"] += time.time() - t
                return obj
        schema = json.dumps(model.model_json_schema())
        sys2 = f"{system}\nReply with one JSON object only, matching this JSON schema:\n{schema}"
        out = self._complete(sys2, user, max_new_tokens)
        obj = parse_model(out, model)
        if obj is None:  # one repair attempt
            out = self._complete(sys2, user + "\n\nYour previous reply was not valid JSON. Reply with JSON only.",
                                 max_new_tokens)
            obj = parse_model(out, model)
        self.stats["gen_seconds"] += time.time() - t
        if obj is None:
            self.stats["json_fail"] += 1
        return obj


class CannedLLM(LLM):
    """Returns ``responder(system, user)``; default echoes a fixed abstention."""

    name = "canned"

    def __init__(self, responder: Callable[[str, str], str] | None = None):
        super().__init__()
        self.responder = responder or (lambda s, u: "INSUFFICIENT_CONTEXT")

    def _complete(self, system: str, user: str, max_new_tokens: int) -> str:
        return self.responder(system, user)


class OllamaLLM(LLM):
    def __init__(self, model: str = "qwen2.5:1.5b", host: str = "http://localhost:11434", timeout: int = 300):
        super().__init__()
        self.model, self.host, self.timeout = model, host, timeout
        self.name = f"ollama:{model}"

    def _post(self, payload: dict) -> str:
        import requests

        r = requests.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
        r.raise_for_status()
        return r.json()["message"]["content"]

    def _complete(self, system: str, user: str, max_new_tokens: int) -> str:
        return self._post({
            "model": self.model, "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": 0, "num_predict": max_new_tokens, "num_ctx": 4096},
        })

    def _complete_json(self, system: str, user: str, model: type[T], max_new_tokens: int) -> str | None:
        try:
            return self._post({
                "model": self.model, "stream": False, "format": model.model_json_schema(),
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "options": {"temperature": 0, "num_predict": max_new_tokens, "num_ctx": 4096},
            })
        except Exception:  # noqa: BLE001 - older Ollama without schema support: use the fallback
            return None


class HFLLM(LLM):
    """4-bit transformers model on a CUDA GPU (Colab/Kaggle T4)."""

    def __init__(self, model_id: str = DEFAULT_MODEL, four_bit: bool = True, use_outlines: bool = True):
        super().__init__()
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.name = f"hf:{model_id}"
        self.model_id = model_id
        self.tok = AutoTokenizer.from_pretrained(model_id)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kw = {"device_map": "auto", "torch_dtype": torch.float16}
        if four_bit:
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
        self.model.eval()
        self._outlines = None
        if use_outlines:
            try:
                import outlines

                self._outlines = outlines.from_transformers(self.model, self.tok)
            except Exception:  # noqa: BLE001 - outlines missing or incompatible: prompt+validate fallback
                self._outlines = None

    def _prompt(self, system: str, user: str) -> str:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def _complete(self, system: str, user: str, max_new_tokens: int) -> str:
        import torch

        enc = self.tok(self._prompt(system, user), return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id)
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    def generate_batch(self, pairs: list[tuple[str, str]], max_new_tokens: int = 512) -> list[str]:
        """Greedy batched generation with left padding (much faster than one-by-one on a T4)."""
        import torch

        t = time.time()
        self.tok.padding_side = "left"
        prompts = [self._prompt(s, u) for s, u in pairs]
        enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id)
        n = enc["input_ids"].shape[1]
        self.stats["calls"] += len(pairs)
        self.stats["gen_seconds"] += time.time() - t
        return [self.tok.decode(o[n:], skip_special_tokens=True) for o in out]

    def _complete_json(self, system: str, user: str, model: type[T], max_new_tokens: int) -> str | None:
        if self._outlines is None:
            return None
        try:
            r = self._outlines(self._prompt(system, user), model, max_new_tokens=max_new_tokens)
            return r if isinstance(r, str) else r.model_dump_json()
        except Exception:  # noqa: BLE001 - fall back to prompt+validate
            return None


def get_llm(spec: str | None = None) -> LLM:
    """``canned`` | ``ollama[:model]`` | ``hf[:model_id]``; default from $PKFINREG_LLM or canned."""
    spec = spec or os.environ.get("PKFINREG_LLM", "canned")
    kind, _, arg = spec.partition(":")
    if kind == "canned":
        return CannedLLM()
    if kind == "ollama":
        return OllamaLLM(arg or "qwen2.5:1.5b")
    if kind == "hf":
        return HFLLM(arg or DEFAULT_MODEL)
    raise ValueError(f"unknown LLM spec {spec!r}")
