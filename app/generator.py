"""Prompt building and local answer generation (runs on the device only).

Backends
  extractive   default; no model. Picks the sentences that best match the
               question from the retrieved chunks and cites them. Runs anywhere.
  ollama:<m>   a local model served by Ollama (e.g. ollama:llama3.2:3b, ollama:qwen2.5:3b)
  hf:<m>       a local Hugging Face model through transformers (e.g. hf:Qwen/Qwen2.5-0.5B-Instruct)
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

SENT = re.compile(r"(?<=[.!?])\s+")
WORD = re.compile(r"[a-z0-9]+")


@dataclass
class Source:
    n: int
    title: str
    text: str
    doc_id: int
    chunk_index: int
    scale: float = 1.0


def build_prompt(question: str, sources: list[Source]) -> str:
    ctx = "\n\n".join(f"[{s.n}] ({s.title}) {s.text}" for s in sources)
    return (
        "Answer the question using only the numbered sources below. Cite sources like [1]. "
        "If the sources do not contain the answer, say so.\n\n"
        f"Sources:\n{ctx}\n\nQuestion: {question}\nAnswer:"
    )


class Generator:
    name = "base"

    def answer(self, question: str, sources: list[Source]) -> str:
        raise NotImplementedError


class ExtractiveGenerator(Generator):
    name = "extractive"

    def __init__(self, max_sentences: int = 3):
        self.k = max_sentences

    def answer(self, question, sources):
        if not sources:
            return "No matching passages were found in your documents."
        q = set(WORD.findall(question.lower()))
        cands = []
        for s in sources:
            for sent in SENT.split(s.text):
                w = set(WORD.findall(sent.lower()))
                if not w:
                    continue
                score = len(q & w) / (np.sqrt(len(w)) + 1)
                cands.append((score, s.n, sent.strip()))
        cands.sort(key=lambda c: -c[0])
        picked = cands[: self.k]
        return " ".join(f"{sent} [{n}]" for _, n, sent in picked)


class OllamaGenerator(Generator):
    def __init__(self, model: str = "llama3.2:3b", url: str = "http://127.0.0.1:11434"):
        self.model, self.url, self.name = model, url, f"ollama:{model}"

    def answer(self, question, sources):
        import httpx

        r = httpx.post(f"{self.url}/api/generate", timeout=300,
                       json={"model": self.model, "prompt": build_prompt(question, sources), "stream": False})
        r.raise_for_status()
        return r.json()["response"].strip()


class HFGenerator(Generator):
    def __init__(self, model: str = "Qwen/Qwen2.5-0.5B-Instruct"):
        from transformers import pipeline

        self.name = f"hf:{model}"
        self.pipe = pipeline("text-generation", model=model, device_map="cpu")

    def answer(self, question, sources):
        msgs = [{"role": "user", "content": build_prompt(question, sources)}]
        out = self.pipe(msgs, max_new_tokens=256, do_sample=False)
        return out[0]["generated_text"][-1]["content"].strip()


def get_generator(spec: str = "extractive") -> Generator:
    if spec == "extractive":
        return ExtractiveGenerator()
    if spec.startswith("ollama:"):
        return OllamaGenerator(spec.split(":", 1)[1])
    if spec.startswith("hf:"):
        return HFGenerator(spec.split(":", 1)[1])
    raise ValueError(f"unknown generator {spec!r}")
