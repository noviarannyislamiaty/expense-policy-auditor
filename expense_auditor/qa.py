"""Free-text Q&A over the policy document.

Default mode is fully offline and deterministic: the policy markdown is split into
sections and ranked with TF-IDF cosine similarity (scikit-learn). The answer is the
best-matching section quoted verbatim, with its heading, so finance staff can see the
exact policy text.

``LLMAdapter`` is an OPTIONAL, UNTESTED adapter for an OpenAI-compatible chat API. It is
never used by the tests or the demo and requires the caller to supply an API key.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .policy import DEFAULT_POLICY_DOC


# Small deterministic synonym map so everyday wording reaches the right policy section.
SYNONYMS = {
    "beer": "alcohol", "wine": "alcohol", "drink": "alcohol", "drinks": "alcohol", "bar": "alcohol",
    "cocktail": "alcohol", "dinner": "meal", "lunch": "meal", "breakfast": "meal", "food": "meal",
    "restaurant": "meal", "approve": "approval", "approves": "approval", "approver": "approval",
    "sign": "approval", "laptop": "approval", "purchase": "approval", "car": "mileage", "drive": "mileage",
    "driving": "mileage", "mile": "mileage", "miles": "mileage", "hotel": "hotel", "room": "hotel",
    "night": "hotel", "lodging": "hotel", "saturday": "weekend", "sunday": "weekend", "vacation": "leave",
    "holiday": "leave", "pto": "leave", "twice": "duplicate", "again": "duplicate", "split": "splitting",
    "client": "client", "customer": "client", "ticket": "entertainment", "tickets": "entertainment",
}
_STOPWORDS = {"a", "an", "the", "i", "my", "me", "is", "are", "do", "does", "can", "for", "of", "to", "in",
              "on", "at", "with", "what", "how", "much", "who", "need", "must", "be", "it", "and", "or",
              "if", "per", "any", "may", "by", "as", "this", "that", "not", "only", "all"}


def _stem(tok: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if tok.endswith(suf) and len(tok) - len(suf) >= 3:
            return tok[: -len(suf)]
    return tok


def analyze(text: str) -> list[str]:
    toks = re.findall(r"[a-z]+", text.lower())
    out = []
    for t in toks:
        if t in _STOPWORDS:
            continue
        out.append(_stem(t))
        if t in SYNONYMS:
            out.append(_stem(SYNONYMS[t]))
    return out


@dataclass
class Passage:
    heading: str
    text: str
    score: float = 0.0


def split_sections(markdown: str) -> list[Passage]:
    parts: list[Passage] = []
    heading, buf = "", []
    for line in markdown.splitlines():
        m = re.match(r"^#{2,6}\s+(.*)", line)
        if m:
            if buf and heading:
                parts.append(Passage(heading, " ".join(buf).strip()))
            heading, buf = m.group(1).strip(), []
        elif line.startswith("# "):
            continue
        elif line.strip():
            buf.append(line.strip())
    if buf and heading:
        parts.append(Passage(heading, " ".join(buf).strip()))
    return parts


class PolicyQA:
    def __init__(self, markdown: str | None = None, path: str | Path | None = None, min_score: float = 0.05):
        if markdown is None:
            markdown = Path(path or DEFAULT_POLICY_DOC).read_text(encoding="utf-8")
        self.passages = split_sections(markdown)
        if not self.passages:
            raise ValueError("policy document has no '## ' sections")
        self.min_score = min_score
        self.vec = TfidfVectorizer(analyzer=analyze, sublinear_tf=True)
        corpus = [f"{p.heading} {p.heading} {p.text}" for p in self.passages]
        self.matrix = self.vec.fit_transform(corpus)

    def search(self, question: str, k: int = 3) -> list[Passage]:
        if not question or not question.strip():
            return []
        q = self.vec.transform([question])
        sims = cosine_similarity(q, self.matrix).ravel()
        order = sorted(range(len(sims)), key=lambda i: (-sims[i], i))[:k]
        return [Passage(self.passages[i].heading, self.passages[i].text, float(sims[i])) for i in order]

    def answer(self, question: str) -> dict:
        hits = self.search(question, k=3)
        if not hits or hits[0].score < self.min_score:
            return dict(question=question, answer="No matching policy section found. Please contact Finance.",
                        section=None, score=0.0, mode="offline-tfidf", sources=[])
        top = hits[0]
        return dict(question=question, answer=top.text, section=top.heading, score=round(top.score, 4),
                    mode="offline-tfidf",
                    sources=[dict(section=h.heading, score=round(h.score, 4)) for h in hits if h.score > 0])


class LLMAdapter:  # pragma: no cover - UNTESTED: needs a real API key and network access
    """UNTESTED optional adapter. Sends the retrieved policy passages plus the question to an
    OpenAI-compatible /chat/completions endpoint. Not exercised by tests or the demo."""

    def __init__(self, qa: PolicyQA, api_key: str | None = None, base_url: str | None = None,
                 model: str = "gpt-4o-mini"):
        self.qa = qa
        self.api_key = api_key or os.environ.get("LLM_API_KEY")
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", "")).rstrip("/")
        self.model = model
        if not self.api_key or not self.base_url:
            raise RuntimeError("LLMAdapter needs LLM_API_KEY and LLM_BASE_URL; use PolicyQA for offline mode")

    def answer(self, question: str) -> dict:
        import httpx

        hits = self.qa.search(question, k=3)
        context = "\n\n".join(f"[{h.heading}] {h.text}" for h in hits)
        body = {"model": self.model, "temperature": 0,
                "messages": [{"role": "system", "content": "Answer only from the policy excerpts. Cite the section."},
                             {"role": "user", "content": f"Policy excerpts:\n{context}\n\nQuestion: {question}"}]}
        r = httpx.post(f"{self.base_url}/chat/completions", json=body,
                       headers={"Authorization": f"Bearer {self.api_key}"}, timeout=30)
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"]
        return dict(question=question, answer=text, mode="llm-untested",
                    sources=[dict(section=h.heading, score=round(h.score, 4)) for h in hits])
