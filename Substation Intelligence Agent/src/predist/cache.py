"""Question-level answer cache: exact match first, then semantic match (designed in notebook 08).

Reusing a stored answer skips every LLM call for that question. The danger of a semantic cache is a confident
wrong answer: "Is M1-21 OK?" and "Is M1-22 OK?" are almost the same sentence but need different answers.
So a semantic hit needs BOTH:

  1. the same "entity signature" - substation names, record ids, numbers, dates, months and problem types
     extracted from the question must match exactly; and
  2. cosine similarity >= threshold (default 0.95) between the question embeddings.

Only answers that passed the grounding check are stored. The cache is tied to a data version: if the detector or
the search index is rebuilt, old answers are dropped.
"""
import json
import re
import time
from pathlib import Path

import numpy as np

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
          "october", "november", "december"]
PROBLEM_TERMS = {
    "no heat": ["no heat", "no heating", "radiator", "heating failed", "heating stopped", "heating not working"],
    "not enough heat": ["not enough heat", "not warm enough", "too cold", "chilly"],
    "hot water": ["hot water", "dhw", "warm water", "shower", "tap water"],
    "leakage": ["leak", "dripping", "puddle", "losing water"],
    "noise": ["noise", "noisy", "knocking", "whistling", "sound"],
    "pressure": ["pressure"],
    "meter": ["meter"],
}


def normalise(question: str) -> str:
    q = question.lower().strip()
    q = re.sub(r"\s+", " ", q)
    return q.strip(" ?!.")


def entity_signature(question: str) -> tuple:
    """Everything that must be identical for two questions to share an answer."""
    q = normalise(question)
    ents = set()
    for m, s in re.findall(r"\bm\s?([12])\s?[-_ ]\s?(\d+)\b", q):
        ents.add(f"station:M{m}-{s}")
    q_wo = re.sub(r"\bm\s?[12]\s?[-_ ]\s?\d+\b", " ", q)
    ents.update(f"record:{r}" for r in re.findall(r"\bm[12]_e\d+\b", q_wo))
    q_wo = re.sub(r"\bm[12]_e\d+\b", " ", q_wo)
    ents.update(f"num:{n}" for n in re.findall(r"\d+(?:[.,]\d+)?", q_wo))   # ids, dates, years, day counts
    ents.update(f"month:{m}" for m in MONTHS if re.search(rf"\b{m[:3]}[a-z]*\b", q))
    for label, terms in PROBLEM_TERMS.items():
        if any(t in q for t in terms):
            ents.add(f"problem:{label}")
    return tuple(sorted(ents))                     # other wording differences are left to the similarity check


class AnswerCache:
    def __init__(self, embed=None, threshold: float = 0.95, data_version: str = "", max_entries: int = 500):
        """embed: function(list[str]) -> unit-length vectors. None = exact matching only."""
        self.embed = embed
        self.threshold = threshold
        self.data_version = data_version
        self.max_entries = max_entries
        self.entries: list[dict] = []
        self.stats = {"exact_hits": 0, "semantic_hits": 0, "misses": 0, "rejected_by_entities": 0}

    def lookup(self, question: str) -> dict | None:
        """Returns {"entry", "kind": "exact"|"semantic", "similarity", "embedding_tokens"} or None."""
        key, sig = normalise(question), entity_signature(question)
        for e in self.entries:
            if e["key"] == key:
                self.stats["exact_hits"] += 1
                return {"entry": e, "kind": "exact", "similarity": 1.0, "embedding_tokens": 0}
        if self.embed is None or not self.entries:
            self.stats["misses"] += 1
            return None
        q_vec = np.asarray(self.embed([question]))[0]
        self._last_vec = (key, q_vec)
        tokens = max(1, len(question) // 4)
        best, best_sim, best_any = None, -1.0, -1.0
        for e in self.entries:
            sim = float(np.dot(q_vec, e["vec"]))
            best_any = max(best_any, sim)
            if tuple(e["sig"]) == sig and sim > best_sim:
                best, best_sim = e, sim
        if best is not None and best_sim >= self.threshold:
            self.stats["semantic_hits"] += 1
            return {"entry": best, "kind": "semantic", "similarity": round(best_sim, 4), "embedding_tokens": tokens}
        if best_any >= self.threshold:
            self.stats["rejected_by_entities"] += 1        # similar wording, different substation/date/problem
        self.stats["misses"] += 1
        return {"entry": None, "kind": None, "similarity": round(max(best_sim, best_any), 4), "embedding_tokens": tokens}

    def put(self, question: str, payload: dict):
        key = normalise(question)
        vec = None
        if self.embed is not None:
            last = getattr(self, "_last_vec", None)
            vec = last[1] if last and last[0] == key else np.asarray(self.embed([question]))[0]
        self.entries = [e for e in self.entries if e["key"] != key]
        self.entries.append({"key": key, "question": question, "sig": list(entity_signature(question)),
                             "vec": vec, "created": time.strftime("%Y-%m-%d %H:%M"), "payload": payload})
        if len(self.entries) > self.max_entries:
            self.entries.pop(0)

    def clear(self):
        self.entries.clear()

    # -------------------------------------------------- persistence (optional)
    def save(self, path: Path):
        data = {"data_version": self.data_version, "threshold": self.threshold,
                "entries": [{**e, "vec": None if e["vec"] is None else np.asarray(e["vec"]).round(6).tolist()}
                            for e in self.entries]}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(data, default=str))

    def load(self, path: Path) -> int:
        """Load saved entries if they were made with the same data version. Returns the number loaded."""
        path = Path(path)
        if not path.exists():
            return 0
        data = json.loads(path.read_text())
        if data.get("data_version") != self.data_version:
            return 0                                       # detector / index changed -> old answers may be stale
        self.entries = [{**e, "vec": None if e["vec"] is None else np.asarray(e["vec"], dtype="float32")}
                        for e in data["entries"]]
        return len(self.entries)
