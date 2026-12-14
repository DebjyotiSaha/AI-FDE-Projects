"""Search over the 73 fault records (designed in notebook 06).

Two search methods over the same documents:
  * semantic - OpenAI embeddings + an exact FAISS index (cosine similarity);
  * keyword  - TF-IDF, needs no API; used as the baseline and as the fallback when the API is unavailable.

Every result carries its record_id so the agent can cite it. A search whose best match is weaker than the
calibrated threshold returns status "no_match" instead of a weak precedent.
"""
import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import MODEL_DIR, PROC, ROOT, load_reference

RAG_DIR = PROC / "rag"
EMBED_MODEL = "text-embedding-3-small"
KEYWORD_MIN_SCORE = 0.10        # TF-IDF cosine below this = no meaningful word overlap

SIGNAL_NAMES = {"y_heat_power": "heat power", "y_return_temp": "primary return temperature",
                "r_hc1_tracking_error": "heating-circuit setpoint tracking",
                "r_dhw_tracking_error": "hot-water setpoint tracking"}


# ---------------------------------------------------------------- documents
def document_text(row) -> str:
    """The text that gets embedded / keyword-indexed for one fault record."""
    return (f"Problem reported: {row.problem}. "
            f"Diagnosed cause: {row.cause}. "
            f"Action taken: {row.action} "
            f"Substation configuration: {row.configuration_type}.")


def build_documents() -> pd.DataFrame:
    """One row per fault record: searchable text + metadata (incl. what the notebook-05 detector saw)."""
    f = load_reference("faults")
    ct = load_reference("configuration_types")[["manufacturer", "substation_id", "configuration_type"]]
    d = f.merge(ct, on=["manufacturer", "substation_id"], how="left")
    docs = pd.DataFrame({
        "record_id": d.record_id,
        "manufacturer": d.manufacturer,
        "substation_id": d.substation_id,
        "report_date": d.report_date,
        "problem": d.problem_en,
        "cause": d.fault_label,
        "action": d.event_description_en.str.strip(),
        "configuration_type": d.configuration_type.fillna("unknown"),
        "monitoring_potential": d.monitoring_potential,
    })
    scores_path = MODEL_DIR / "case_scores.parquet"
    if scores_path.exists():                                   # written by notebook 05 (SAVE = True)
        s = pd.read_parquet(scores_path)
        s = s.loc[s.kind == "fault", ["case_id", "alarm", "top_signal", "score_max", "lead_time_h"]]
        s = s.rename(columns={"case_id": "record_id", "alarm": "detector_alarm",
                              "top_signal": "detector_top_signal", "score_max": "detector_score",
                              "lead_time_h": "detector_lead_time_h"})
        docs = docs.merge(s, on="record_id", how="left")
    docs["text"] = [document_text(r) for r in docs.itertuples()]
    return docs.reset_index(drop=True)


# ---------------------------------------------------------------- embeddings
def get_client():
    """OpenAI client using OPENAI_API_KEY from the environment or the project's .env file."""
    from dotenv import load_dotenv
    from openai import OpenAI
    load_dotenv(ROOT / ".env")
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError(f"OPENAI_API_KEY not found - put OPENAI_API_KEY=... in {ROOT / '.env'}")
    return OpenAI()


def normalise(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype="float32")
    return v / np.linalg.norm(v, axis=1, keepdims=True).clip(min=1e-12)


def embed_texts(texts, model: str = EMBED_MODEL, client=None, batch_size: int = 100) -> np.ndarray:
    """Unit-length embeddings, one row per text (inner product = cosine similarity)."""
    client = client or get_client()
    texts = [t.replace("\n", " ") for t in texts]
    out = []
    for i in range(0, len(texts), batch_size):
        resp = client.embeddings.create(model=model, input=texts[i:i + batch_size])
        out.extend(item.embedding for item in resp.data)
    return normalise(np.array(out))


# ---------------------------------------------------------------- indexes
class VectorIndex:
    """Exact cosine search with FAISS (IndexFlatIP on unit vectors). Exact is right for a few thousand rows."""

    def __init__(self, embeddings: np.ndarray | None = None, index=None):
        import faiss
        if index is None:
            index = faiss.IndexFlatIP(embeddings.shape[1])
            index.add(normalise(embeddings))
        self.index = index

    def search(self, query_emb: np.ndarray, k: int):
        scores, idx = self.index.search(normalise(query_emb), k)
        return scores, idx


class KeywordIndex:
    """TF-IDF over words and word pairs; scores are cosine similarities in [0, 1].

    max_df=0.9 drops template words that appear in almost every document ("problem reported", "action taken").
    """

    def __init__(self, texts):
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english", max_df=0.9)
        self.matrix = self.vec.fit_transform(texts)

    def search(self, queries, k: int):
        sims = (self.vec.transform(queries) @ self.matrix.T).toarray()
        idx = np.argsort(-sims, axis=1)[:, :k]
        return np.take_along_axis(sims, idx, axis=1), idx


# ---------------------------------------------------------------- the search the agent will call
RESULT_COLUMNS = ["record_id", "manufacturer", "substation_id", "report_date", "problem", "cause", "action",
                  "configuration_type", "detector_alarm", "detector_top_signal", "detector_lead_time_h"]


class FaultRecordSearch:
    def __init__(self, docs: pd.DataFrame, vector: "VectorIndex | None", config: dict, client=None):
        self.docs = docs.reset_index(drop=True)
        self.config = config
        self.client = client
        self.keyword = KeywordIndex(self.docs.text)
        self.vector = vector
        if vector is not None and vector.index.ntotal != len(self.docs):
            raise ValueError("index and documents are out of sync - rebuild the index")

    def _filter_mask(self, manufacturer=None, problem=None, substation_id=None, exclude=None):
        m = pd.Series(True, index=self.docs.index)
        if manufacturer is not None:
            m &= self.docs.manufacturer == manufacturer
        if problem is not None:
            m &= self.docs.problem == problem
        if substation_id is not None:
            m &= self.docs.substation_id == substation_id
        if exclude is not None:
            m &= ~self.docs.record_id.isin(np.atleast_1d(exclude))
        return m.to_numpy()

    def search(self, query: str, k: int = 3, method: str = "semantic", manufacturer=None, problem=None,
               substation_id=None, exclude=None) -> dict:
        """Top-k similar past fault records.

        Filters are applied after scoring every record (73 rows: scoring all of them is instant).
        Returns {"status": "ok" | "no_match" | "no_records", "method", "threshold", "results": [...]}.
        """
        n = len(self.docs)
        used = method
        if method == "semantic":
            try:
                q = embed_texts([query], model=self.config["embed_model"], client=self.client)
                scores, idx = self.vector.search(q, n)
                threshold = self.config["semantic_min_score"]
            except Exception as err:                       # API down / no key -> keyword fallback
                used, fallback_reason = "keyword", f"semantic search failed ({type(err).__name__}); used keyword"
        if used == "keyword":
            scores, idx = self.keyword.search([query], n)
            threshold = KEYWORD_MIN_SCORE
        scores, idx = scores[0], idx[0]

        allowed = self._filter_mask(manufacturer, problem, substation_id, exclude)
        keep = allowed[idx]
        scores, idx = scores[keep][:k], idx[keep][:k]
        out = {"query": query, "method": used, "threshold": round(float(threshold), 3), "results": []}
        if used != method:
            out["note"] = fallback_reason
        if len(idx) == 0:
            out["status"] = "no_records"                   # filters removed everything
            return out
        if scores[0] < threshold:
            out["status"] = "no_match"                     # nothing similar enough - say so, don't guess
            out["best_score"] = round(float(scores[0]), 3)
            return out
        out["status"] = "ok"
        for s, i in zip(scores, idx):
            if s < threshold:
                break
            rec = self.docs.loc[i, [c for c in RESULT_COLUMNS if c in self.docs]].to_dict()
            rec = {key: _plain(v) for key, v in rec.items()}
            rec["report_date"] = rec["report_date"][:10]
            rec["similarity"] = round(float(s), 3)
            out["results"].append(rec)
        return out


def _plain(v):
    """JSON-friendly value: NaN -> None, numpy/pandas scalars -> Python, timestamps -> ISO text."""
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return None
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    if isinstance(v, np.generic):
        return v.item()
    return v


# ---------------------------------------------------------------- save / load
def save_index(docs: pd.DataFrame, vector: VectorIndex, config: dict) -> None:
    """Writes fault_records.parquet, faults.faiss and rag_config.json to data/processed/rag/."""
    import faiss
    RAG_DIR.mkdir(parents=True, exist_ok=True)
    docs.to_parquet(RAG_DIR / "fault_records.parquet", index=False)
    faiss.write_index(vector.index, str(RAG_DIR / "faults.faiss"))
    config = {**config, "n_records": int(len(docs)), "dim": int(vector.index.d),
              "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (RAG_DIR / "rag_config.json").write_text(json.dumps(config, indent=2))


def load_search(client=None) -> FaultRecordSearch:
    """The saved search index (notebook 06, SAVE = True) - what the MCP tool will use."""
    cfg_path = RAG_DIR / "rag_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"{cfg_path} not found - run notebook 06 with SAVE = True")
    import faiss
    config = json.loads(cfg_path.read_text())
    docs = pd.read_parquet(RAG_DIR / "fault_records.parquet")
    vector = VectorIndex(index=faiss.read_index(str(RAG_DIR / "faults.faiss")))
    return FaultRecordSearch(docs, vector, config, client=client)
