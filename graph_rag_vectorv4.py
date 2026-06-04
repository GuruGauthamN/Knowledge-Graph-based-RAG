#!/usr/bin/env python3
"""
Enhanced GraphRAG v4 - GPT-5 compatible, entity-aware querying, and stable interactive loop.
"""
#updated on Date ------2026-02-04 13:33

import os, json, argparse
from typing import List, Dict, Any, Optional, Tuple
from openai import OpenAI
from neo4j import GraphDatabase
import numpy as np
import sys
import io

# Ensure UTF-8 I/O when stdout/stderr exist (PyInstaller windowed mode has None)
if sys.stdout is not None and getattr(sys.stdout, "buffer", None):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
if sys.stderr is not None and getattr(sys.stderr, "buffer", None):
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# ----------------------- Helper -----------------------

def cosine_sim(a, b):
    a, b = np.array(a, dtype=np.float32), np.array(b, dtype=np.float32)
    if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
        return 0.0
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

# ----------------------- Neo4j -----------------------

def fetch_candidate_chunks(driver, limit=1000):
    q = """
    MATCH (c:Chunk)
    WHERE c.embedding IS NOT NULL
    OPTIONAL MATCH (c)-[:MENTIONS]->(e:Entity)
    OPTIONAL MATCH (c)<-[:HAS_CHUNK]-(p:Page)
    RETURN c.id AS id, c.text AS text, c.embedding AS embedding, c.page AS page,
           collect(DISTINCT e.name) AS entities,
           labels(c) AS labels,
           p.doc AS doc_id
    LIMIT $limit
    """
    chunks = []
    with driver.session() as session:
        for rec in session.run(q, limit=limit):
            emb = rec["embedding"]
            if not emb:
                continue
            chunks.append({
                "id": rec["id"],
                "text": rec["text"] or "",
                "embedding": emb,
                "page": rec.get("page"),
                "entities": rec.get("entities") or [],
                "labels": rec.get("labels") or [],
                "doc_id": rec.get("doc_id"),
            })
    return chunks


def get_schema_info(driver) -> Dict[str, Any]:
    info = {"relationships": set(), "labels": set()}
    with driver.session() as session:
        for rec in session.run("CALL db.relationshipTypes()"):
            rel_type = rec.get("relationshipType")
            if rel_type:
                info["relationships"].add(rel_type)
        for rec in session.run("CALL db.labels()"):
            label = rec.get("label")
            if label:
                info["labels"].add(label)
    return info

def fetch_doc_fingerprints(driver) -> Dict[str, Dict[str, str]]:
    q = "MATCH (d:Document) RETURN d.id AS id, d.hash AS hash, d.title AS title, d.source AS source"
    out: Dict[str, Dict[str, str]] = {}
    with driver.session() as session:
        for rec in session.run(q):
            doc_id = rec.get("id")
            if not doc_id:
                continue
            out[doc_id] = {
                "hash": rec.get("hash") or "",
                "title": rec.get("title") or "",
                "source": rec.get("source") or "",
            }
    return out

def fetch_complements(driver, doc_id: str) -> List[str]:
    q = "MATCH (d:Document {id:$id})-[:COMPLEMENTS]->(c:Document) RETURN c.id AS id"
    ids: List[str] = []
    with driver.session() as session:
        for rec in session.run(q, id=doc_id):
            if rec.get("id"):
                ids.append(rec.get("id"))
    return ids


RELATED_ASSETS_QUERY = """
MATCH (c:Chunk)
WHERE c.id IN $ids
WITH collect(c) AS chunks
UNWIND chunks AS chunk
MATCH (chunk)<-[:HAS_CHUNK]-(p:Page)
OPTIONAL MATCH (p)-[:HAS_TABLE]->(t:Table)
OPTIONAL MATCH (p)-[:HAS_FIGURE]->(f:Figure)
RETURN p.page AS page,
       collect(DISTINCT {id: t.id, props: properties(t)}) AS tables,
       collect(DISTINCT {id: f.id, props: properties(f)}) AS figures
"""


def fetch_related_assets(driver, top_chunks: List[Dict[str, Any]], schema_info: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    if not top_chunks:
        return {"tables": [], "figures": []}

    related = {"tables": [], "figures": []}
    ids = [c["id"] for c in top_chunks]
    with driver.session() as session:
        for rec in session.run(RELATED_ASSETS_QUERY, ids=ids):
            for t in rec["tables"]:
                if not t["id"]:
                    continue
                entry = {"id": t["id"], "page": rec["page"]}
                entry.update(t["props"] or {})
                related["tables"].append(entry)
            for f in rec["figures"]:
                if not f["id"]:
                    continue
                entry = {"id": f["id"], "page": rec["page"]}
                entry.update(f["props"] or {})
                related["figures"].append(entry)
    return related

# ----------------------- OpenAI -----------------------

def get_query_embedding(key, model, query):
    client = OpenAI(api_key=key)
    resp = client.embeddings.create(model=model, input=query)
    return resp.data[0].embedding


def _build_chat_params(model, system_prompt, user_prompt):
    # Defensive: ensure message content is always a string to avoid Null content errors
    system_prompt = "" if system_prompt is None else str(system_prompt)
    user_prompt = "" if user_prompt is None else str(user_prompt)

    params = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
    }

    if any(m in model for m in ["gpt-5", "gpt-4.1", "gpt-4.2"]):
        params["max_completion_tokens"] = 8000
    else:
        params["max_tokens"] = 8000
    return params


def ask_openai_chat(key, model, system_prompt, user_prompt):
    client = OpenAI(api_key=key)
    params = _build_chat_params(model, system_prompt, user_prompt)

    try:
        resp = client.chat.completions.create(**params)
        message = resp.choices[0].message
        content = getattr(message, "content", "") or ""
        if not content.strip():
            return "[No answer returned - possibly context too large or request truncated.]"
        return content.strip()
    except Exception as e:
        return f"[Error generating answer: {e}]"


# ----------------------- Prompt -----------------------

def build_context_prompt(question, top_chunks, related_assets, allow_external: bool = False):
    lines = []
    for i, c in enumerate(top_chunks, 1):
        snippet = c["text"].strip().replace("\n", " ")
        entities = ", ".join(c.get("entities", []))
        if len(snippet) > 1200:
            snippet = snippet[:1200] + " ..."
        doc_tag = c.get("doc_id") or ""
        lines.append(f"[chunk {i} | id={c['id']} | doc={doc_tag} | entities={entities}] {snippet}")

    for t in related_assets.get("tables", []):
        lines.append(f"[table id={t['id']} | page={t.get('page')}] CSV path: {t.get('csv', '')}")

    for f in related_assets.get("figures", []):
        txt = (f.get("ocr_text") or "").strip().replace("\n", " ")
        if txt:
            lines.append(f"[figure id={f['id']} | page={f.get('page')}] {txt[:500]}")
        else:
            lines.append(f"[figure id={f['id']} | page={f.get('page')}] (image path: {f.get('path')})")

    context = "\n\n".join(lines)
    if allow_external:
        guidelines = (
            "Use the CONTEXT first. If the context is insufficient, you may add concise, relevant details "
            "from your own knowledge. Do not split the response into sections-produce one integrated answer."
        )
    else:
        guidelines = (
            "Use only the CONTEXT below. If you cannot confidently answer from it, say: "
            "\"I couldn't find that in the provided context.\""
        )

    return f"""
You are a technical assistant specializing in semiconductor memory standards.
{guidelines}

CONTEXT:
{context}

QUESTION:
{question}


"""
#Provide:
#A concise technical answer (3-6 sentences).
#Reference which page(s) for text, table(s), or figure(s) were used.

# ---------------------- Engine ----------------------

class GraphRAGEngine:
    def __init__(self, *, neo4j_uri: str, neo4j_user: str, neo4j_pw: str,
                 openai_key: str, embed_model: str, chat_model: str,
                 limit: int = 3000, top_k: int = 6):
        if not openai_key:
            raise RuntimeError("Missing OpenAI API key")
        self.openai_key = openai_key
        self.embed_model = embed_model
        self.chat_model = chat_model
        self.top_k = top_k
        self.limit = limit
        self.driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_pw))
        self.schema_info: Dict[str, Any] = {}
        self.clean_chunks: List[Dict[str, Any]] = []
        self.cand_embs: Optional[np.ndarray] = None
        self.doc_fingerprints: Dict[str, Dict[str, str]] = {}
        self.doc_index: Dict[str, List[int]] = {}
        self.cache_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "embeddings_cache.npz")
        self._load_context()

    def _load_context(self, force_refresh: bool = False):
        if not force_refresh and os.path.exists(self.cache_path):
            try:
                data = np.load(self.cache_path, allow_pickle=True)
                self.cand_embs = data["embeddings"]
                self.clean_chunks = data["chunks"].tolist()
                schema_json = data["schema"].item()
                self.schema_info = {
                    "relationships": set(schema_json.get("relationships", [])),
                    "labels": set(schema_json.get("labels", [])),
                }
                cached_docs = data.get("docs")
                if cached_docs is not None:
                    self.doc_fingerprints = cached_docs.item()
                    self._build_doc_index()
                return
            except Exception:
                pass

        chunks = fetch_candidate_chunks(self.driver, limit=self.limit)
        if not chunks:
            raise RuntimeError("No chunks found in Neo4j.")
        clean_embs, clean_chunks = [], []
        for c in chunks:
            emb = c["embedding"]
            if isinstance(emb, str):
                try:
                    emb = json.loads(emb)
                except json.JSONDecodeError:
                    continue
            arr = np.array(emb, dtype=np.float32)
            if arr.size < 100:
                continue
            text = (c["text"] or "")
            if len(text) > 1200:
                text = text[:1200] + " ..."
            clean_embs.append(arr)
            clean_chunks.append({**c, "text": text})
        if not clean_embs:
            raise RuntimeError("No valid embeddings available.")
        cand_embs = np.vstack(clean_embs)
        cand_embs /= np.maximum(np.linalg.norm(cand_embs, axis=1, keepdims=True), 1e-8)
        schema_info = get_schema_info(self.driver)
        self.doc_fingerprints = fetch_doc_fingerprints(self.driver)
        self.cand_embs = cand_embs
        self.clean_chunks = clean_chunks
        self.schema_info = schema_info
        try:
            np.savez_compressed(
                self.cache_path,
                embeddings=self.cand_embs,
                chunks=np.array(self.clean_chunks, dtype=object),
                schema={"relationships": list(schema_info["relationships"]), "labels": list(schema_info["labels"])},
                docs=self.doc_fingerprints,
            )
        except Exception:
            pass
        self._build_doc_index()

    def _build_doc_index(self):
        self.doc_index = {}
        for idx, ch in enumerate(self.clean_chunks):
            doc_id = ch.get("doc_id") or ""
            if not doc_id:
                continue
            self.doc_index.setdefault(doc_id, []).append(idx)

    def _filter_indices_for_query(self, question: str) -> List[int]:
        """
        Scope candidates by explicit intent: if the question contains a known label token (e.g., HBM4/HBM3/PMIC),
        only use chunks carrying that label. Otherwise, use all chunks.
        """
        q_lower = question.lower()

        # configurable known labels (comma-separated, defaults to common ones)
        env_labels = os.getenv("GRAPH_TAG_LABELS", "HBM4,HBM3,PMIC")
        known_labels = {lbl.strip() for lbl in env_labels.split(",") if lbl.strip()}

        # also include any graph labels that look like user-defined tags (exclude core labels)
        core_labels = {"Chunk", "Page", "Figure", "Table", "Document", "Entity", "Relation"}
        for lbl in self.schema_info.get("labels", []):
            if lbl in core_labels:
                continue
            known_labels.add(lbl)

        target_label = None
        for lbl in known_labels:
            if not lbl:
                continue
            if lbl.lower() in q_lower:
                target_label = lbl
                break

        if not target_label:
            return list(range(len(self.clean_chunks)))

        indices = []
        for idx, ch in enumerate(self.clean_chunks):
            labels = set(ch.get("labels") or [])
            if target_label in labels:
                indices.append(idx)

        # If nothing matched the strict scope, return empty list so caller can fallback to all.
        return indices

    def _keyword_boost_indices(self, question: str, candidates: List[int]) -> List[int]:
        """If keywords appear, prioritize chunks whose text contains them."""
        q_lower = question.lower()
        key_terms = ["prefetch", "pseudo", "channel", "hbm4"]
        if not any(k in q_lower for k in key_terms):
            return candidates
        prioritized, rest = [], []
        for idx in candidates:
            text = (self.clean_chunks[idx].get("text") or "").lower()
            if any(k in text for k in key_terms):
                prioritized.append(idx)
            else:
                rest.append(idx)
        return prioritized + rest

    def _infer_target_doc(self, question: str) -> Tuple[str, str]:
        """Infer a target document id from question. Returns (doc_id, cleaned_question)."""
        q = question.strip()
        q_lower = q.lower()
        if q_lower.startswith("doc:"):
            parts = q.split(None, 1)
            doc_id = parts[0][4:]
            rest = parts[1] if len(parts) > 1 else ""
            return doc_id, rest.strip()

        best_id = ""
        best_len = 0
        for doc_id, meta in self.doc_fingerprints.items():
            for cand in [meta.get("title", ""), meta.get("source", "")]:
                if not cand:
                    continue
                cand_lower = cand.lower()
                if cand_lower in q_lower and len(cand_lower) > best_len:
                    best_id = doc_id
                    best_len = len(cand_lower)
        return best_id, q

    def _get_doc_candidates(self, doc_id: str) -> List[int]:
        if not doc_id:
            return []
        return self.doc_index.get(doc_id, [])

    def prepare_prompt(self, question: str, allow_external: bool = False) -> Tuple[str, Dict[str, Any]]:
        q = question.strip()
        target_doc, q = self._infer_target_doc(q)
        qv = np.array(get_query_embedding(self.openai_key, self.embed_model, q), dtype=np.float32)
        qv /= max(np.linalg.norm(qv), 1e-8)
        sims = (self.cand_embs @ qv).astype(float)

        candidate_indices = self._get_doc_candidates(target_doc) if target_doc else []
        if candidate_indices:
            candidate_indices = self._keyword_boost_indices(q, candidate_indices)
        if not candidate_indices:
            candidate_indices = self._filter_indices_for_query(q)
            if candidate_indices:
                candidate_indices = self._keyword_boost_indices(q, candidate_indices)
        if not candidate_indices:
            candidate_indices = list(range(len(self.clean_chunks)))

        filtered_pairs = [(i, sims[i]) for i in candidate_indices]
        filtered_pairs.sort(key=lambda x: -x[1])
        topk_idx = [i for i, _ in filtered_pairs[:self.top_k]]
        top_chunks = [self.clean_chunks[i] | {"score": float(sims[i])} for i in topk_idx]

        min_score = float(os.getenv("RAG_MIN_SCORE", "0.2"))
        min_top = int(os.getenv("RAG_MIN_TOPK", "3"))
        if target_doc and (len(top_chunks) < min_top or (top_chunks and top_chunks[0]["score"] < min_score)):
            comp_docs = fetch_complements(self.driver, target_doc)
            comp_indices = []
            for doc_id in comp_docs:
                comp_indices.extend(self._get_doc_candidates(doc_id))
            if comp_indices:
                comp_pairs = [(i, sims[i]) for i in comp_indices]
                comp_pairs.sort(key=lambda x: -x[1])
                comp_top = [self.clean_chunks[i] | {"score": float(sims[i])} for i, _ in comp_pairs[:self.top_k]]
                top_chunks = top_chunks + comp_top
                top_chunks = sorted(top_chunks, key=lambda c: -c["score"])[:self.top_k]

        related = fetch_related_assets(self.driver, top_chunks, self.schema_info)
        prompt = build_context_prompt(q, top_chunks, related, allow_external=allow_external)
        meta = {
            "target_doc": target_doc,
            "top_score": top_chunks[0]["score"] if top_chunks else 0.0,
            "top_chunks": top_chunks,
        }
        return prompt, meta

    def answer(self, question: str, mode: str = "retrieval") -> str:
        if not question.strip():
            return "Please enter a question."
        mode = (mode or "retrieval").lower()
        if mode not in ("retrieval", "hybrid", "auto"):
            mode = "retrieval"
        allow_external = mode == "hybrid"
        prompt, meta = self.prepare_prompt(question, allow_external=allow_external)
        if mode == "auto":
            min_score = float(os.getenv("RAG_MIN_SCORE", "0.2"))
            if meta.get("top_score", 0.0) < min_score:
                allow_external = True
                prompt, meta = self.prepare_prompt(question, allow_external=True)
        if allow_external:
            system_prompt = (
                "You are a factual assistant. Blend retrieved context with your own knowledge when needed, "
                "but keep answers concise and directly responsive. Do not add meta-notes or disclaimers."
            )
        else:
            system_prompt = (
                "You are a factual assistant using only the retrieved context. "
                "Do not add external knowledge beyond the provided context."
            )

        answer = ask_openai_chat(
            self.openai_key,
            self.chat_model,
            system_prompt,
            prompt,
        )
        return answer.strip()

    def close(self):
        if self.driver is not None:
            self.driver.close()
            self.driver = None


# ---------------------- Main -----------------------

def main(args):
    engine = GraphRAGEngine(
        neo4j_uri=args.neo4j_uri,
        neo4j_user=args.neo4j_user,
        neo4j_pw=args.neo4j_pw,
        openai_key=args.openai_key or os.environ.get("OPENAI_KEY", "") or os.environ.get("OPENAI_API_KEY", ""),
        embed_model=args.openai_embedding_model,
        chat_model=args.openai_model,
        limit=args.limit,
        top_k=args.top_k,
    )

    try:
        if __name__ == "__main__":
            print("\nChat ready. Type 'exit' to quit.\n")
        while True:
            try:
                q = input().strip()
                if q.lower() in ("exit", "quit"):
                    if __name__ == "__main__":
                        print("Session closed.")
                    break
                if not q:
                    continue
            except (EOFError, KeyboardInterrupt):
                if __name__ == "__main__":
                    print("\nSession ended manually.")
                break

            answer = engine.answer(q)
            print("\nAssistant:\n")
            print(answer)
    finally:
        engine.close()
        if __name__ == "__main__":
            print("Goodbye.")


# ----------------------- CLI -----------------------

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--neo4j-uri", required=True)
    p.add_argument("--neo4j-user", required=True)
    p.add_argument("--neo4j-pw", required=True)
    p.add_argument("--openai-key", dest="openai_key", default=None)
    p.add_argument("--openai-embedding-model", default="text-embedding-3-large")
    p.add_argument("--openai-model", default="gpt-5")
    p.add_argument("--top-k", type=int, default=12)
    p.add_argument("--limit", type=int, default=20000)
    p.add_argument("--show-full-chunks", action="store_true",
                   help="If set, prints full text for retrieved chunks instead of trimming to 400 chars.")
    main(p.parse_args())
