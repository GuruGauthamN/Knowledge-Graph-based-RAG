#!/usr/bin/env python3
"""
kg_creation_enhanced.py

Full GraphRAG KG builder:
 - extract text, figures, tables from a PDF
 - chunk text with overlap
 - spaCy entity extraction
 - LLM-based relation extraction (structured S-P-O) using GPT-5 (optional)
 - generate embeddings (OpenAI) with simple rate-limiting
 - ingest Document/Page/Chunk/Table/Figure/Entity/Relation nodes + relationships into Neo4j
 - save backups locally

Usage (PowerShell-friendly):
python kg_creation_enhanced.py `
  --pdf "pdf path" `
  --out "output path" `
  --neo4j-uri "neo4j instance uri" `
  --neo4j-user "neo4j id" `
  --neo4j-pw "neo4j password" `
  --openai-key "openai api key" `
  --embedding-model "text-embedding-3-large" `
  --llm-model "gpt-5" `
  --rate 400

Requirements:
 pip install pdfplumber pymupdf camelot-py[cv] pytesseract Pillow lxml pandas spacy neo4j openai tqdm
 python -m spacy download en_core_web_sm
"""
import os
import sys
import time
import uuid
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any, Tuple

# PDF / image / OCR
import pdfplumber
import fitz  # pymupdf
import camelot
from PIL import Image
import pytesseract
import pandas as pd

# NLP
import spacy

# OpenAI
from openai import OpenAI

# Neo4j
from neo4j import GraphDatabase

# Utilities
from tqdm import tqdm

# ----------------- Defaults -----------------
DEFAULT_CHUNK_CHARS = 500
DEFAULT_CHUNK_OVERLAP = 90
DEFAULT_EMBED_BATCH = 32
DEFAULT_RATE_PER_MIN = 400  # requests/min
# --------------------------------------------

# ----------------- Helpers -------------------
def save_json(path: Path, obj: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)

def load_json(path: Path):
    with open(path, "r", encoding="utf8") as f:
        return json.load(f)

def save_bytes(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)

def chunk_text(text: str, chunk_size_chars: int, overlap_chars: int) -> List[Dict[str, Any]]:
    chunks = []
    if not text:
        return []
    step = max(1, chunk_size_chars - overlap_chars)
    i = 0
    n = len(text)
    while i < n:
        start = i
        end = min(i + chunk_size_chars, n)
        cid = f"chunk_{uuid.uuid4().hex[:8]}"
        chunks.append({"id": cid, "start": start, "end": end, "text": text[start:end]})
        i += step
    return chunks

# ----------------- Extraction ----------------
def extract_pdf_assets(pdf_path: str, out_dir: str) -> Dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"meta": {}, "pages": [], "figures": [], "tables": [], "source": os.path.basename(pdf_path)}

    print(f"Opening PDF: {pdf_path}")
    with pdfplumber.open(pdf_path) as pdf:
        n_pages = len(pdf.pages)
        manifest["meta"]["num_pages"] = n_pages
        for i, page in enumerate(tqdm(pdf.pages, desc="Extract pages")):
            page_num = i + 1
            text = page.extract_text() or ""
            # fallback OCR if little text
            if len(text.strip()) < 50:
                try:
                    pil = page.to_image(resolution=300).original
                    ocr_text = pytesseract.image_to_string(pil)
                    text = (text + "\n" + ocr_text).strip()
                except Exception:
                    pass
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            captions = [ln for ln in lines if ln.lower().startswith(("figure", "fig.", "table"))]
            # heuristically attempt to pick a short heading from first lines
            section = None
            for ln in lines[:8]:
                if ln and (ln[0].isdigit() or len(ln.split()) < 8):
                    section = ln
                    break
            manifest["pages"].append({"page_num": page_num, "text": text, "captions": captions, "section": section})

    # Figures via fitz
    doc = fitz.open(pdf_path)
    for i in range(len(doc)):
        page = doc[i]
        image_list = page.get_images(full=True)
        for img_index, img in enumerate(image_list):
            xref = img[0]
            base_image = doc.extract_image(xref)
            image_bytes = base_image["image"]
            ext = base_image.get("ext", "png")
            fid = f"fig_{i+1}_{img_index}_{uuid.uuid4().hex[:8]}"
            path = out / "figures" / f"{fid}.{ext}"
            save_bytes(path, image_bytes)
            manifest["figures"].append({"id": fid, "page": i+1, "path": str(path), "ext": ext, "ocr_text": None})

    # Tables via camelot (may fail on scanned PDFs)
    try:
        pages = "1-{}".format(manifest["meta"]["num_pages"])
        tables = camelot.read_pdf(pdf_path, pages=pages)
        for t_i, table in enumerate(tables):
            tid = f"table_{t_i}_{uuid.uuid4().hex[:6]}"
            csv_path = out / "tables" / f"{tid}.csv"
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            table.df.to_csv(csv_path, index=False)
            manifest["tables"].append({"id": tid, "page": int(table.page), "csv": str(csv_path), "nrows": table.df.shape[0], "ncols": table.df.shape[1]})
    except Exception as e:
        print("Camelot table extraction failed or found no tables:", e)

    # OCR figures (try to populate ocr_text)
    for fig in manifest.get("figures", []):
        try:
            txt = pytesseract.image_to_string(Image.open(fig["path"]))
            fig["ocr_text"] = txt.strip()
        except Exception:
            fig["ocr_text"] = None

    save_json(out / "manifest.json", manifest)
    print(f"Wrote manifest -> {out / 'manifest.json'}")
    return manifest

# ----------------- NLP: spaCy NER ----------------
NLP = None
def init_spacy(model_name="en_core_web_sm"):
    global NLP
    if NLP is None:
        NLP = spacy.load(model_name)  # includes tagger, parser, ner by default
    return NLP

def extract_entities_spacy(text: str) -> List[Tuple[str, str]]:
    if not text:
        return []
    nlp = init_spacy()
    doc = nlp(text)
    return [(ent.text.strip(), ent.label_) for ent in doc.ents]

# ----------------- OpenAI helpers ----------------
class OpenAIClient:
    def __init__(self, api_key: str):
        self.client = OpenAI(api_key=api_key)

    def embed_batch(self, model: str, texts: List[str]) -> List[List[float]]:
        # OpenAI supports batch embedding with list input; respect rate by sleeping per batch
        if not texts:
            return []
        resp = self.client.embeddings.create(model=model, input=texts)
        return [d.embedding for d in resp.data]

    def extract_relations(self, model: str, paragraph: str, max_tokens: int = 512) -> List[Dict[str, str]]:
        """
        Ask an LLM (GPT-5 recommended) to extract structured relations from a paragraph.
        Returns list of {"subject":..., "predicate":..., "object":...}
        """
        # Construct a deterministic prompt for structured JSON output
        system = (
            "You are an information extraction assistant. "
            "Given a short technical paragraph, return a JSON array of "
            "subject-predicate-object relations mentioned explicitly in the text. "
            "Each item must be an object with keys: subject, predicate, object. "
            "If there are no relations, return an empty array []. "
            "Be conservative: only include relations that the paragraph explicitly states."
        )
        user = (
            "Paragraph:\n\"\"\"\n" + paragraph.strip() + "\n\"\"\"\n\n"
            "Return the relations as a JSON array. Example:\n"
            '[{"subject":"HBM3","predicate":"has pseudo channel","object":"2 PCs per channel"}]\n'
            "Do not add extra explanation—only output valid JSON."
        )

        # For GPT-5 we must use max_completion_tokens and avoid temperature param
        params = {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        # choose parameter name depending on model string
        if any(m in model for m in ["gpt-5", "gpt-4.1", "gpt-4.2"]):
            params["max_completion_tokens"] = max_tokens
        else:
            params["max_tokens"] = max_tokens
            params["temperature"] = 0.0

        resp = self.client.chat.completions.create(**params)
        text = resp.choices[0].message.content.strip()
        # try to parse JSON from response (tolerant)
        try:
            # find first JSON substring
            jstart = text.find("[")
            jend = text.rfind("]") + 1
            if jstart != -1 and jend != -1:
                jtxt = text[jstart:jend]
                data = json.loads(jtxt)
                if isinstance(data, list):
                    cleaned = []
                    for item in data:
                        s = str(item.get("subject","")).strip()
                        p = str(item.get("predicate","")).strip()
                        o = str(item.get("object","")).strip()
                        if s and p and o:
                            cleaned.append({"subject": s, "predicate": p, "object": o})
                    return cleaned
        except Exception:
            pass
        # fallback: return empty
        return []

# ----------------- KG ingestion ----------------
def connect_neo4j(uri: str, user: str, pw: str):
    driver = GraphDatabase.driver(uri, auth=(user, pw), max_connection_lifetime=1000)
    return driver

def create_indexes(driver):
    with driver.session() as s:
        # modern Cypher index syntax; id-based indexes on nodes we create
        s.run("CREATE INDEX IF NOT EXISTS FOR (d:Document) ON (d.id)")
        s.run("CREATE INDEX IF NOT EXISTS FOR (c:Chunk) ON (c.id)")
        s.run("CREATE INDEX IF NOT EXISTS FOR (e:Entity) ON (e.name)")
        s.run("CREATE INDEX IF NOT EXISTS FOR (t:Table) ON (t.id)")
        s.run("CREATE INDEX IF NOT EXISTS FOR (f:Figure) ON (f.id)")

def ingest_graph(driver, manifest: Dict[str,Any], chunks: List[Dict[str,Any]],
                 embeddings: Dict[str, List[float]], entities_map: Dict[str,List[Tuple[str,str]]],
                 relations_map: Dict[str, List[Dict[str,str]]], document_title: str=None):
    doc_id = f"doc_{uuid.uuid4().hex[:8]}"
    with driver.session() as s:
        s.run("MERGE (d:Document {id:$id}) SET d.title=$title, d.num_pages=$num", id=doc_id, title=document_title or manifest.get("source"), num=manifest["meta"].get("num_pages"))
        # pages
        for p in manifest.get("pages", []):
            s.run("MERGE (p:Page {doc:$doc, num:$num}) SET p.text=$text", doc=doc_id, num=p["page_num"], text=p.get("text",""))
        # figures
        for fig in manifest.get("figures", []):
            s.run("MERGE (f:Figure {id:$id}) SET f.path=$path, f.page=$page, f.ext=$ext, f.ocr_text=$ocr", id=fig["id"], path=fig["path"], page=fig["page"], ext=fig.get("ext"), ocr=fig.get("ocr_text"))
            s.run("MATCH (p:Page {doc:$doc, num:$page}), (f:Figure {id:$id}) MERGE (p)-[:HAS_FIGURE]->(f)", doc=doc_id, page=fig["page"], id=fig["id"])
        # tables
        for t in manifest.get("tables", []):
            sample = None
            try:
                df = pd.read_csv(t["csv"])
                sample = df.head(5).to_dict(orient="records")
            except Exception:
                sample = None
            s.run("MERGE (t:Table {id:$id}) SET t.page=$page, t.nrows=$nrows, t.ncols=$ncols, t.sample=$sample, t.csv=$csv", id=t["id"], page=t["page"], nrows=t.get("nrows"), ncols=t.get("ncols"), sample=json.dumps(sample) if sample else None, csv=t.get("csv"))
            s.run("MATCH (p:Page {doc:$doc, num:$page}), (t:Table {id:$id}) MERGE (p)-[:HAS_TABLE]->(t)", doc=doc_id, page=t["page"], id=t["id"])
        # chunks & embeddings
        for c in tqdm(chunks, desc="Ingesting chunks"):
            emb = embeddings.get(c["id"])
            s.run("MERGE (ch:Chunk {id:$id}) SET ch.text=$text, ch.start=$start, ch.end=$end, ch.page=$page, ch.tokens=$tokens, ch.embedding=$embedding",
                  id=c["id"], text=c.get("text",""), start=c.get("start"), end=c.get("end"), page=c.get("page"), tokens=max(1, (c.get("end",c.get("start",0))-c.get("start",0))//4), embedding=emb)
            # link chunk -> page
            if c.get("page"):
                s.run("MATCH (p:Page {doc:$doc, num:$page}), (ch:Chunk {id:$id}) MERGE (p)-[:HAS_CHUNK]->(ch)", doc=doc_id, page=c.get("page"), id=c["id"])
        # entities and mentions
        for chunk_id, ents in entities_map.items():
            for ent_text, ent_label in ents:
                # normalize entity name
                name = ent_text.strip()
                if not name:
                    continue
                s.run("MERGE (e:Entity {name:$name}) SET e.type=$label", name=name, label=ent_label)
                s.run("MATCH (ch:Chunk {id:$cid}), (e:Entity {name:$name}) MERGE (ch)-[:MENTIONS]->(e)", cid=chunk_id, name=name)
        # relations: create relation node, and connect subject->relation->object
        for chunk_id, rels in relations_map.items():
            for r in rels:
                subj = r.get("subject")
                pred = r.get("predicate")
                obj = r.get("object")
                if not (subj and pred and obj): 
                    continue
                # ensure subject and object entities exist
                s.run("MERGE (es:Entity {name:$s})", s=subj)
                s.run("MERGE (eo:Entity {name:$o})", o=obj)
                # create relation node
                rid = f"rel_{uuid.uuid4().hex[:8]}"
                s.run("CREATE (r:Relation {id:$rid, predicate:$pred, source_chunk:$cid})", rid=rid, pred=pred, cid=chunk_id)
                # connect
                s.run("MATCH (es:Entity {name:$s}),(r:Relation {id:$rid}),(eo:Entity {name:$o}) MERGE (es)-[:REL_FROM]->(r) MERGE (r)-[:REL_TO]->(eo)", s=subj, rid=rid, o=obj)
    print("Ingestion complete.")

# ----------------- High-level pipeline ----------------
def pipeline(pdf_path: str, out_dir: str, neo4j_uri: str, neo4j_user: str, neo4j_pw: str,
             openai_key: str, embedding_model: str = "text-embedding-3-large", llm_model: str = "gpt-5",
             chunk_size: int = DEFAULT_CHUNK_CHARS, overlap: int = DEFAULT_CHUNK_OVERLAP,
             batch_size: int = DEFAULT_EMBED_BATCH, rate_per_min: int = DEFAULT_RATE_PER_MIN,
             use_llm_relations: bool = True):
    # 1) Extract
    manifest = extract_pdf_assets(pdf_path, out_dir)

    # 2) Chunk pages (store page numbers in chunk)
    chunks = []
    for p in manifest.get("pages", []):
        page_chunks = chunk_text(p.get("text",""), chunk_size, overlap)
        for pc in page_chunks:
            pc["page"] = p.get("page_num")
        chunks.extend(page_chunks)
    print(f"Created {len(chunks)} chunks.")

    if not chunks:
        print("No chunks created. Aborting.")
        return

    # 3) spaCy entity extraction per chunk
    print("Extracting entities via spaCy...")
    init_spacy()
    entities_map = {}
    for c in tqdm(chunks, desc="Entities per chunk"):
        ents = extract_entities_spacy(c.get("text",""))
        entities_map[c["id"]] = ents

    # 4) LLM relation extraction (optional)
    openai_client = OpenAIClient(openai_key)
    relations_map = {}
    if use_llm_relations:
        print("Extracting relations via LLM (this will use your LLM credits)...")
        # To be conservative, only run LLM on chunks containing at least one entity
        candidate_chunks = [c for c in chunks if entities_map.get(c["id"])]
        for c in tqdm(candidate_chunks, desc="Relation extraction"):
            rels = openai_client.extract_relations(llm_model, c.get("text",""), max_tokens=256)
            relations_map[c["id"]] = rels

    # 5) Embeddings (batch requests)
    print("Creating embeddings (batches)...")
    all_texts = [c["text"][:32000] for c in chunks]  # ensure OpenAI limit
    embeddings = {}
    sleep_per_batch = 60.0 / max(1, rate_per_min) * batch_size  # crude sleep calc (conservative)
    for i in tqdm(range(0, len(all_texts), batch_size), desc="Embedding batches"):
        batch_texts = all_texts[i:i+batch_size]
        batch_ids = [chunks[j]["id"] for j in range(i, min(i+batch_size, len(chunks)))]
        emb_batch = openai_client.embed_batch(embedding_model, batch_texts)
        for bid, e in zip(batch_ids, emb_batch):
            embeddings[bid] = e
        # respect rate (simple)
        time.sleep(sleep_per_batch)

    print(f"Generated embeddings for {len(embeddings)} chunks.")

    # 6) Create Neo4j KG
    driver = connect_neo4j(neo4j_uri, neo4j_user, neo4j_pw)
    create_indexes(driver)
    ingest_graph(driver, manifest, chunks, embeddings, entities_map, relations_map, document_title=os.path.basename(pdf_path))
    driver.close()

    # 7) Save backups
    outp = Path(out_dir)
    save_json(outp / "chunks.json", chunks)
    save_json(outp / "embeddings.json", embeddings)
    save_json(outp / "entities_map.json", entities_map)
    save_json(outp / "relations_map.json", relations_map)
    print("Backups saved. Pipeline finished.")

# ----------------- CLI -----------------
def parse_args():
    p = argparse.ArgumentParser(description="Enhanced KG creation pipeline")
    p.add_argument("--pdf", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--neo4j-uri", required=True)
    p.add_argument("--neo4j-user", required=True)
    p.add_argument("--neo4j-pw", required=True)
    p.add_argument("--openai-key", required=True)
    p.add_argument("--embedding-model", default="text-embedding-3-large")
    p.add_argument("--llm-model", default="gpt-5")
    p.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_CHARS)
    p.add_argument("--overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    p.add_argument("--batch-size", type=int, default=DEFAULT_EMBED_BATCH)
    p.add_argument("--rate", type=int, default=DEFAULT_RATE_PER_MIN, help="embedding API requests per minute")
    p.add_argument("--no-llm-relations", dest="no_llm_relations", action="store_true", help="disable LLM relation extraction")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    pipeline(
        pdf_path=args.pdf,
        out_dir=args.out,
        neo4j_uri=args.neo4j_uri,
        neo4j_user=args.neo4j_user,
        neo4j_pw=args.neo4j_pw,
        openai_key=args.openai_key,
        embedding_model=args.embedding_model,
        llm_model=args.llm_model,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        batch_size=args.batch_size,
        rate_per_min=args.rate,
        use_llm_relations=(not args.no_llm_relations)
    )
