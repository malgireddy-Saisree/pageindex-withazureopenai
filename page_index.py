"""
page_index.py — Complete PageIndex pipeline for PDF documents (Azure OpenAI Edition).

Implements ALL features from VectifyAI/PageIndex:
  1.  TOC extraction (with multi-pass for long TOCs)
  2.  Hierarchical tree building
  3.  Physical page index filling (start_index / end_index)
  4.  Node ID assignment
  5.  Per-node prefix_summary (breadcrumb context)
  6.  Per-node summary
  7.  Document-level description
  8.  LLM Tree Search (reasoning-based retrieval)
  9.  Hybrid Tree Search (value/embedding + LLM)
  10. Vectorless RAG  (answer questions over the tree)
"""

import json
import math
import os
from utils import call_azure_openai, count_tokens, extract_json_from_response


# ══════════════════════════════════════════════════════════════
# PROMPTS
# ══════════════════════════════════════════════════════════════

TOC_EXTRACT_SYSTEM = """You are an expert document analyst.
Extract the complete Table of Contents from the document excerpt below.
Return a JSON array. Each item must have:
  "title"     : section title (string)
  "structure" : numeric hierarchy e.g. "1", "1.1", "1.2.3"
  "page"      : page number if visible in the TOC, else null
Return ONLY valid JSON. No markdown, no explanation."""

TOC_TO_TREE_SYSTEM = """You are an expert document analyst.
Convert this flat Table of Contents JSON into a hierarchical tree.
Output format:
{
  "title": "Document Title",
  "children": [
    {
      "title": "...",
      "structure": "1",
      "children": [...]
    }
  ]
}
Return ONLY valid JSON. No markdown, no explanation."""

FILL_INDEX_SYSTEM = """You are an expert document analyst.
You are given a section node and a chunk of document text.
Pages are tagged like <page_5> to mark the start of page 5.
Determine if this section STARTS within this chunk.
- If yes: {"start": "yes", "start_index": <page_number>}
- If no:  {"start": "no",  "start_index": null}
Return ONLY valid JSON. No markdown, no explanation."""

SUMMARY_SYSTEM = """You are an expert document analyst.
Write a concise 2-3 sentence summary of the document section below.
Capture the key facts, figures, and conclusions.
Return ONLY the summary text. No JSON, no markdown."""

PREFIX_SUMMARY_SYSTEM = """You are an expert document analyst.
You are given a document section and the breadcrumb path to reach it (its ancestors).
Write a concise prefix context (1 sentence) that describes where this section sits
in the document hierarchy and what broader topic it belongs to.
Return ONLY the prefix text. No JSON, no markdown."""

DOC_DESCRIPTION_SYSTEM = """You are an expert document analyst.
Write a concise 2-3 sentence description of the entire document
based on its table-of-contents tree structure.
Return ONLY the description string. No JSON, no markdown."""

TREE_SEARCH_SYSTEM = """You are an expert document analyst performing reasoning-based retrieval.
You are given a query and a document tree index.
Find ALL nodes that are likely to contain the answer to the query.
Reason carefully about the document structure.

Reply ONLY in this JSON format:
{
  "thinking": "<your step-by-step reasoning about which nodes are relevant>",
  "node_list": ["node_id1", "node_id2", ...]
}"""

ANSWER_SYSTEM = """You are an expert document analyst.
Answer the user's question using ONLY the document context provided.
Be precise, cite specific figures or facts when relevant.
If the answer is not in the context, say so clearly."""


# ══════════════════════════════════════════════════════════════
# STEP 1 — TOC EXTRACTION
# ══════════════════════════════════════════════════════════════

def extract_toc(pages_text: list, model: str, toc_check_pages: int = 20) -> list:
    """
    Extract the Table of Contents from the first N pages.
    Handles multi-page TOCs by checking if TOC continues past the first chunk.
    """
    check_pages = min(toc_check_pages, len(pages_text))
    combined = "\n".join(pages_text[:check_pages])
    prompt = f"Extract the Table of Contents from this document excerpt:\n\n{combined}"
    raw = call_azure_openai(model=model, system=TOC_EXTRACT_SYSTEM, prompt=prompt)
    toc = extract_json_from_response(raw)
    if not isinstance(toc, list):
        toc = []

    # If TOC appears to continue (last entry has a low page number), extend search
    if toc and toc[-1].get("page") and int(toc[-1]["page"] or 0) < check_pages:
        extended = "\n".join(pages_text[check_pages: check_pages + 10])
        if extended.strip():
            ext_prompt = (
                f"Partial TOC so far:\n{json.dumps(toc, indent=2)}\n\n"
                f"Continue extracting remaining TOC entries from this excerpt:\n{extended}\n\n"
                "Return ONLY the NEW remaining items as a JSON array."
            )
            raw2 = call_azure_openai(model=model, system=TOC_EXTRACT_SYSTEM, prompt=ext_prompt)
            extra = extract_json_from_response(raw2)
            if isinstance(extra, list):
                toc.extend(extra)

    return toc


# ══════════════════════════════════════════════════════════════
# STEP 2 — BUILD TREE
# ══════════════════════════════════════════════════════════════

def toc_to_tree(toc: list, model: str) -> dict:
    """Convert flat TOC list → hierarchical tree via LLM."""
    prompt = f"Table of Contents:\n{json.dumps(toc, indent=2)}"
    raw = call_azure_openai(model=model, system=TOC_TO_TREE_SYSTEM, prompt=prompt)
    tree = extract_json_from_response(raw)
    if not isinstance(tree, dict):
        tree = {"title": "Document", "children": []}
    return tree


def _build_tree_fallback(toc: list) -> dict:
    """Pure-Python fallback tree builder using structure field."""
    root = {"title": "Document", "children": []}
    for item in toc:
        parts = str(item.get("structure", "1")).split(".")
        node = root
        for depth, _ in enumerate(parts):
            prefix = ".".join(parts[:depth + 1])
            existing = next(
                (c for c in node.get("children", []) if c.get("structure") == prefix), None
            )
            if existing is None:
                new_node = {
                    "title": item["title"] if depth == len(parts) - 1 else parts[depth],
                    "structure": prefix,
                    "children": [],
                }
                node.setdefault("children", []).append(new_node)
                node = new_node
            else:
                node = existing
    return root


# ══════════════════════════════════════════════════════════════
# STEP 3 — FILL PAGE INDICES
# ══════════════════════════════════════════════════════════════

def _tag_pages(pages_text: list, offset: int) -> str:
    return "\n".join(f"<page_{offset + i}>\n{p}" for i, p in enumerate(pages_text))


def _make_chunks(pages_text: list, max_pages: int = 10, max_tokens: int = 20000) -> list:
    chunks, i = [], 0
    while i < len(pages_text):
        j, tokens = i, 0
        while j < len(pages_text) and (j - i) < max_pages:
            t = count_tokens(pages_text[j])
            if tokens + t > max_tokens and j > i:
                break
            tokens += t
            j += 1
        chunks.append((i, j))
        i = j
    return chunks


def fill_start_indices(
    tree: dict,
    pages_text: list,
    model: str,
    max_pages: int = 10,
    max_tokens: int = 20000,
) -> dict:
    """Walk every leaf node, find its start page via LLM, then derive end pages."""
    chunks = _make_chunks(pages_text, max_pages, max_tokens)

    def find_start(node: dict):
        if not node.get("children"):
            node_info = json.dumps({
                "title": node.get("title", ""),
                "structure": node.get("structure", ""),
            })
            for chunk_start, chunk_end in chunks:
                tagged = _tag_pages(pages_text[chunk_start:chunk_end], chunk_start)
                prompt = f"Section to locate:\n{node_info}\n\nDocument chunk:\n{tagged}"
                raw = call_azure_openai(model=model, system=FILL_INDEX_SYSTEM, prompt=prompt)
                result = extract_json_from_response(raw)
                if isinstance(result, dict) and result.get("start") == "yes":
                    node["start_index"] = result.get("start_index", chunk_start)
                    break
            if "start_index" not in node:
                node["start_index"] = None
        else:
            for child in node["children"]:
                find_start(child)
            starts = [c["start_index"] for c in node["children"] if c.get("start_index") is not None]
            node["start_index"] = min(starts) if starts else None

    find_start(tree)
    _assign_end_indices(tree, len(pages_text) - 1)
    return tree


def _assign_end_indices(node: dict, last_page: int):
    children = node.get("children", [])
    for i, child in enumerate(children):
        if i + 1 < len(children):
            next_start = children[i + 1].get("start_index")
            end = (next_start - 1) if next_start is not None else last_page
        else:
            end = last_page

        start = child.get("start_index")
        # Guard: end_index must never be less than start_index
        if start is not None and end < start:
            end = start

        child["end_index"] = end
        _assign_end_indices(child, last_page)


# ══════════════════════════════════════════════════════════════
# STEP 4 — NODE IDs
# ══════════════════════════════════════════════════════════════

def add_node_ids(tree: dict) -> dict:
    """Assign sequential 4-digit node IDs depth-first."""
    counter = [0]

    def walk(node):
        node["node_id"] = f"{counter[0]:04d}"
        counter[0] += 1
        for child in node.get("children", []):
            walk(child)

    walk(tree)
    return tree


# ══════════════════════════════════════════════════════════════
# STEP 5 — PREFIX SUMMARIES (breadcrumb context)
# ══════════════════════════════════════════════════════════════

def add_prefix_summaries(tree: dict, pages_text: list, model: str) -> dict:
    """
    Add prefix_summary to every node — a one-line breadcrumb showing where
    this section sits in the document hierarchy.
    This matches the 'prefix_summary' field visible in the official PageIndex output.
    """
    def walk(node: dict, ancestors: list):
        breadcrumb = " > ".join(ancestors + [node.get("title", "")])
        start = node.get("start_index")
        end   = node.get("end_index")

        if start is not None and end is not None:
            snippet = "\n".join(pages_text[start: min(end + 1, start + 2)])[:1500]
        else:
            snippet = node.get("title", "")

        prompt = (
            f"Breadcrumb path: {breadcrumb}\n\n"
            f"Section content snippet:\n{snippet}"
        )
        raw = call_azure_openai(model=model, system=PREFIX_SUMMARY_SYSTEM, prompt=prompt)
        node["prefix_summary"] = raw.strip()

        for child in node.get("children", []):
            walk(child, ancestors + [node.get("title", "")])

    walk(tree, [])
    return tree


# ══════════════════════════════════════════════════════════════
# STEP 6 — SUMMARIES
# ══════════════════════════════════════════════════════════════

def add_summaries(tree: dict, pages_text: list, model: str) -> dict:
    """Add a detailed summary to every leaf node."""

    def walk(node: dict):
        if not node.get("children"):
            start = node.get("start_index")
            end   = node.get("end_index")
            if start is not None and end is not None:
                text = "\n".join(pages_text[start: end + 1])[:5000]
                raw = call_azure_openai(
                    model=model, system=SUMMARY_SYSTEM,
                    prompt=f"Section text:\n{text}"
                )
                node["summary"] = raw.strip()
            else:
                node["summary"] = ""
        else:
            for child in node["children"]:
                walk(child)

    walk(tree)
    return tree


# ══════════════════════════════════════════════════════════════
# STEP 7 — DOCUMENT DESCRIPTION
# ══════════════════════════════════════════════════════════════

def add_doc_description(tree: dict, model: str) -> dict:
    """Add a top-level document description."""
    toc_json = json.dumps(tree, indent=2)[:6000]
    raw = call_azure_openai(
        model=model, system=DOC_DESCRIPTION_SYSTEM,
        prompt=f"Document tree:\n{toc_json}"
    )
    tree["description"] = raw.strip()
    return tree


# ══════════════════════════════════════════════════════════════
# STEP 8 — LLM TREE SEARCH (Reasoning-based Retrieval)
# ══════════════════════════════════════════════════════════════

def llm_tree_search(query: str, tree: dict, model: str) -> dict:
    """
    Use LLM reasoning to find the most relevant nodes for a query.
    Returns {"thinking": "...", "node_list": ["0003", "0007", ...]}
    """
    # Build a compact tree representation (titles + node_ids + summaries only)
    def compact(node: dict) -> dict:
        out = {
            "node_id":  node.get("node_id", ""),
            "title":    node.get("title", ""),
            "structure": node.get("structure", ""),
        }
        if node.get("summary"):
            out["summary"] = node["summary"][:200]
        if node.get("prefix_summary"):
            out["prefix_summary"] = node["prefix_summary"]
        if node.get("children"):
            out["children"] = [compact(c) for c in node["children"]]
        return out

    compact_tree = json.dumps(compact(tree), indent=2)

    prompt = f"Query: {query}\n\nDocument tree:\n{compact_tree}"
    raw = call_azure_openai(model=model, system=TREE_SEARCH_SYSTEM, prompt=prompt, max_tokens=2048)
    result = extract_json_from_response(raw)

    if not isinstance(result, dict):
        result = {"thinking": raw, "node_list": []}

    return result


# ══════════════════════════════════════════════════════════════
# STEP 9 — HYBRID TREE SEARCH (Value + LLM)
# ══════════════════════════════════════════════════════════════

def _get_all_leaf_nodes(tree: dict) -> list:
    """Collect all leaf nodes depth-first."""
    leaves = []

    def walk(node):
        if not node.get("children"):
            leaves.append(node)
        else:
            for child in node["children"]:
                walk(child)

    walk(tree)
    return leaves


def _score_node_by_embedding(query: str, node: dict, model: str) -> float:
    """
    Value-based scoring: embed query and node summary, compute cosine similarity.
    Uses Azure OpenAI embeddings.
    Uses the PageIndex scoring formula: NodeScore = (1/sqrt(N+1)) * sum(ChunkScores)
    """
    import math

    api_key     = os.getenv("AZURE_OPENAI_API_KEY")
    endpoint    = os.getenv("AZURE_OPENAI_ENDPOINT")
    api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01")
    embed_model = os.getenv("AZURE_EMBEDDING_DEPLOYMENT", "text-embedding-ada-002")

    from openai import AzureOpenAI
    client = AzureOpenAI(api_key=api_key, azure_endpoint=endpoint, api_version=api_version)

    # Build chunks from node title + summary
    title   = node.get("title", "")
    summary = node.get("summary", "")
    prefix  = node.get("prefix_summary", "")
    chunks  = [c for c in [title, prefix, summary] if c]

    if not chunks:
        return 0.0

    try:
        # Get query embedding
        q_resp = client.embeddings.create(model=embed_model, input=[query])
        q_vec  = q_resp.data[0].embedding

        # Get chunk embeddings
        c_resp  = client.embeddings.create(model=embed_model, input=chunks)
        c_vecs  = [d.embedding for d in c_resp.data]

        def cosine(a, b):
            dot  = sum(x * y for x, y in zip(a, b))
            norm = math.sqrt(sum(x**2 for x in a)) * math.sqrt(sum(x**2 for x in b))
            return dot / norm if norm else 0.0

        scores = [cosine(q_vec, cv) for cv in c_vecs]
        N = len(scores)
        # PageIndex scoring formula: NodeScore = (1/sqrt(N+1)) * sum(scores)
        node_score = (1.0 / math.sqrt(N + 1)) * sum(scores)
        return node_score

    except Exception as e:
        print(f"  [Embedding] Warning: {e}. Falling back to 0.0 for node '{title}'")
        return 0.0


def hybrid_tree_search(
    query: str,
    tree: dict,
    pages_text: list,
    model: str,
    top_k: int = 5,
) -> dict:
    """
    Hybrid tree search combining:
      1. Value-based scoring (Azure embeddings, PageIndex formula)
      2. LLM reasoning-based tree search
    Results are merged via a queue — unique nodes only.

    Returns {
      "thinking": "...",
      "node_list": ["0003", ...],
      "value_nodes": ["0007", ...],
      "merged_nodes": ["0003", "0007", ...]
    }
    """
    print("  [Hybrid] Running LLM tree search ...")
    llm_result = llm_tree_search(query, tree, model)
    llm_nodes  = llm_result.get("node_list", [])

    print("  [Hybrid] Running value-based scoring ...")
    leaves = _get_all_leaf_nodes(tree)
    scored = []
    for node in leaves:
        score = _score_node_by_embedding(query, node, model)
        scored.append((score, node.get("node_id", "")))

    scored.sort(reverse=True)
    value_nodes = [nid for _, nid in scored[:top_k] if nid]

    # Merge via queue (unique, LLM first)
    seen, merged = set(), []
    for nid in llm_nodes + value_nodes:
        if nid and nid not in seen:
            seen.add(nid)
            merged.append(nid)

    return {
        "thinking":    llm_result.get("thinking", ""),
        "node_list":   llm_nodes,
        "value_nodes": value_nodes,
        "merged_nodes": merged,
    }


# ══════════════════════════════════════════════════════════════
# STEP 10 — VECTORLESS RAG (Answer questions over the tree)
# ══════════════════════════════════════════════════════════════

def _get_node_by_id(tree: dict, node_id: str) -> dict | None:
    """Find a node in the tree by its node_id."""
    if tree.get("node_id") == node_id:
        return tree
    for child in tree.get("children", []):
        found = _get_node_by_id(child, node_id)
        if found:
            return found
    return None


def vectorless_rag(
    query: str,
    tree: dict,
    pages_text: list,
    model: str,
    use_hybrid: bool = True,
    top_k: int = 5,
) -> dict:
    """
    Full Vectorless RAG pipeline:
      1. Search the tree for relevant nodes (LLM or Hybrid)
      2. Retrieve page text for those nodes
      3. Answer the query with the retrieved context

    Returns {
      "query": ...,
      "answer": ...,
      "retrieved_nodes": [...],
      "search_result": {...}
    }
    """
    print(f"\n[RAG] Query: {query}")

    # Step 1: Tree search
    if use_hybrid:
        search_result = hybrid_tree_search(query, tree, pages_text, model, top_k=top_k)
        relevant_ids  = search_result["merged_nodes"]
    else:
        search_result = llm_tree_search(query, tree, model)
        relevant_ids  = search_result.get("node_list", [])

    print(f"[RAG] Relevant nodes: {relevant_ids}")

    # Step 2: Retrieve context
    context_parts = []
    retrieved_nodes = []

    for node_id in relevant_ids:
        node = _get_node_by_id(tree, node_id)
        if not node:
            continue

        start = node.get("start_index")
        end   = node.get("end_index")
        title = node.get("title", "")

        if start is not None and end is not None and start < len(pages_text):
            page_texts = pages_text[start: min(end + 1, len(pages_text))]
            content    = "\n".join(page_texts)[:3000]
        else:
            content = node.get("summary", "No content available")

        context_parts.append(f"### {title}\n{content}")
        retrieved_nodes.append({
            "node_id":   node_id,
            "title":     title,
            "start":     start,
            "end":       end,
            "summary":   node.get("summary", ""),
        })

    context = "\n\n".join(context_parts) if context_parts else "No relevant sections found."

    # Step 3: Generate answer
    answer_prompt = (
        f"Question: {query}\n\n"
        f"Document context:\n{context}"
    )
    answer = call_azure_openai(
        model=model,
        system=ANSWER_SYSTEM,
        prompt=answer_prompt,
        max_tokens=2048,
    )

    print(f"[RAG] Answer generated.")

    return {
        "query":            query,
        "answer":           answer.strip(),
        "retrieved_nodes":  retrieved_nodes,
        "search_result":    search_result,
    }


# ══════════════════════════════════════════════════════════════
# PUBLIC API — build_page_index
# ══════════════════════════════════════════════════════════════

def build_page_index(
    pages_text: list,
    model: str = "gpt-4o",
    toc_check_pages: int = 20,
    max_pages_per_node: int = 10,
    max_tokens_per_node: int = 20000,
    add_node_id: bool = True,
    add_prefix_summary: bool = True,
    add_node_summary: bool = True,
    add_document_description: bool = True,
) -> dict:
    """
    Build a complete PageIndex tree from a list of page text strings.

    Args:
        pages_text:              One string per page.
        model:                   Azure deployment name (e.g. "gpt-4o").
        toc_check_pages:         Pages to scan for the TOC.
        max_pages_per_node:      Max pages per chunk when filling indices.
        max_tokens_per_node:     Max tokens per chunk.
        add_node_id:             Assign 4-digit node IDs.
        add_prefix_summary:      Add breadcrumb prefix_summary to each node.
        add_node_summary:        Add per-leaf summaries.
        add_document_description: Add top-level document description.

    Returns:
        Hierarchical dict — the PageIndex tree.
    """
    total = len(pages_text)
    print(f"\n{'='*55}")
    print(f"  PageIndex — Azure OpenAI Edition")
    print(f"  Total pages : {total}")
    print(f"  Model       : {model}")
    print(f"{'='*55}\n")

    print("[1/7] Extracting Table of Contents ...")
    toc = extract_toc(pages_text, model, toc_check_pages)
    print(f"      → {len(toc)} TOC entries found.")

    print("[2/7] Building hierarchical tree ...")
    tree = toc_to_tree(toc, model)

    print("[3/7] Filling page indices ...")
    tree = fill_start_indices(tree, pages_text, model, max_pages_per_node, max_tokens_per_node)

    if add_node_id:
        print("[4/7] Assigning node IDs ...")
        tree = add_node_ids(tree)

    if add_prefix_summary:
        print("[5/7] Generating prefix summaries ...")
        tree = add_prefix_summaries(tree, pages_text, model)

    if add_node_summary:
        print("[6/7] Generating node summaries ...")
        tree = add_summaries(tree, pages_text, model)

    if add_document_description:
        print("[7/7] Generating document description ...")
        tree = add_doc_description(tree, model)

    print("\n✅ PageIndex build complete.\n")
    return tree