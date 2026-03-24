"""
run.py — PageIndex entry point (Azure OpenAI Edition).

Modes:
  1. index  — Build a PageIndex tree from a PDF and save as JSON
  2. search — Run a single query over an existing index (LLM tree search)
  3. rag    — Ask a question and get a full RAG answer

Usage:
  python run.py              # interactive mode — asks everything
"""

import json
import os
import sys

from dotenv import load_dotenv
from page_index import build_page_index, llm_tree_search, hybrid_tree_search, vectorless_rag

load_dotenv()


# ─────────────────────────────────────────────
# PDF extraction with pdfplumber (table-aware)
# ─────────────────────────────────────────────

def extract_pages(pdf_path: str) -> list:
    try:
        import pdfplumber
    except ImportError:
        print("\nERROR: pdfplumber is not installed.")
        print("Run:  pip install pdfplumber")
        sys.exit(1)

    print(f"\nReading PDF: {pdf_path}")
    pages = []

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            parts = []

            # Extract tables as markdown
            try:
                tables = page.extract_tables()
                table_bboxes = []
                for table in tables:
                    if not table:
                        continue
                    found = page.find_tables()
                    for t in found:
                        table_bboxes.append(t.bbox)
                    rows = []
                    for idx, row in enumerate(table):
                        clean = [str(c).strip() if c else "" for c in row]
                        rows.append("| " + " | ".join(clean) + " |")
                        if idx == 0:
                            rows.append("| " + " | ".join(["---"] * len(row)) + " |")
                    parts.append("\n".join(rows))
            except Exception:
                table_bboxes = []

            # Extract plain text outside table areas
            try:
                words = page.extract_words()
                plain = []
                for w in words:
                    in_table = any(
                        w["x0"] >= b[0] and w["top"] >= b[1] and
                        w["x1"] <= b[2] and w["bottom"] <= b[3]
                        for b in table_bboxes
                    )
                    if not in_table:
                        plain.append(w["text"])
                if plain:
                    parts.insert(0, " ".join(plain))
            except Exception:
                text = page.extract_text() or ""
                if text:
                    parts.insert(0, text)

            pages.append("\n\n".join(parts))

    print(f"Extracted {len(pages)} pages.\n")
    return pages


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def _clean_path(p: str) -> str:
    p = p.strip()
    if (p.startswith('"') and p.endswith('"')) or \
       (p.startswith("'") and p.endswith("'")):
        p = p[1:-1]
    return p


def _load_index(index_path: str) -> dict:
    if not os.path.isfile(index_path):
        print(f"ERROR: Index file not found: {index_path}")
        sys.exit(1)
    with open(index_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _print_separator():
    print("\n" + "─" * 55 + "\n")


# ─────────────────────────────────────────────
# Mode: INDEX
# ─────────────────────────────────────────────

def mode_index():
    pdf_path = _clean_path(input("Enter the path to your PDF file: "))

    if not pdf_path:
        print("ERROR: No path entered."); sys.exit(1)
    if not os.path.isfile(pdf_path):
        print(f"ERROR: File not found: {pdf_path}"); sys.exit(1)

    model = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o")
    print(f"Using Azure deployment: {model}")

    pages = extract_pages(pdf_path)
    tree  = build_page_index(pages, model=model)

    output_path = os.path.splitext(pdf_path)[0] + "_pageindex.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(tree, f, indent=2, ensure_ascii=False)

    print(f"✅ Index saved to: {output_path}")
    print("\nPreview:")
    print(json.dumps(tree, indent=2, ensure_ascii=False)[:1500])
    return output_path, pages


# ─────────────────────────────────────────────
# Mode: SEARCH
# ─────────────────────────────────────────────

def mode_search(tree: dict = None, pages_text: list = None):
    model = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o")

    if tree is None:
        index_path = _clean_path(input("Enter path to your _pageindex.json file: "))
        tree = _load_index(index_path)

    _print_separator()
    query = input("Enter your search query: ").strip()
    if not query:
        print("No query entered."); return

    use_hybrid = False
    if pages_text:
        h = input("Use hybrid search (embedding + LLM)? [y/N]: ").strip().lower()
        use_hybrid = h == "y"

    if use_hybrid and pages_text:
        result = hybrid_tree_search(query, tree, pages_text, model)
        print(f"\n💭 Thinking:\n{result['thinking']}")
        print(f"\n📌 LLM nodes:   {result['node_list']}")
        print(f"📊 Value nodes: {result['value_nodes']}")
        print(f"🔀 Merged:      {result['merged_nodes']}")
    else:
        result = llm_tree_search(query, tree, model)
        print(f"\n💭 Thinking:\n{result['thinking']}")
        print(f"\n📌 Relevant nodes: {result['node_list']}")


# ─────────────────────────────────────────────
# Mode: RAG
# ─────────────────────────────────────────────

def mode_rag(tree: dict = None, pages_text: list = None):
    model = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o")

    if tree is None:
        index_path = _clean_path(input("Enter path to your _pageindex.json file: "))
        tree = _load_index(index_path)

    if pages_text is None:
        pdf_path = _clean_path(input("Enter path to the original PDF (for page text): "))
        if os.path.isfile(pdf_path):
            pages_text = extract_pages(pdf_path)
        else:
            print("WARNING: PDF not found. Will use summaries from index only.")
            pages_text = []

    _print_separator()

    while True:
        query = input("Ask a question (or 'quit' to exit): ").strip()
        if query.lower() in ("quit", "exit", "q", ""):
            break

        use_hybrid = os.getenv("AZURE_EMBEDDING_DEPLOYMENT") is not None
        result = vectorless_rag(
            query=query,
            tree=tree,
            pages_text=pages_text,
            model=model,
            use_hybrid=use_hybrid,
        )

        _print_separator()
        print(f"❓ Question: {result['query']}")
        print(f"\n💬 Answer:\n{result['answer']}")
        print(f"\n📂 Retrieved sections:")
        for n in result["retrieved_nodes"]:
            print(f"   [{n['node_id']}] {n['title']} (pages {n['start']}–{n['end']})")
        _print_separator()


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    print("\n╔══════════════════════════════════╗")
    print("║   PageIndex — Azure OpenAI       ║")
    print("╚══════════════════════════════════╝\n")
    print("What would you like to do?")
    print("  1. Build index from a PDF")
    print("  2. Search an existing index")
    print("  3. Ask questions (RAG) over an existing index")
    print("  4. Build index then immediately ask questions\n")

    choice = input("Enter choice [1/2/3/4]: ").strip()

    if choice == "1":
        mode_index()

    elif choice == "2":
        mode_search()

    elif choice == "3":
        mode_rag()

    elif choice == "4":
        # Build first, then go straight into RAG
        output_path, pages = mode_index()
        tree = _load_index(output_path)
        _print_separator()
        print("Index built! Now you can ask questions.\n")
        mode_rag(tree=tree, pages_text=pages)

    else:
        print("Invalid choice. Please enter 1, 2, 3, or 4.")
        sys.exit(1)


if __name__ == "__main__":
    main()