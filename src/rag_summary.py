# src/rag_summary.py
import os
import chromadb

# Config
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "documents"


def _get_collection():
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return client.get_collection(COLLECTION_NAME)


def _get_document_chunks(collection, doc_id: str = None):
    """Retrieve chunks for a given doc_id (or default first)."""
    all_data = collection.get()
    metadatas = all_data.get("metadatas", [])
    documents = all_data.get("documents", [])

    if not metadatas:
        raise ValueError("Chroma collection is empty. Run rag_ingestion.py first.")

    # Collect available doc_ids
    available = list({m["doc_id"] for m in metadatas if isinstance(m, dict) and "doc_id" in m})

    if doc_id is None:
        doc_id = available[0]
        print(f"No doc_id supplied — defaulting to first document: {doc_id}")
    elif doc_id not in available:
        raise ValueError(f"doc_id '{doc_id}' not found. Available: {available}")

    # Indices for this doc_id
    indices = [i for i, m in enumerate(metadatas) if m.get("doc_id") == doc_id]

    # Sort by chunk_id if present
    sorted_idx = sorted(indices, key=lambda i: metadatas[i].get("chunk_id", 0))
    chunks = [documents[i] for i in sorted_idx]

    return doc_id, chunks


def summarize_document_rag(doc_id: str = None):
    """Summarize a document with SHORT, MEDIUM, LONG using verbatim text (no hallucination)."""
    coll = _get_collection()
    doc_id, chunks = _get_document_chunks(coll, doc_id)

    text = "\n".join(chunks)
    sentences = [s.strip() for s in text.replace("\n", " ").split(". ") if s.strip()]

    # SHORT = 1–2 sentences
    short_summary = ". ".join(sentences[:2]) + "."

    # MEDIUM = 5–6 sentences
    medium_summary = ". ".join(sentences[:6]) + "."

    # LONG = 15–20 sentences
    long_summary = ". ".join(sentences[:18]) + "."

    # Save to file
    os.makedirs("summaries", exist_ok=True)
    safe_name = doc_id.replace(os.path.sep, "_")
    out_path = os.path.join("summaries", f"{safe_name}_summary.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("SHORT SUMMARY (1-2 sentences):\n")
        f.write(short_summary + "\n\n")
        f.write("MEDIUM SUMMARY (paragraph):\n")
        f.write(medium_summary + "\n\n")
        f.write("LONG DETAILED SUMMARY (3-5 sentences):\n")
        f.write(long_summary + "\n")
    print(f"\n✅ Final summaries saved to: {out_path}")

    return short_summary, medium_summary, long_summary


if __name__ == "__main__":
    s, m, l = summarize_document_rag(doc_id=None)
    print("\n--- SHORT ---\n", s)
    print("\n--- MEDIUM ---\n", m)
    print("\n--- LONG ---\n", l)
