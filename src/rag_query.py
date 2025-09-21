import os
import re
import chromadb
import time
from sentence_transformers import SentenceTransformer
from rag_ingestion import CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODEL
from summarization import summarize_pdf_fast, summarize_large_pdf
from bert_eval import compute_bertscore
import hashlib

# ==============================
# Init Chroma + Embeddings
# ==============================
try:
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_collection(name=COLLECTION_NAME)
    embed_model = SentenceTransformer(EMBEDDING_MODEL)
    print("ChromaDB and embedding model loaded successfully")
except Exception as e:
    print(f"Failed to connect to ChromaDB or load model: {e}")
    collection = None
    embed_model = None


# ==============================
# RAG Search
# ==============================
def query_rag_improved(query, top_k=30, distance_threshold=1.5):
    """Improved semantic search with ranking + distance filtering."""
    if not embed_model or not collection:
        print("Embedding model or collection not initialized.")
        return []

    try:
        # Encode query
        query_emb = embed_model.encode([query], convert_to_numpy=True)[0].tolist()

        results = collection.query(
            query_embeddings=[query_emb],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )

        if not results.get("documents") or not results["documents"][0]:
            return []

        documents = results["documents"][0]
        distances = results.get("distances", [None])[0] if results.get("distances") else [None] * len(documents)
        metadatas = results.get("metadatas", [{}])[0] if results.get("metadatas") else [{}] * len(documents)

        # Filter and sort
        chunks = []
        for doc, dist, meta in zip(documents, distances, metadatas):
            if dist is None or dist < distance_threshold:
                chunks.append({"text": doc, "distance": dist or 0, "metadata": meta})

        chunks.sort(key=lambda x: x['distance'])
        return [chunk['text'] for chunk in chunks]

    except Exception as e:
        print(f"Error querying RAG: {e}")
        return []


def extract_exact_matches(text, query_terms):
    """Extract sentences containing query terms (exact or partial)."""
    sentences = re.split(r'(?<=[.!?])\s+', text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]

    matched_sentences = []
    query_lower = query_terms.lower()

    for sentence in sentences:
        sentence_lower = sentence.lower()
        if query_lower in sentence_lower:
            matched_sentences.append(sentence)
        else:
            query_words = query_terms.lower().split()
            sentence_words = sentence_lower.split()
            matches = sum(1 for word in query_words if any(word in sw for sw in sentence_words))
            if matches >= max(1, len(query_words) * 0.6):
                matched_sentences.append(sentence)

    return matched_sentences


def get_full_document_text(doc_name):
    """Reconstruct full document text from chunks in Chroma."""
    if not collection:
        return ""

    try:
        results = collection.get(where={"doc_id": doc_name})
        chunks = results.get("documents", [])
        metadatas = results.get("metadatas", [])

        if not chunks:
            return ""

        chunk_data = list(zip(chunks, metadatas))
        chunk_data.sort(key=lambda x: x[1].get("chunk_id", 0))

        return "\n".join([chunk for chunk, _ in chunk_data])
    except Exception as e:
        print(f"Error retrieving document: {e}")
        return ""


def answer_query_improved(query, doc_name=None, top_k=25):
    """Answer query strictly based on PDF content (no hallucinations)."""
    if not query or len(query.strip()) < 2:
        return "Please provide a more specific question."

    query = query.strip()
    print(f"Processing query: '{query}'")

    # Step 1: Check if query terms exist in the actual PDF text
    if doc_name:
        document_text = get_full_document_text(doc_name)
        if not any(term in document_text.lower() for term in query.lower().split()):
            return "Answer: The information is not available in the document."

    # Step 2: Retrieve relevant chunks
    chunks = query_rag_improved(query, top_k=top_k)
    if not chunks:
        return "Answer: The information is not available in the document."

    # Step 3: Extract exact matches
    all_matched_sentences = []
    for chunk in chunks:
        all_matched_sentences.extend(extract_exact_matches(chunk, query))

    if not all_matched_sentences:
        return "Answer: The information is not available in the document."

    # Deduplicate
    seen, unique_sentences = set(), []
    for sentence in all_matched_sentences:
        cleaned = sentence.strip().lower()
        if cleaned not in seen and len(sentence.strip()) > 20:
            seen.add(cleaned)
            unique_sentences.append(sentence.strip())

    if not unique_sentences:
        return "Answer: The information is not available in the document."

    return "Answer:\n" + "\n".join(f"- {s}" for s in unique_sentences[:8])


# ==============================
# Summarization
# ==============================
def summarize_pdf_optimized(doc_name, model="llama3.2:1b"):
    """Optimized PDF summarization with caching + fallback."""
    if not collection:
        return "", "", "", ""

    print(f"Starting summarization for: {doc_name}")
    start_time = time.time()

    text = get_full_document_text(doc_name)
    if not text:
        return "", "", "", ""

    text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    cache_key = f"{doc_name}_{text_hash}"

    try:
        if len(text) > 50000:
            print("Using hierarchical summarization for large document...")
            summaries = summarize_large_pdf(text, cache_key, chunk_size=8000)
        else:
            summaries = summarize_pdf_fast(text, cache_key, model)

        short, medium, long = (
            summaries.get("short", ""),
            summaries.get("medium", ""),
            summaries.get("long", ""),
        )

        elapsed = time.time() - start_time
        print(f"Total processing time: {elapsed:.1f} seconds")

        return short, medium, long, text

    except Exception as e:
        print(f"Error during summarization: {e}")
        return "", "", "", text


def format_summary_output(summary_text):
    """Format summaries into clean paragraphs with proper numbering."""
    if not summary_text:
        return "No summary available."

    cleaned = summary_text.strip()

    # Remove unwanted prefixes
    unwanted_patterns = [
        r'^(?:Here is|This is|The following is).*?summary.*?:\s*',
        r'^Summary:\s*',
    ]
    for pattern in unwanted_patterns:
        cleaned = re.sub(pattern, '', cleaned, flags=re.IGNORECASE)

    # Normalize numbering
    lines = cleaned.split("\n")
    formatted_lines, num = [], 1
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if re.match(r'^[-*]\s+', line) or re.match(r'^\d+[.)]\s+', line):
            formatted_lines.append(f"{num}. {line.lstrip('-*0123456789.) ')}")
            num += 1
        else:
            # Ensure sentences end with a period
            if not line.endswith(('.', '!', '?')):
                line += '.'
            formatted_lines.append(line)

    return "\n".join(formatted_lines)


# ==============================
# BERTScore Evaluation
# ==============================
def print_bertscore_evaluation(summaries, original_text):
    """Evaluate generated summaries with BERTScore."""
    if not original_text:
        print("No original text available for BERTScore evaluation")
        return

    print("\n" + "=" * 60)
    print("BERTScore Evaluation Results")
    print("=" * 60)

    for label, summary in zip(["SHORT", "MEDIUM", "LONG"], summaries):
        if not summary or len(summary.strip()) < 10:
            print(f"\n{label} Summary: No content to evaluate")
            continue
        try:
            print(f"\n{label} Summary Evaluation:")
            print(f"   Length: {len(summary.split())} words, {len(summary)} characters")
            score = compute_bertscore(summary, original_text)
            print(f"   Precision: {score['Precision']:.4f}")
            print(f"   Recall:    {score['Recall']:.4f}")
            print(f"   F1 Score:  {score['F1']:.4f}")
        except Exception as e:
            print(f"   Error computing BERTScore: {e}")

    print("=" * 60)


# ==============================
# CLI
# ==============================
def main():
    print("Enhanced RAG Query System Ready")
    print("Features: Clean summaries + Strict PDF-only answering")
    print("Commands:")
    print("  Enter a PDF filename to summarize")
    print("  Enter a query to search across documents")
    print("  Type 'exit' to quit")
    print("-" * 60)

    while True:
        try:
            query = input("\nEnter command: ").strip()

            if query.lower() == "exit":
                print("Goodbye!")
                break

            if not query:
                print("Please enter a command")
                continue

            if query.endswith(".pdf"):
                print(f"Summarizing document: {query}")
                short, medium, long, original_text = summarize_pdf_optimized(query)
                print(f"\nSHORT SUMMARY:\n{format_summary_output(short)}")
                print(f"\nMEDIUM SUMMARY:\n{format_summary_output(medium)}")
                print(f"\nLONG SUMMARY:\n{format_summary_output(long)}")

                if original_text:
                    summaries = [
                        format_summary_output(short),
                        format_summary_output(medium),
                        format_summary_output(long),
                    ]
                    print_bertscore_evaluation(summaries, original_text)

            else:
                print(f"Searching for: '{query}'")
                answer = answer_query_improved(query, top_k=30)
                print(f"\nANSWER:\n{answer}\n{'-' * 50}")

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Unexpected error: {e}")


if __name__ == "__main__":
    main()
