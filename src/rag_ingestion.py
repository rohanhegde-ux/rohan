import os
import hashlib
import pdfplumber
from ingestion import load_pdfs_from_folder
from preprocessing import clean_text, chunk_text
from sentence_transformers import SentenceTransformer
import chromadb
from tqdm import tqdm

# Config
DATA_FOLDER = "data"
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "documents"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHUNK_SIZE = 500
OVERLAP = 50
BATCH_SIZE = 64

# Initialize Chroma client
client = chromadb.PersistentClient(path=CHROMA_DIR)
try:
    collection = client.create_collection(name=COLLECTION_NAME)
except Exception:
    collection = client.get_collection(name=COLLECTION_NAME)


def file_hash(text: str) -> str:
    """Generate SHA256 hash of the text"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_filename(filename: str) -> str:
    """Normalize filename to handle temporary files consistently."""
    # Remove temporary file prefixes and keep original name structure
    if filename.startswith("tmp") and "__" in filename:
        # Extract the original filename part after the hash
        parts = filename.split("__")
        if len(parts) > 1:
            return "__".join(parts[1:])  # Keep everything after the first part
    return filename


def build_and_persist_collection(data_folder=DATA_FOLDER):
    """Bulk ingestion from data/ folder (for preloading PDFs)."""
    pdfs = load_pdfs_from_folder(data_folder)
    if not pdfs:
        print("No PDFs found in data folder.")
        return

    # Get existing doc metadata (hashes)
    existing_metadatas = collection.get(include=["metadatas"])
    existing_hashes = {}
    if existing_metadatas["metadatas"]:
        for meta in existing_metadatas["metadatas"]:
            doc_id = meta["doc_id"]
            if "hash" in meta:
                existing_hashes[doc_id] = meta["hash"]

    ids, documents, metadatas = [], [], []
    total_chunks = 0

    for fname, raw_text in pdfs.items():
        cleaned_text = clean_text(raw_text)
        current_hash = file_hash(cleaned_text)

        if fname in existing_hashes and existing_hashes[fname] == current_hash:
            print(f"⏭️ Skipping '{fname}' (unchanged).")
            continue

        if fname in existing_hashes:
            print(f"♻️ Updating existing document '{fname}' in DB...")
            old_docs = collection.get(where={"doc_id": fname})
            if old_docs and old_docs["ids"]:
                collection.delete(ids=old_docs["ids"])

        chunks = chunk_text(cleaned_text, chunk_size=CHUNK_SIZE, overlap=OVERLAP)
        for i, ch in enumerate(chunks):
            chunk_id = f"{fname}__chunk_{i}"
            ids.append(chunk_id)
            documents.append(ch)
            metadatas.append({"doc_id": fname, "chunk_id": i, "hash": current_hash})

        total_chunks += len(chunks)

    if not ids:
        print("✅ No new or updated documents to ingest. DB is up-to-date.")
        return

    print(f"Prepared {total_chunks} chunks. Now computing embeddings...")

    embed_model = SentenceTransformer(EMBEDDING_MODEL)
    embeddings = []
    for i in tqdm(range(0, len(documents), BATCH_SIZE), desc="Embedding"):
        batch_texts = documents[i:i + BATCH_SIZE]
        arr = embed_model.encode(batch_texts, convert_to_numpy=True, show_progress_bar=False)
        embeddings.extend(arr.astype("float32").tolist())

    collection.add(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)
    print(f"✅ Done: added {len(ids)} items to collection '{COLLECTION_NAME}'.")


def ingest_single_pdf(file_path: str, original_name: str = None) -> str:
    """Ingest a single uploaded PDF into Chroma with improved naming."""
    if original_name:
        fname = original_name
    else:
        fname = os.path.basename(file_path)
    
    # Normalize the filename
    fname = normalize_filename(fname)
    
    print(f"📄 Processing file: {fname}")

    # Extract text from PDF
    text = ""
    try:
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except Exception as e:
        print(f"❌ Error reading PDF {fname}: {e}")
        return None

    if not text.strip():
        print(f"⚠️ No text found in {fname}")
        return None

    cleaned_text = clean_text(text)
    current_hash = file_hash(cleaned_text)

    # Check if document with same hash already exists
    existing_docs = collection.get(include=["metadatas"])
    if existing_docs and existing_docs["metadatas"]:
        for meta in existing_docs["metadatas"]:
            if meta.get("hash") == current_hash:
                existing_doc_id = meta.get("doc_id")
                print(f"📋 Document with identical content already exists: {existing_doc_id}")
                return existing_doc_id

    # Remove old chunks if document with same name exists (but different content)
    old_docs = collection.get(where={"doc_id": fname})
    if old_docs and old_docs["ids"]:
        print(f"♻️ Updating existing document '{fname}' (content changed)")
        collection.delete(ids=old_docs["ids"])

    # Chunk & embed
    chunks = chunk_text(cleaned_text, chunk_size=CHUNK_SIZE, overlap=OVERLAP)
    if not chunks:
        print(f"⚠️ No chunks created for {fname}")
        return None
        
    ids = [f"{fname}__chunk_{i}" for i in range(len(chunks))]
    metadatas = [{"doc_id": fname, "chunk_id": i, "hash": current_hash, "original_path": file_path} 
                 for i in range(len(chunks))]

    try:
        embed_model = SentenceTransformer(EMBEDDING_MODEL)
        print(f"🔄 Computing embeddings for {len(chunks)} chunks...")
        embeddings = embed_model.encode(chunks, convert_to_numpy=True).tolist()

        collection.add(ids=ids, documents=chunks, metadatas=metadatas, embeddings=embeddings)
        print(f"✅ Ingested '{fname}' with {len(chunks)} chunks.")
        
        return fname
        
    except Exception as e:
        print(f"❌ Error ingesting {fname}: {e}")
        return None


def check_document_exists(doc_name: str) -> bool:
    """Check if a document exists in the collection."""
    try:
        result = collection.get(where={"doc_id": doc_name}, limit=1)
        return bool(result and result.get("ids"))
    except Exception as e:
        print(f"Error checking document existence: {e}")
        return False


def list_documents() -> list:
    """List all documents in the collection."""
    try:
        all_docs = collection.get(include=["metadatas"])
        if all_docs and all_docs["metadatas"]:
            doc_names = list(set([meta["doc_id"] for meta in all_docs["metadatas"]]))
            return sorted(doc_names)
        return []
    except Exception as e:
        print(f"Error listing documents: {e}")
        return []


def get_document_info(doc_name: str) -> dict:
    """Get information about a specific document."""
    try:
        result = collection.get(where={"doc_id": doc_name}, include=["metadatas"])
        if result and result["metadatas"]:
            chunks_count = len(result["metadatas"])
            doc_hash = result["metadatas"][0].get("hash", "unknown")
            return {
                "doc_id": doc_name,
                "chunks_count": chunks_count,
                "hash": doc_hash
            }
        return {}
    except Exception as e:
        print(f"Error getting document info: {e}")
        return {}


if __name__ == "__main__":
    build_and_persist_collection()