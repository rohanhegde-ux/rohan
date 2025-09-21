import re

def clean_text(text):
    """
    Enhanced text cleaning for PDFs:
    - Removes extra spaces and newlines
    - Removes page numbers
    - Removes headers/footers like 'Reprint ... Chap ... .indd'
    - Removes dates like 19-Jul-19
    """
    # Remove "Reprint ... Chap ... .indd"
    text = re.sub(r'Reprint.*?\.indd', '', text, flags=re.IGNORECASE)

    # Remove dates like 19-Jul-19, 19/07/2019, etc.
    text = re.sub(r'\b\d{1,2}[-/][A-Za-z]{3}[-/]\d{2,4}\b', '', text)
    text = re.sub(r'\b\d{1,2}/\d{1,2}/\d{2,4}\b', '', text)

    # Remove page numbers (lines with just numbers)
    text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)

    # Remove multiple newlines → double newline
    text = re.sub(r'\n\s*\n', '\n\n', text)

    # Replace multiple spaces with single space
    text = re.sub(r'\s+', ' ', text)

    return text.strip()


def chunk_text(text, chunk_size=500, overlap=50):
    """
    Hybrid chunking: split by paragraphs first, then by fixed size if needed.
    """
    paragraphs = text.split("\n\n")
    chunks = []

    for para in paragraphs:
        words = para.split()
        if not words:
            continue

        if len(words) <= chunk_size:
            chunks.append(" ".join(words))
        else:
            start = 0
            while start < len(words):
                end = start + chunk_size
                chunk = " ".join(words[start:end])
                chunks.append(chunk)
                start += chunk_size - overlap

    return chunks



if __name__ == "__main__":
    # Example test
    sample_text = """
    This is the first paragraph. It has some content.

    This is the second paragraph. It is much longer and should ideally be chunked into smaller pieces 
    if it exceeds the chunk size. We can test this with dummy text. Let's repeat a bit. 
    """ * 5

    clean = clean_text(sample_text)
    chunks = chunk_text(clean, chunk_size=40, overlap=10)

    print(f"Total chunks: {len(chunks)}")
    for i, ch in enumerate(chunks[:3], 1):
        print(f"\nChunk {i}:\n{ch[:200]}...")
