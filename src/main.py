from ingestion import load_pdfs_from_folder
from preprocessing import clean_text, chunk_text
from summarization import summarize_text

def process_pdfs(folder="data", batch_size=5):
    pdfs = load_pdfs_from_folder(folder)
    results = {}

    for name, raw_text in pdfs.items():
        print(f"\n📄 Processing {name}...")
        cleaned = clean_text(raw_text)

        # Split into chunks
        chunks = chunk_text(cleaned, chunk_size=500, overlap=50)
        print(f"✅ {len(chunks)} chunks created for {name}")

        # Summarize each chunk shortly (faster)
        chunk_summaries = []
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            batch_text = "\n\n".join(batch)
            summary = summarize_text(batch_text, level="short", model="llama3.2:1b")
            chunk_summaries.append(summary)
            print(f"🔹 Processed batch {i//batch_size + 1}/{(len(chunks)-1)//batch_size + 1}")

        # Combine into one long final summary
        combined_text = "\n".join(chunk_summaries)
        final_summary = summarize_text(combined_text, level="long", model="llama3.2:1b")

        results[name] = final_summary

    return results


if __name__ == "__main__":
    results = process_pdfs("data", batch_size=5)

    for file_name, summary in results.items():
        print(f"\n📌 FINAL SUMMARY for {file_name}:\n")
        print(summary)
