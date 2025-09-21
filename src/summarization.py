import ollama
import os
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import re
from typing import Dict

# Configuration
CACHE_DIR = "summaries"
os.makedirs(CACHE_DIR, exist_ok=True)
MAX_DOC_SIZE = 15000  # Increased for better coverage

def calculate_summary_lengths(text_length: int) -> Dict[str, int]:
    """Calculate appropriate summary lengths based on document size (in words, not characters)."""
    word_count = len(text_length.split()) if isinstance(text_length, str) else text_length // 5
    
    if word_count < 4000:  # Small document
        return {"short": 80, "medium": 300, "long": 600}
    elif word_count < 10000:  # Medium document
        return {"short": 120, "medium": 500, "long": 1000}
    else:  # Large document
        return {"short": 200, "medium": 800, "long": 1500}

def ensure_proper_conclusion(text: str, summary_type: str) -> str:
    """Ensure the summary has a proper conclusion and isn't cut off mid-sentence."""
    if not text or len(text.strip()) < 20:
        return text
    
    text = text.strip()
    
    # Check if text ends properly
    if not text.endswith(('.', '!', '?', ':', ';')):
        # Find the last complete sentence
        sentences = re.split(r'(?<=[.!?])\s+', text)
        if len(sentences) > 1:
            # Remove the incomplete last sentence
            text = ' '.join(sentences[:-1])
            if not text.endswith(('.', '!', '?')):
                text += '.'
        else:
            text += '.'
    
    # For long summaries, ensure there's a concluding paragraph
    if summary_type == "long" and len(text.split()) > 200:
        paragraphs = text.split('\n\n')
        last_paragraph = paragraphs[-1].strip()
        
        # Check if last paragraph looks like a conclusion
        conclusion_indicators = [
            'in conclusion', 'to conclude', 'in summary', 'overall', 'finally',
            'in essence', 'therefore', 'thus', 'consequently', 'as a result'
        ]
        
        has_conclusion = any(indicator in last_paragraph.lower() for indicator in conclusion_indicators)
        
        if not has_conclusion and len(paragraphs) > 2:
            # Add a brief concluding statement
            text += f"\n\nOverall, this document provides comprehensive insights into the key topics discussed above."
    
    return text

def format_into_paragraphs(text: str, summary_type: str) -> str:
    """Format text into well-structured paragraphs with proper flow."""
    if not text or len(text.strip()) < 50:
        return text

    # Clean up the text first
    text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
    text = re.sub(r'^\s+', '', text, flags=re.MULTILINE)
    
    # Split into sentences
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if len(s.strip()) > 15]

    if not sentences:
        return text

    # Determine paragraph structure based on summary type
    if summary_type == "short":
        # Keep as single paragraph for short summaries
        return ' '.join(sentences)
    
    sentences_per_paragraph = 3 if summary_type == "medium" else 4
    paragraphs = []
    current_paragraph = []
    
    for i, sentence in enumerate(sentences):
        # Indicators for starting new paragraphs
        new_paragraph_indicators = [
            r'^(?:However|Moreover|Furthermore|Additionally|In contrast|On the other hand|Meanwhile|Subsequently|Nevertheless)',
            r'^(?:The study|The research|The findings|The results|The analysis|The document|The paper|The report)',
            r'^(?:Key|Main|Important|Critical|Essential|Primary|Secondary)',
            r'^(?:First|Second|Third|Finally|Lastly|In conclusion|To conclude|Overall)'
        ]

        should_start_new = any(re.match(pattern, sentence, re.IGNORECASE) for pattern in new_paragraph_indicators)

        if should_start_new and current_paragraph and len(current_paragraph) >= 2:
            paragraphs.append(' '.join(current_paragraph))
            current_paragraph = [sentence]
        else:
            current_paragraph.append(sentence)
            
            # Force new paragraph after reaching sentence limit
            if len(current_paragraph) >= sentences_per_paragraph:
                paragraphs.append(' '.join(current_paragraph))
                current_paragraph = []

    # Add remaining sentences
    if current_paragraph:
        if paragraphs and len(current_paragraph) < 2:
            # Merge short ending with previous paragraph
            paragraphs[-1] += ' ' + ' '.join(current_paragraph)
        else:
            paragraphs.append(' '.join(current_paragraph))

    return '\n\n'.join(paragraphs)

def clean_summary_output(text: str, summary_type: str) -> str:
    """Clean and format summaries, ensuring proper structure and conclusion."""
    if not text:
        return "Summary not available."

    # Remove unwanted prefixes including word count mentions
    unwanted_patterns = [
        r'^Here is a (?:concise|comprehensive|detailed|thorough|brief)?\s*summary.*?[:\-]\s*',
        r'^This (?:document|text|paper|article|PDF).*?[:\-]\s*',
        r'^The following is.*?[:\-]\s*',
        r'^(?:Summary|SUMMARY):\s*',
        r'^(?:Short|Medium|Long) Summary:\s*',
        r'^Here are the (?:main|key) points.*?[:\-]\s*',
        r'^In (?:summary|conclusion).*?[:\-]\s*',
        # NEW: Remove word count and sentence count mentions
        r'^\d+\s+sentences?\s+with\s+an?\s+approximate(?:ly)?\s+(?:word\s+count\s+of\s+)?\d+\s+words?:\s*',
        r'^(?:This\s+)?(?:summary\s+)?(?:consists?\s+of\s+)?\d+\s+sentences?\s+(?:with\s+)?(?:approximately\s+)?\d+\s+words?[:\.\-]\s*',
        r'^(?:Word\s+count|Length):\s*\d+\s+words?\s*[:\.\-]\s*',
        r'^Approximate(?:ly)?\s+\d+\s+words?:\s*',
    ]

    cleaned = text.strip()
    for pattern in unwanted_patterns:
        cleaned = re.sub(pattern, '', cleaned, flags=re.IGNORECASE | re.MULTILINE)

    cleaned = cleaned.strip()
    
    # Ensure proper capitalization
    if cleaned and cleaned[0].isalpha():
        cleaned = cleaned[0].upper() + cleaned[1:]

    # Format into paragraphs
    cleaned = format_into_paragraphs(cleaned, summary_type)
    
    # Ensure proper conclusion
    cleaned = ensure_proper_conclusion(cleaned, summary_type)

    return cleaned

def generate_summary_from_text(text: str, summary_type: str, model: str, target_length: int) -> str:
    """Generate summary with improved prompts for better conclusions."""
    
    # Enhanced prompts - removed explicit word/sentence counts to avoid repetition in output
    if summary_type == "short":
        prompt = f"""Write a concise summary of the following text. 
The summary should capture the main points in 2-3 complete sentences.
Focus on the key information without mentioning word counts or summary structure.

Text:
{text}

Summary:"""
    
    elif summary_type == "medium":
        prompt = f"""Write a comprehensive summary of the following text in 2-3 well-structured paragraphs.
Cover all major points and include an introduction, main content, and conclusion.
Format your response with proper paragraph breaks.

Text:
{text}

Summary:"""
    
    else:  # long summary
        prompt = f"""Write a detailed and comprehensive summary of the following text in 3-4 well-structured paragraphs.
Structure your response as follows:
1. Introduction paragraph outlining main themes
2. 2-3 body paragraphs covering key points and details  
3. Conclusion paragraph that synthesizes the main findings

Ensure every paragraph is substantive and provides complete coverage.
Format with proper paragraph breaks using double line breaks.

Text:
{text}

Summary:"""

    try:
        response = ollama.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            options={
                "temperature": 0.3,  # Slightly higher for more natural flow
                "top_p": 0.9,
                "num_ctx": 4096,
                "num_predict": min(target_length * 4, 4000),  # Generous token budget
                "stop": []  # Don't stop early
            }
        )

        raw_summary = response["message"]["content"].strip()
        return clean_summary_output(raw_summary, summary_type)

    except Exception as e:
        print(f"Error generating {summary_type} summary: {e}")
        return f"Error generating {summary_type} summary."

def summarize_pdf_fast(text: str, doc_id: str, model: str = "llama3.2:1b") -> Dict[str, str]:
    """Parallel summary generation with improved caching and validation."""
    cache_path = os.path.join(CACHE_DIR, f"{doc_id}_complete_summary.json")
    
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
                # Validate cached summaries
                valid_cache = all(
                    len(cached.get(k, "").strip()) > 50 and 
                    cached.get(k, "").strip().endswith(('.', '!', '?'))
                    for k in ["short", "medium", "long"]
                )
                if valid_cache:
                    print("Using cached complete summaries")
                    return cached
        except Exception as e:
            print(f"Cache error, regenerating: {e}")

    print("Generating comprehensive summaries...")
    start_time = time.time()
    target_lengths = calculate_summary_lengths(text)
    summaries = {}

    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {
            executor.submit(
                generate_summary_from_text,
                text,
                summary_type,
                model,
                target_lengths[summary_type]
            ): summary_type
            for summary_type in ["short", "medium", "long"]
        }
        
        for future in as_completed(futures):
            summary_type = futures[future]
            try:
                result = future.result()
                summaries[summary_type] = result
                word_count = len(result.split())
                print(f"✓ {summary_type.upper()} summary completed ({word_count} words)")
            except Exception as e:
                print(f"Error with {summary_type} summary: {e}")
                summaries[summary_type] = f"Error generating {summary_type} summary."

    elapsed = time.time() - start_time
    print(f"All summaries completed in {elapsed:.1f}s")

    # Cache the results
    try:
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(summaries, f, indent=2, ensure_ascii=False)
        print("Complete summaries cached successfully")
    except Exception as e:
        print(f"Could not cache summaries: {e}")

    return summaries

def summarize_large_pdf(text: str, doc_id: str, chunk_size: int = 10000) -> Dict[str, str]:
    """Hierarchical summarization ensuring full document coverage."""
    cache_path = os.path.join(CACHE_DIR, f"{doc_id}_hierarchical_complete.json")
    
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
                # Validate cached summaries
                valid_cache = all(
                    len(cached.get(k, "").strip()) > 100 and
                    cached.get(k, "").strip().endswith(('.', '!', '?'))
                    for k in ["short", "medium", "long"]
                )
                if valid_cache:
                    print("Using cached hierarchical summaries")
                    return cached
        except Exception as e:
            print(f"Cache error, regenerating: {e}")

    print(f"Processing large document hierarchically...")
    
    # Split text into overlapping chunks to ensure continuity
    words = text.split()
    overlap = chunk_size // 3  # Increased overlap
    chunks = []
    i = 0
    
    while i < len(words):
        end_idx = min(i + chunk_size, len(words))
        chunk_text = " ".join(words[i:end_idx])
        chunks.append(chunk_text)
        i += chunk_size - overlap
        
        if end_idx >= len(words):
            break

    print(f"Processing {len(chunks)} overlapping chunks for complete coverage...")
    
    # Generate chunk summaries with better prompts
    chunk_summaries = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = []
        for i, chunk in enumerate(chunks):
            # Each chunk gets a detailed summary
            future = executor.submit(
                generate_summary_from_text,
                chunk,
                "medium",
                "llama3.2:1b",
                400  # Consistent length for chunk summaries
            )
            futures.append((future, i))
            
        for future, chunk_idx in futures:
            try:
                summary = future.result()
                chunk_summaries.append(summary)
                print(f"✓ Chunk {chunk_idx+1}/{len(chunks)} processed")
            except Exception as e:
                print(f"Error processing chunk {chunk_idx+1}: {e}")
                chunk_summaries.append(f"Error processing section {chunk_idx+1}")

    # Combine chunk summaries
    combined_text = "\n\n".join(chunk_summaries)
    
    # If combined text is still too long, apply recursive summarization
    if len(combined_text.split()) > MAX_DOC_SIZE:
        print("Applying recursive summarization for very large document...")
        return summarize_large_pdf(combined_text, f"{doc_id}_recursive", chunk_size // 2)

    # Generate final summaries from combined chunk summaries
    print("Generating final comprehensive summaries...")
    target_lengths = calculate_summary_lengths(combined_text)
    
    final_summaries = {}
    summary_tasks = [
        ("short", target_lengths["short"]),
        ("medium", target_lengths["medium"]), 
        ("long", target_lengths["long"])
    ]
    
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {
            executor.submit(
                generate_summary_from_text,
                combined_text,
                summary_type,
                "llama3.2:1b",
                target_length
            ): summary_type
            for summary_type, target_length in summary_tasks
        }
        
        for future in as_completed(futures):
            summary_type = futures[future]
            try:
                result = future.result()
                final_summaries[summary_type] = result
                word_count = len(result.split())
                print(f"✓ Final {summary_type.upper()} summary completed ({word_count} words)")
            except Exception as e:
                print(f"Error generating final {summary_type} summary: {e}")
                final_summaries[summary_type] = f"Error generating {summary_type} summary."

    # Cache the hierarchical results
    try:
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(final_summaries, f, indent=2, ensure_ascii=False)
        print("Hierarchical summaries cached successfully")
    except Exception as e:
        print(f"Could not cache hierarchical summaries: {e}")

    return final_summaries