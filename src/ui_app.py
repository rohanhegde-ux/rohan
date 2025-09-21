import streamlit as st
import os
import tempfile
import hashlib
import re
from rag_ingestion import ingest_single_pdf
from rag_query import summarize_pdf_optimized, answer_query_improved

st.set_page_config(
    page_title="PDF Summarizer & RAG Search",
    page_icon="📄",
    layout="wide"
)

st.title("📄 PDF Summarizer & RAG Search")
st.markdown("Upload a PDF to get **Short, Medium, and Long Summaries**, then ask questions about the content.")

# --- Helper Functions ---
@st.cache_data
def get_file_hash(file_content):
    """Generate hash for uploaded file content."""
    return hashlib.sha256(file_content).hexdigest()

def get_cached_document_name(file_hash):
    """Check if document with this hash already exists in ChromaDB."""
    try:
        from rag_ingestion import client, COLLECTION_NAME
        collection = client.get_collection(name=COLLECTION_NAME)
        
        all_docs = collection.get(include=["metadatas"])
        if all_docs and all_docs["metadatas"]:
            for metadata in all_docs["metadatas"]:
                if metadata.get("hash") == file_hash:
                    return metadata.get("doc_id")
        return None
    except Exception as e:
        st.warning(f"Could not check cache: {e}")
        return None

def display_clean_summary(summary, summary_type):
    """Display summary with improved formatting."""
    if not summary or len(summary.strip()) < 10:
        st.warning(f"No {summary_type.lower()} summary available.")
        return
    
    # Calculate stats
    word_count = len(summary.split())
    char_count = len(summary)
    
    # Display summary header
    st.markdown(f"### {summary_type} Summary")
    st.markdown(f"*{word_count} words, {char_count} characters*")
    
    # Clean and display content
    if summary_type == "Short":
        st.write(summary)
    else:
        if '\n\n' in summary:
            paragraphs = summary.split('\n\n')
            for para in paragraphs:
                if para.strip():
                    st.write(para.strip())
                    st.write("")
        else:
            st.write(summary)

# --- Sidebar Configuration ---
st.sidebar.header("Settings")
show_eval = st.sidebar.checkbox("Show BERTScore Evaluation", value=False)

# --- Sidebar: Understanding BERTScore ---
with st.sidebar.expander("📖 Understanding BERTScore"):
    st.markdown("""
    - **Precision**: How much of the summary content is relevant to the original  
    - **Recall**: How much of the original content is captured in the summary  
    - **F1 Score**: Overall balance between precision and recall  

    **Quality Ranges:**  
    - 🟢 **Excellent** (≥0.65): High semantic similarity  
    - 🟡 **Good** (0.55-0.64): Good content preservation  
    - 🟠 **Fair** (0.45-0.54): Acceptable quality  
    - 🔴 **Needs Improvement** (<0.45): Low similarity  
    """)


# --- Session State ---
if 'processed_files' not in st.session_state:
    st.session_state.processed_files = {}

if 'current_doc_name' not in st.session_state:
    st.session_state.current_doc_name = None

if 'summaries_ready' not in st.session_state:
    st.session_state.summaries_ready = False

# --- File Upload Section ---
uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file:
    file_content = uploaded_file.read()
    file_hash = get_file_hash(file_content)
    
    cached_doc_name = None
    if file_hash in st.session_state.processed_files:
        cached_doc_name = st.session_state.processed_files[file_hash]
        st.success(f"✅ Found cached version of: **{uploaded_file.name}**")
    else:
        cached_doc_name = get_cached_document_name(file_hash)
        if cached_doc_name:
            st.success(f"✅ Document already exists in database: **{uploaded_file.name}**")
            st.session_state.processed_files[file_hash] = cached_doc_name
    
    if cached_doc_name:
        doc_name = cached_doc_name
        st.session_state.current_doc_name = doc_name
        st.session_state.summaries_ready = True
    else:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(file_content)
            temp_path = tmp_file.name
        
        st.info(f"🔄 Processing new file: **{uploaded_file.name}**")
        
        with st.spinner("Ingesting PDF into database..."):
            doc_name = ingest_single_pdf(temp_path, uploaded_file.name)
        
        if doc_name:
            st.session_state.processed_files[file_hash] = doc_name
            st.session_state.current_doc_name = doc_name
            st.session_state.summaries_ready = True
            st.success("✅ File processed successfully!")
        
        try:
            os.unlink(temp_path)
        except:
            pass

    if doc_name and st.session_state.summaries_ready:
        with st.spinner("Generating clean summaries..."):
            result = summarize_pdf_optimized(doc_name)
            
            if isinstance(result, tuple) and len(result) == 4:
                short, medium, long, original_text = result
            else:
                short = medium = long = "Error generating summaries"
                original_text = ""

        if short or medium or long:
            st.subheader("📄 Document Summaries")
            tabs = st.tabs(["📄 Short", "📖 Medium", "📚 Long"])
            
            with tabs[0]:
                display_clean_summary(short, "Short")
            
            with tabs[1]:
                display_clean_summary(medium, "Medium")
            
            with tabs[2]:
                display_clean_summary(long, "Long")

            # --- Query Interface ---
            st.subheader("🔍 Ask Questions")
            query = st.text_input(
                "Enter your question:",
                placeholder="Ask about methods, findings, or key concepts...",
                key="query_input",
            )
            
            if query:
                with st.spinner(f"Searching for: '{query}'..."):
                    answer = answer_query_improved(query, top_k=35)
                
                st.markdown("### 📝 Answer:")
                
                if any(phrase in answer.lower() for phrase in ["not found", "not available", "could not be extracted"]):
                    st.warning("⚠️ " + answer)
                else:
                    st.success("✅ Found relevant information!")
                    
                    if len(answer) > 400:
                        sentences = re.split(r'(?<=[.!?])\s+', answer)
                        paragraphs = []
                        current_para = []
                        
                        for i, sentence in enumerate(sentences):
                            current_para.append(sentence)
                            if len(current_para) >= 2 or i == len(sentences) - 1:
                                para_text = ' '.join(current_para)
                                if para_text.strip():
                                    paragraphs.append(para_text.strip())
                                current_para = []
                        
                        for para in paragraphs:
                            st.write(para)
                            if para != paragraphs[-1]:
                                st.write("")
                    else:
                        st.write(answer)
                    
                    word_count = len(answer.split())
                    st.caption(f"📊 Response: {word_count} words from document content")

            if show_eval and original_text and all([short, medium, long]):
                st.subheader("📊 Quality Evaluation")
                
                with st.expander("BERTScore Evaluation Results", expanded=False):
                    try:
                        from rag_query import print_bertscore_evaluation
                        st.info("**BERTScore** measures how well summaries preserve semantic content.")
                        
                        col1, col2, col3 = st.columns(3)
                        summaries_for_eval = [short, medium, long]
                        summary_names = ["Short", "Medium", "Long"]
                        colors = ["🟢", "🔵", "🟣"]
                        
                        for i, (summary, name, color) in enumerate(zip(summaries_for_eval, summary_names, colors)):
                            if summary and len(summary.strip()) > 20:
                                try:
                                    from bert_eval import compute_bertscore
                                    score = compute_bertscore(summary, original_text)
                                    
                                    with [col1, col2, col3][i]:
                                        st.markdown(f"### {color} {name}")
                                        st.metric("Precision", f"{score['Precision']:.3f}")
                                        st.metric("Recall", f"{score['Recall']:.3f}")
                                        st.metric("F1 Score", f"{score['F1']:.3f}")
                                except Exception as e:
                                    with [col1, col2, col3][i]:
                                        st.error(f"Error evaluating {name}: {e}")
                    except ImportError:
                        st.warning("⚠️ BERTScore evaluation requires `pip install bert-score`")
                    except Exception as e:
                        st.error(f"❌ Error during evaluation: {e}")

        else:
            st.error("❌ Failed to generate summaries. Please try again.")

    elif doc_name:
        st.error("❌ Failed to ingest PDF. Please try another file.")

else:
    # --- Welcome Screen ---
    st.markdown("""
    ### Welcome to the Enhanced PDF Summarizer! 🚀
    
    **Key Features:**
    - **🎯 Clean Summaries**: Direct, well-formatted content
    - **⚡ Fast Search**: Find exact sentences instantly
    - **🧠 Smart Caching**: Instant results on re-upload
    
    **How to use:**
    1. **Upload** a PDF document
    2. **Read** automatically generated summaries (Short, Medium, Long)
    """)

    with st.expander("🔧 Performance & Tips"):
        st.markdown("""
        **Supported Files:**
        - PDF documents with extractable text
        - Works best with: Research papers, reports, articles, documentation
        - Recommended: Under 50MB
        
        **Speed Features:**
        - Smart caching for instant re-uploads
        - Parallel processing for summaries
        - Optimized search algorithms
        """)

# --- Footer ---
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray; font-size: 0.8em;'>"
    "Enhanced PDF Summarizer with Exact Text Extraction | "
    "Powered by ChromaDB + Sentence Transformers + Ollama"
    "</div>", 
    unsafe_allow_html=True
)
