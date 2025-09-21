import pdfplumber
import os

def load_pdf(file_path):
    """
    Extract text from a single PDF file.
    Args:
        file_path (str): path to the PDF
    Returns:
        str: all extracted text
    """
    text = ""
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text


def load_pdfs_from_folder(folder_path):
    """
    Extract text from all PDFs in a folder.
    Args:
        folder_path (str): folder containing PDF files
    Returns:
        dict: {filename: text}
    """
    pdf_texts = {}
    for file_name in os.listdir(folder_path):
        if file_name.endswith(".pdf"):
            full_path = os.path.join(folder_path, file_name)
            pdf_texts[file_name] = load_pdf(full_path)
    return pdf_texts


if __name__ == "__main__":
    # Example usage: load all PDFs from ../data/
    folder = "data"
    texts = load_pdfs_from_folder(folder)

    for name, content in texts.items():
        print(f"Extracted {len(content)} characters from {name}")
        