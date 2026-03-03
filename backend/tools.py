import arxiv
import PyPDF2
import os
import re
from config import PDF_STORAGE

def extract_arxiv_id(url: str) -> str:
    match = re.search(r'(\d+\.\d+)', url)
    return match.group(1) if match else url.split('/')[-1]

def download_paper(arxiv_id: str) -> str:
    search = arxiv.Search(id_list=[arxiv_id])
    paper = next(search.results())
    filename = f"{arxiv_id}.pdf"
    filepath = os.path.join(PDF_STORAGE, filename)
    if not os.path.exists(filepath):
        paper.download_pdf(filename=filepath)
    return filepath

def extract_text(pdf_path: str) -> str:
    text = ""
    with open(pdf_path, 'rb') as file:
        reader = PyPDF2.PdfReader(file)
        for page in reader.pages[:8]:
            text += page.extract_text()
    return text

def find_section(text: str, section_title: str) -> str:
    lines = text.split('\n')
    for i, line in enumerate(lines):
        if section_title.lower() in line.lower():
            return '\n'.join(lines[i:i+30])
    return text[:1000]