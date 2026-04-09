import os
from pathlib import Path
from bs4 import BeautifulSoup
from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from dotenv import load_dotenv

from bs4 import XMLParsedAsHTMLWarning
import warnings
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

load_dotenv()


def clean_html(filepath: str) -> str:
    """
    Strip all HTML tags from a 10-K filing and return clean text.
    10-K filings are HTML documents — we need raw text for chunking.
    """
    with open(filepath, "r", encoding="utf-8") as f:
        html = f.read()

    soup = BeautifulSoup(html, "lxml")

    # Remove script and style tags — noise we don't want
    for tag in soup(["script", "style", "ix:header"]):
        tag.decompose()

    text = soup.get_text(separator=" ", strip=True)

    # Collapse excessive whitespace
    import re
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def chunk_document(text: str, company: str) -> list:
    """
    Split a large document into chunks using LlamaIndex's SentenceSplitter.
    Each chunk gets metadata so we know which company it came from.
    """
    # Wrap raw text in a LlamaIndex Document object
    document = Document(
        text=text,
        metadata={
            "company": company,
            "source": "SEC 10-K filing"
        }
    )

    # SentenceSplitter respects sentence boundaries — smarter than
    # cutting at fixed character counts
    splitter = SentenceSplitter(
        chunk_size=512,       # tokens per chunk
        chunk_overlap=50      # overlap so context isn't lost at boundaries
    )

    nodes = splitter.get_nodes_from_documents([document])
    print(f"{company}: {len(nodes)} chunks created")
    return nodes


def process_all_filings(filings_dir: str = "./data/filings") -> dict:
    """
    Process every .htm file in the filings directory.
    Returns a dict of company -> list of LlamaIndex nodes.
    """
    filings_path = Path(filings_dir)
    all_nodes = {}

    for filepath in filings_path.glob("*.htm"):
        # Extract company name from filename e.g. apple_10k.htm -> apple
        company = filepath.stem.replace("_10k", "")
        print(f"\nProcessing {company}...")

        text = clean_html(str(filepath))
        print(f"  Cleaned text: {len(text):,} characters")

        nodes = chunk_document(text, company)
        all_nodes[company] = nodes

    return all_nodes


if __name__ == "__main__":
    all_nodes = process_all_filings()

    print("\nSummary:")
    for company, nodes in all_nodes.items():
        print(f"  {company}: {len(nodes)} chunks ready for embedding")