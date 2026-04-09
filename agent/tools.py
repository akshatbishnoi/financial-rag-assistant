import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain.tools import tool
from agent.retriever import retrieve, format_context


@tool
def search_single_company(query: str, company: str) -> str:
    """
    Search SEC 10-K filings for a single company.
    Use this when the question is about one specific company.
    Company must be one of: apple, microsoft, jpmorgan, goldman_sachs
    """
    chunks = retrieve(query=query, company=company, n_results=5)
    if not chunks:
        return f"No relevant information found for {company}."
    return format_context(chunks)


@tool
def compare_companies(query: str, company_a: str, company_b: str) -> str:
    """
    Compare two companies on a specific topic using their 10-K filings.
    Use this when the question asks to compare or contrast two companies.
    Companies must be from: apple, microsoft, jpmorgan, goldman_sachs
    """
    chunks_a = retrieve(query=query, company=company_a, n_results=3)
    chunks_b = retrieve(query=query, company=company_b, n_results=3)

    if not chunks_a and not chunks_b:
        return "No relevant information found for either company."

    result = f"=== {company_a.upper()} ===\n"
    result += format_context(chunks_a)
    result += f"\n\n=== {company_b.upper()} ===\n"
    result += format_context(chunks_b)

    return result


@tool
def search_all_companies(query: str) -> str:
    """
    Search across all company filings simultaneously.
    Use this when the question is general or mentions all companies.
    """
    chunks = retrieve(query=query, company=None, n_results=6)
    if not chunks:
        return "No relevant information found."
    return format_context(chunks)


# List of tools the agent can use
TOOLS = [search_single_company, compare_companies, search_all_companies]