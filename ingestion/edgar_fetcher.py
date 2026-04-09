import os
import requests
import json
from dotenv import load_dotenv

load_dotenv()

USER_AGENT = os.getenv("SEC_USER_AGENT")

HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept-Encoding": "gzip, deflate",
    "Host": "data.sec.gov"
}

# Map of company name to CIK number (SEC's internal company ID)
COMPANY_CIK_MAP = {
    "apple": "0000320193",
    "microsoft": "0000789019",
    "jpmorgan": "0000019617",
    "goldman_sachs": "0000886982"
}


def get_latest_10k_url(cik: str) -> str:
    """
    Given a CIK, hit the SEC submissions API and find the
    most recent 10-K filing URL.
    """
    # Pad CIK to 10 digits as SEC requires
    cik_padded = cik.zfill(10)
    url = f"https://data.sec.gov/submissions/CIK{cik_padded}.json"

    response = requests.get(url, headers=HEADERS)
    response.raise_for_status()

    data = response.json()
    filings = data["filings"]["recent"]

    # Walk through recent filings and find the first 10-K
    for i, form in enumerate(filings["form"]):
        if form == "10-K":
            accession_raw = filings["accessionNumber"][i]
            accession = accession_raw.replace("-", "")
            primary_doc = filings["primaryDocument"][i]
            url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{primary_doc}"
            return url

    raise ValueError(f"No 10-K found for CIK {cik}")


def download_10k(company: str, save_dir: str = "./data/filings") -> str:
    """
    Download the 10-K filing for a given company and save it locally.
    Returns the path to the saved file.
    """
    if company not in COMPANY_CIK_MAP:
        raise ValueError(f"Company '{company}' not in map. Add its CIK to COMPANY_CIK_MAP.")

    cik = COMPANY_CIK_MAP[company]
    print(f"Fetching 10-K URL for {company} (CIK: {cik})...")

    filing_url = get_latest_10k_url(cik)
    print(f"Found filing: {filing_url}")

    # Download the actual document
    response = requests.get(filing_url, headers={
        "User-Agent": USER_AGENT
    })
    response.raise_for_status()

    # Save locally
    os.makedirs(save_dir, exist_ok=True)
    filename = f"{company}_10k.htm"
    filepath = os.path.join(save_dir, filename)

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(response.text)

    print(f"Saved to {filepath} ({len(response.text):,} characters)")
    return filepath


def download_all(companies: list = None) -> dict:
    """
    Download 10-Ks for a list of companies.
    Defaults to all companies in COMPANY_CIK_MAP.
    """
    if companies is None:
        companies = list(COMPANY_CIK_MAP.keys())

    results = {}
    for company in companies:
        try:
            path = download_10k(company)
            results[company] = {"status": "success", "path": path}
        except Exception as e:
            print(f"Failed to fetch {company}: {e}")
            results[company] = {"status": "failed", "error": str(e)}

    return results


if __name__ == "__main__":
    # Test with just Apple first
    results = download_all(["apple", "microsoft"])
    print("\nResults:")
    print(json.dumps(results, indent=2))