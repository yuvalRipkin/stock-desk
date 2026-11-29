"""Data locations and the filing manifest, shared by the fetch script, ingestion and evals.

Paths are resolved from the repository root, so commands work from any directory.
"""

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
PDF_DIR = DATA_DIR / "pdfs"
QUESTIONS_FILE = DATA_DIR / "financebench_open_source.jsonl"
MANIFEST = ROOT / "data_manifest.txt"  # dev split: the filings used for tuning
TEST_MANIFEST = ROOT / "data_manifest_test.txt"  # test split: every other FinanceBench filing
SPLITS = ("dev", "test", "all")

# FinanceBench is fetched from this commit (2024-12-03; the data every result in results/ used),
# so an upstream change can't silently alter questions, gold answers or PDFs.
FINANCEBENCH_COMMIT = "cc39aeb4afdf33909ee1412188bf89035950c2eb"
# sha256 of the question files at that commit; fetch_data checks downloads against them
DATASET_SHA256 = {
    "financebench_open_source.jsonl": (
        "a5a2aa673e573e55675fc3c0f9aa38c1cf59d2abc91edb077534f71f10a71877"
    ),
    "financebench_document_information.jsonl": (
        "1c69127783879de8cdadb159d2181f39bc3123b8e0ebf74031c3969d69189575"
    ),
}


def file_sha256(path: Path) -> str | None:
    """Hex sha256 of a file, or None if it does not exist."""
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            digest.update(block)
    return digest.hexdigest()


def dataset_info() -> dict[str, str | None]:
    """The pinned FinanceBench commit and the questions file's sha256, for results files."""
    return {
        "financebench_commit": FINANCEBENCH_COMMIT,
        "questions_sha256": file_sha256(QUESTIONS_FILE),
    }


def read_manifest(path: Path = MANIFEST) -> list[str]:
    """Return the doc_names listed in the manifest, ignoring blank lines and # comments."""
    names: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        name = line.split("#", 1)[0].strip()
        if name:
            names.append(name)
    return names


def split_doc_names(split: str) -> list[str]:
    """The filings of a split: dev (data_manifest.txt), test (data_manifest_test.txt) or all."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    if split != "dev" and not TEST_MANIFEST.exists():
        raise FileNotFoundError(
            f"{TEST_MANIFEST.name} not found; run `make fetch SPLIT=test` to create it"
        )
    dev = read_manifest() if split in ("dev", "all") else []
    test = read_manifest(TEST_MANIFEST) if split in ("test", "all") else []
    return [*dev, *test]
