"""Build the search database and representation store from a document directory."""

import sys
from pathlib import Path

import fire

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cass import CASSBuilder, Document  # noqa: E402


def main(
    docs_dir: str,
    datastore_dir: str,
    context_budget: int = 180,
    encoding_batch_size: int = 32,
):
    source = Path(docs_dir)
    if not source.is_dir():
        raise NotADirectoryError(source)
    paths = sorted(source.glob("*.txt"))
    documents = (
        Document(id=path.name, text=path.read_text(encoding="utf-8")) for path in paths
    )
    artifact_dir = CASSBuilder(
        datastore_dir,
        context_budget=context_budget,
        encoding_batch_size=encoding_batch_size,
    ).build(documents, total_documents=len(paths))
    print(f"CASS store built: {artifact_dir.parent}")


if __name__ == "__main__":
    fire.Fire(main)
