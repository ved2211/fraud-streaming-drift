"""Download the Kaggle credit-card fraud dataset using the Kaggle API."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fraud.utils.logging import configure_logging, get_logger  # noqa: E402


def _has_kaggle_credentials() -> bool:
    """Check environment variables or the standard Kaggle credential file."""

    import os

    if os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY"):
        return True

    credential_file = Path.home() / ".kaggle" / "kaggle.json"
    return credential_file.is_file()


def download(dataset: str, destination: Path) -> Path:
    """Download and unzip a Kaggle dataset, with a clear credential error."""

    logger = get_logger(__name__)
    destination.mkdir(parents=True, exist_ok=True)

    if not _has_kaggle_credentials():
        logger.error(
            "Kaggle credentials are missing",
            destination=str(destination),
            required="KAGGLE_USERNAME and KAGGLE_KEY, or ~/.kaggle/kaggle.json",
        )
        raise RuntimeError(
            "Kaggle credentials are missing. Set KAGGLE_USERNAME and KAGGLE_KEY, "
            "or create ~/.kaggle/kaggle.json."
        )

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as exc:
        raise RuntimeError("The Kaggle package is missing. Run 'make setup'.") from exc

    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(dataset, path=str(destination), unzip=True)

    downloaded = destination / "creditcard.csv"
    if not downloaded.is_file():
        raise RuntimeError(
            f"Download completed but {downloaded} was not found. Check the Kaggle dataset contents."
        )

    logger.info("Kaggle dataset downloaded", path=str(downloaded), dataset=dataset)
    return downloaded


def main() -> None:
    """Parse command-line arguments and download the configured dataset."""

    configure_logging()
    parser = argparse.ArgumentParser(description="Download Kaggle credit-card fraud data")
    parser.add_argument("--dataset", default="mlg-ulb/creditcardfraud")
    parser.add_argument("--destination", default=str(PROJECT_ROOT / "data" / "raw"))
    args = parser.parse_args()

    download(args.dataset, Path(args.destination))


if __name__ == "__main__":
    main()
