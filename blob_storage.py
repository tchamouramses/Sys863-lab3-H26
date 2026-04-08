"""
Azure Blob Storage utility
--------------------------
Downloads the training CSV from Azure Blob Storage into data/Crop_recommendationV2.csv,
replacing the file if it already exists.
"""

import logging

from azure.core.exceptions import AzureError
from azure.storage.blob import BlobServiceClient

from config import (
    AZURE_ACCOUNT_KEY,
    AZURE_ACCOUNT_NAME,
    AZURE_BLOB_NAME,
    AZURE_CONTAINER_NAME,
    CSV_LOCAL_PATH,
)

logger = logging.getLogger(__name__)


def download_csv_from_blob() -> None:
    """Download the CSV blob and save it to CSV_LOCAL_PATH."""
    if not all([AZURE_ACCOUNT_NAME, AZURE_ACCOUNT_KEY, AZURE_CONTAINER_NAME, AZURE_BLOB_NAME]):
        logger.warning(
            "Azure Blob Storage credentials are not fully configured. "
            "Skipping CSV download."
        )
        return

    account_url = f"https://{AZURE_ACCOUNT_NAME}.blob.core.windows.net"
    try:
        service_client = BlobServiceClient(
            account_url=account_url,
            credential=AZURE_ACCOUNT_KEY,
        )
        blob_client = service_client.get_blob_client(
            container=AZURE_CONTAINER_NAME,
            blob=AZURE_BLOB_NAME,
        )

        CSV_LOCAL_PATH.parent.mkdir(parents=True, exist_ok=True)

        with open(CSV_LOCAL_PATH, "wb") as f:
            stream = blob_client.download_blob()
            stream.readinto(f)

        logger.info("CSV downloaded from blob → %s", CSV_LOCAL_PATH)

    except AzureError as exc:
        logger.error("Failed to download CSV from Azure Blob Storage: %s", exc)
        raise
