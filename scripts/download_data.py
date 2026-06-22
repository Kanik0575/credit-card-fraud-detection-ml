"""Download the public ULB fraud dataset and verify its exact contents."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
DESTINATION = Path("data/raw/creditcard.csv")


def main() -> None:
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL}")
    urllib.request.urlretrieve(URL, DESTINATION)
    digest = hashlib.sha256(DESTINATION.read_bytes()).hexdigest()
    if digest != SHA256:
        DESTINATION.unlink(missing_ok=True)
        raise RuntimeError(f"Checksum mismatch: expected {SHA256}, received {digest}")
    print(f"Verified {DESTINATION} ({DESTINATION.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

