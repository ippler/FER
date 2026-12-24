"""Fetch the exact public checkpoint committed by ippler/FER and verify Git blobs."""
from __future__ import annotations
import hashlib
import os
from pathlib import Path
from urllib.request import urlopen

BASE = "https://raw.githubusercontent.com/ippler/FER/master/ckpt/"
FILES = {
    "checkpoint": (95, "7f904ca25975dc31741d4eda87df75c278abe42c"),
    "emotion_model-30001.index": (1107, "95f055602081937abb72767a1971f43313796c47"),
    "emotion_model-30001.data-00000-of-00001": (43838300, "d3fe90984ec920832121a423347723dbadd14238"),
    "emotion_model-30001.meta": (80882, "d6ae3a80dd01ee0c01b29e7f9fa76f3d9d494ba5"),
}

def git_blob_sha(data: bytes) -> str:
    header = f"blob {len(data)}\\0".encode()
    return hashlib.sha1(header + data).hexdigest()

def main() -> None:
    target = Path(os.getenv("FER_CHECKPOINT_DIR", Path(__file__).parent / "ckpt"))
    target.mkdir(parents=True, exist_ok=True)
    for name, (expected_size, expected_sha) in FILES.items():
        path = target / name
        if path.exists() and path.stat().st_size == expected_size and git_blob_sha(path.read_bytes()) == expected_sha:
            print(f"Verified existing {name}")
            continue
        print(f"Downloading {name} ({expected_size:,} bytes)")
        with urlopen(BASE + name, timeout=180) as response:
            data = response.read()
        if len(data) != expected_size or git_blob_sha(data) != expected_sha:
            raise RuntimeError(f"Integrity check failed for {name}")
        path.write_bytes(data)
        print(f"Verified {name}")

if __name__ == "__main__":
    main()
