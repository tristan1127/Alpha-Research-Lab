"""JSON and file helpers for the offline demo."""
import os
import hashlib
import json
from pathlib import Path


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def encoded(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                       separators=(",", ":")) + "\n").encode()


def save_json(path, value):
    """Immutable publication; an identical repeat is harmless."""
    save_bytes(path, encoded(value))


def save_bytes(path, blob):
    path = Path(path)
    if path.exists():
        if path.read_bytes() != blob:
            raise FileExistsError(f"Refusing to replace {path}")
        return
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(blob)
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
