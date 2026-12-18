"""Integrity checks and atomic per-file publication."""

import hashlib
import json
import os
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

REFERENCE = Path(__file__).parent / "reference"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checksums(name: str) -> dict[str, str]:
    return {
        path: digest
        for digest, path in (
            line.split("  ", 1) for line in (REFERENCE / name).read_text().splitlines()
        )
    }


def check_file(path: Path, expected: str) -> None:
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"{path}: SHA-256 {actual}, expected {expected}")


def record_hashes(manifest: Path, names: Iterable[str]) -> None:
    digests = {name: sha256(manifest.parent / name) for name in names}
    with atomic_output(manifest) as out:
        out.write_text(json.dumps(digests, indent=2) + "\n")


def verify_hashes(manifest: Path) -> None:
    for name, digest in json.loads(manifest.read_text()).items():
        check_file(manifest.parent / name, digest)


@contextmanager
def atomic_output(path: Path, expected: str | None = None) -> Iterator[Path]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temp = Path(stream.name)
    try:
        yield temp
        if expected:
            check_file(temp, expected)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
