"""Fetch a patient-level subset of autoPET-III-Lite (FDG PET with expert tumour masks) without the 29 GB archives.

Source: huggingface.co/datasets/YongchengYAO/autoPET-III-Lite (CC BY-NC 4.0), an unchanged re-packaging of the
autoPET-III training data (Gatidis S et al., Sci Data 2022; TCIA FDG-PET-CT-Lesions). Only studies with at least one
tumour voxel are included in that release. Members of Images-PET.zip / Images-CT.zip are read with HTTP range
requests (zip central directory -> one member at a time), one FDG study per patient, patients in a fixed seeded
order, so re-runs resume and the subset is reproducible.

Run: backend/.venv/bin/python scripts/fetch_autopet3_lite.py --patients 200 [--ct] [--workers 4]
"""

from __future__ import annotations

import argparse
import io
import random
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

BASE = "https://huggingface.co/datasets/YongchengYAO/autoPET-III-Lite/resolve/main/"
OUT = Path(__file__).resolve().parents[1] / "data" / "datasets" / "autopet3_lite"


class RangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file (HTTP Range), enough for zipfile."""

    def __init__(self, url: str):
        self.s = requests.Session()
        r = self.s.head(url, allow_redirects=True, timeout=60)
        r.raise_for_status()
        self.url, self.size, self.pos = r.url, int(r.headers["Content-Length"]), 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n: int = -1) -> bytes:
        end = self.size if n is None or n < 0 else min(self.size, self.pos + n)
        if end <= self.pos:
            return b""
        for attempt in range(5):
            try:
                r = self.s.get(self.url, headers={"Range": f"bytes={self.pos}-{end - 1}"}, timeout=600)
                r.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 4:
                    raise
        self.pos += len(r.content)
        return r.content


def fetch(zip_name: str, members: list[str], dest: Path, workers: int) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    todo = [m for m in members if not (dest / Path(m).name).exists()]
    print(zip_name, len(members) - len(todo), "present,", len(todo), "to fetch", flush=True)

    def one(m: str) -> None:
        z = zipfile.ZipFile(RangeFile(BASE + zip_name))  # one connection per worker task
        part = dest / (Path(m).name + ".part")
        with z.open(m) as src, open(part, "wb") as f:
            while chunk := src.read(8 << 20):
                f.write(chunk)
        part.rename(dest / Path(m).name)
        print("ok", Path(m).name, flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", type=int, default=200)
    ap.add_argument("--ct", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    masks = zipfile.ZipFile(OUT / "Masks.zip")
    by_patient: dict[str, str] = {}
    for n in sorted(masks.namelist()):
        m = re.match(r"Masks/(fdg_[0-9a-f]+)_", n)
        if m:
            by_patient.setdefault(m.group(1), Path(n).name)  # first (earliest-sorted) study per patient
    pats = sorted(by_patient)
    random.Random(20261121).shuffle(pats)
    chosen = [by_patient[p] for p in pats[: a.patients]]
    (OUT / "Masks").mkdir(exist_ok=True)
    for c in chosen:
        if not (OUT / "Masks" / c).exists():
            (OUT / "Masks" / c).write_bytes(masks.read("Masks/" + c))
    names = zipfile.ZipFile(RangeFile(BASE + "Images-PET.zip")).namelist()
    stem = lambda n: re.sub(r"_000[01]\.nii\.gz$", ".nii.gz", Path(n).name)  # noqa: E731 - PET _0001, CT _0000
    lookup = {stem(n): n for n in names}
    missing = [c for c in chosen if c not in lookup]
    assert not missing, missing[:3]
    fetch("Images-PET.zip", [lookup[c] for c in chosen], OUT / "Images-PET", a.workers)
    if a.ct:
        ct = {stem(n): n for n in zipfile.ZipFile(RangeFile(BASE + "Images-CT.zip")).namelist()}
        fetch("Images-CT.zip", [ct[c] for c in chosen], OUT / "Images-CT", a.workers)


if __name__ == "__main__":
    main()
