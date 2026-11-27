"""Build the Red Lesion Endoscopy member list (fetch_config.yaml red_lesion_endoscopy.extract.include_from).

  uv run python -m data_engine.fetch_lists.red_lesion_endoscopy_members     # writes red_lesion_endoscopy_members.json

dataset.zip (INESC TEC research data record nis-2018-003; registry red_lesion_endoscopy, its one download ref) holds
(central directory read 2026-11-26: 7,194 entries = 4 folder entries + 7,190 files):
  Set 1/A/Set1_<n>.<ext>   3,295 frames, n = 1..3295 without gaps: .png for 1-2108, .jpg for 2109-2827, .bmp for 2828-3295
  Set 1/B/Set1_<n>.<ext>   3,295 masks, the same names and extensions as the frames
  Set 2/Set2_<n>.png       600 frames, n = 1..600: the paper's evaluation sequence (official TEST material), never listed
Every member is encrypted with traditional PKWARE encryption (ZipCrypto); the record page publishes the password, which
fetch_config red_lesion_endoscopy.extract.zip_password passes to the range fetch (fetchers.zipcrypto_opener).
Only the end records and the central directory of the approved archive are read here: HTTP range requests through the
ledger gate, no member data, after a check that the archive size equals the registered bytes. The list holds the 6,590
files of 'Set 1/'. A member outside this layout, a frame number with a gap or the wrong extension for its format block,
a mask without its frame (or the reverse), a Set 2 count other than 600, or a listed member that matches fetch_config
red_lesion_endoscopy.extract.exclude raises (layout drift). With extract.range_members, data_engine.download streams
only the listed members (fetchers.remote_zip_members), so no byte of 'Set 2/' is transferred, nothing of it is decrypted,
and the zip itself is never stored.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

OUT = Path(__file__).with_name("red_lesion_endoscopy_members.json")
ENTRY = "red_lesion_endoscopy"
GROUP = "red_lesion_endoscopy"
N_SET1 = 3295
N_SET2 = 600
FORMAT_BLOCKS = {"png": (1, 2108), "jpg": (2109, 2827), "bmp": (2828, 3295)}   # registry adapter_args.format_blocks
SET1 = re.compile(r"^Set 1/(?P<sub>A|B)/Set1_(?P<n>[1-9]\d*)\.(?P<ext>png|jpg|bmp)$")
SET2 = re.compile(r"^Set 2/Set2_(?P<n>[1-9]\d*)\.png$")
FOLDERS = {"Set 1/", "Set 1/A/", "Set 1/B/", "Set 2/"}


def block_of(n: int) -> str:
    """The format block ('png' | 'jpg' | 'bmp') of Set 1 frame number n."""
    for ext, (lo, hi) in FORMAT_BLOCKS.items():
        if lo <= n <= hi:
            return ext
    raise ValueError(f"Set1_{n}: outside 1..{N_SET1}")


def select(names: list[str]) -> tuple[list[str], dict]:
    """(sorted kept members, counts): every 'Set 1/' frame and mask. Raises ValueError on any member outside the layout,
    on gaps, duplicates or wrong extensions, on a frame without its mask (or the reverse), and on a Set 2 count other than
    N_SET2. Set 2 members are counted from their names only and never selected."""
    keep, counts = [], Counter()
    seen: dict[str, dict[int, str]] = {"A": {}, "B": {}}
    set2 = set()
    for name in names:
        if name in FOLDERS:
            continue
        m = SET1.match(name)
        if m:
            n, ext, sub = int(m["n"]), m["ext"], m["sub"]
            if block_of(n) != ext:
                raise ValueError(f"{name!r}: the {block_of(n)} block holds frames {FORMAT_BLOCKS[block_of(n)]}")
            if n in seen[sub]:
                raise ValueError(f"duplicate member number {name!r}")
            seen[sub][n] = name
            counts[f"set1_{'frames' if sub == 'A' else 'masks'}_{ext}"] += 1
            keep.append(name)
            continue
        m = SET2.match(name)
        if m:
            set2.add(int(m["n"]))
            counts["set2_frames_never_listed"] += 1
            continue
        raise ValueError(f"unexpected member {name!r}")
    for sub in ("A", "B"):
        if sorted(seen[sub]) != list(range(1, N_SET1 + 1)):
            raise ValueError(f"Set 1/{sub}: {len(seen[sub])} files, expected Set1_1..Set1_{N_SET1} without gaps")
    if {n: name.split("/", 2)[2] for n, name in seen["A"].items()} != \
            {n: name.split("/", 2)[2] for n, name in seen["B"].items()}:
        raise ValueError("frame and mask file names differ")
    if sorted(set2) != list(range(1, N_SET2 + 1)):
        raise ValueError(f"Set 2: {len(set2)} frames, expected Set2_1..Set2_{N_SET2}")
    if any(not n.startswith("Set 1/") for n in keep):
        raise ValueError("a member outside 'Set 1/' was selected")
    return sorted(keep), dict(sorted(counts.items()))


def excluded(name: str, exclude) -> bool:
    """Same matching as data_engine.download extract excludes: a glob also covers everything below it."""
    name = name.lstrip("/")
    return any(fnmatch.fnmatch(name, p) or fnmatch.fnmatch(name, p.rstrip("/") + "/*") for p in exclude)


def config_exclude() -> list[str]:
    from data_engine.fetchers import load_config
    return list(((load_config().get(GROUP) or {}).get("extract") or {}).get("exclude") or [])


def build() -> dict:
    from data_engine.fetchers import _http_size, _pinned_range, _RangeFile
    from data_engine.registry.ledger import assert_download_allowed, load_entries
    entry = load_entries()[ENTRY]
    (ref,) = entry["source"]["download"]
    url = str(ref["ref"])
    assert_download_allowed(ENTRY, url)
    size = _http_size(url)
    if size != int(ref["bytes"]):
        raise SystemExit(f"{url}: {size} bytes, registered {ref['bytes']}: not listing a different file")
    with zipfile.ZipFile(_RangeFile(size, _pinned_range(url))) as z:
        infos = z.infolist()
    names = [i.filename for i in infos]
    keep, counts = select(names)
    hit = [n for n in keep if excluded(n, config_exclude())]
    if hit:
        raise SystemExit(f"{len(hit)} listed members match {GROUP}.extract.exclude, e.g. {hit[:3]}")
    by = {i.filename: i for i in infos}
    files = [i for i in infos if not i.is_dir()]
    return {"group": GROUP, "source": url, "archive_bytes": size, "archive_members": len(names),
            "archive_files": len(files),
            "encryption": {"zipcrypto_flag_files": sum(i.flag_bits & 1 for i in files),
                           "methods": dict(Counter(str(i.compress_type) for i in files))},
            "rule": "Set 1/A/Set1_<n>.<ext> and Set 1/B/Set1_<n>.<ext>, n = 1..3295 (png 1-2108, jpg 2109-2827, "
                    "bmp 2828-3295); no member of Set 2/",
            "counts": counts, "n_members": len(keep), "compressed_bytes": sum(by[n].compress_size for n in keep),
            "uncompressed_bytes": sum(by[n].file_size for n in keep),
            "sha256_of_names": hashlib.sha256("\n".join(keep).encode()).hexdigest(), "members": keep}


def main() -> int:
    data = build()
    OUT.write_text(json.dumps(data, indent=0) + "\n")
    print(json.dumps({k: v for k, v in data.items() if k != "members"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
