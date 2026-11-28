"""Build the EBTC skip list (fetch_config.yaml ebtc.extract.exclude) from the annotation file's split column.

  uv run python -m data_engine.fetch_lists.ebtc_members            # print the exclude block for fetch_config
  uv run python -m data_engine.fetch_lists.ebtc_members --check    # compare it with fetch_config (exit 1 if not equal)

Zenodo 7741476 baldder_tissue_classification.zip [sic] holds the frames of all three official subsets in one folder per
tissue type (baldder_tissue_classification/<HGC|LGC|NST|NTL>/<frame>.png, 1,754 PNGs), the annotation file
baldder_tissue_classification/annotations.csv and a LibreOffice lock file. The split is only a column of the annotation
file ('sub_dataset': train 1,257, val 308, test 189 rows; read in place on 2026-11-28 from the zip's central directory
and that one member, no image byte read). This module reads the same two things and returns the member names of every
'val' and 'test' row: the explicit skip list, so that only the 'train' rows' frames (and the annotation file) are ever
written. The row -> member mapping is data_engine.adapters.custom.ebtc.member_for (37 NST rows name their frame
'..._NST_...' where the archive's file says '..._HLT_...'). Raises if a row has no member or two, if an image member has
no row, or if a name holds a glob character (the list is used as fnmatch patterns).
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

from data_engine.adapters.custom.ebtc import ANNOTATION, ROOT, split_members

ZIP = Path("/home/prachh/work/mmbu/raw/ebtc/_downloads/baldder_tissue_classification.zip")
GUARDS = ["__MACOSX", "*/.DS_Store", ".DS_Store", "*/.~lock.*"]


def from_zip(path: Path = ZIP) -> dict[str, list[str]]:
    """{'train' | 'val' | 'test': sorted member names} from the archive's member names and its annotation file (read in
    place; no other member is read)."""
    with zipfile.ZipFile(path) as z:
        names = [i.filename for i in z.infolist() if not i.is_dir()]
        text = z.read(f"{ROOT}/{ANNOTATION}").decode("utf-8")
    return split_members(text, names)


def skip_list(splits: dict[str, list[str]]) -> list[str]:
    """The member names never written: every frame of a 'val' or 'test' row, sorted."""
    names = sorted(splits["val"] + splits["test"])
    bad = [n for n in names if any(ch in n for ch in "*?[]")]
    if bad:
        raise ValueError(f"member names with glob characters cannot be exclude patterns: {bad[:3]}")
    return names


def yaml_block(splits: dict[str, list[str]]) -> str:
    lines = ["    exclude:"]
    lines += [f'      - "{g}"' for g in GUARDS]
    lines.append(f"      # the {len(splits['val'])} 'val' and {len(splits['test'])} 'test' rows' frames of {ANNOTATION} "
                 "(column sub_dataset), built by fetch_lists/ebtc_members.py")
    lines += [f'      - "{n}"' for n in skip_list(splits)]
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    splits = from_zip()
    if "--check" in argv:
        from data_engine.download import _extract_cfg
        have = [p for p in _extract_cfg("ebtc").get("exclude") or [] if p not in GUARDS]
        want = skip_list(splits)
        print({"fetch_config": len(have), "built": len(want), "equal": have == want})
        return 0 if have == want else 1
    print(yaml_block(splits))
    print({k: len(v) for k, v in splits.items()}, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
