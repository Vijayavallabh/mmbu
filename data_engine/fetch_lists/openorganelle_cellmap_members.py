"""Build the OpenOrganelle / CellMap member list (fetch_config.yaml openorganelle_cellmap.extract.include_from) for the
registry entries openorganelle_cosem_human_cells and openorganelle_cosem_mouse_tissue (one download group), after their
ledger rows are approved.

  uv run python -m data_engine.fetch_lists.openorganelle_cellmap_members    # writes openorganelle_cellmap_members.json

Read: only the end records and the central directory of csc-zipped-data/matched_res_no_pad.zip (the entries' one download
ref; the ledger gate is checked first), by HTTP range requests: member names, sizes and CRC-32s, no member data.
Selected, for every crop of both entries' adapter_args.crops (geometry registered from the release's zarr metadata):
  <P>/<ds>/<ds>.zarr/recon-1/em/fibsem-uint8/.zattrs and <raw_scale>/.zarray, and the EM chunks <raw_scale>/<z>/<y>/<x>
  that overlap the crop (raw_start .. raw_start + shape, chunk shape raw_chunks); chunks absent from the zip are fill
  <P>/<ds>/<ds>.zarr/recon-1/labels/groundtruth/crop<n>/<class>/.zattrs and every member below <class>/<label_scale>/
  for each registered class of the crop
Never selected: other crops, other classes, other scale levels. The selection's name digest must equal both entries'
adapter_args.group_members_sha256 (the selection read at registration, 2026-12-04, from the central directory).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

OUT = Path(__file__).with_name("openorganelle_cellmap_members.json")
ENTRIES = ("openorganelle_cosem_human_cells", "openorganelle_cosem_mouse_tissue")
P = "data_matched_res_no_pad"


def select(names: set[str], crops: dict[str, dict]) -> list[str]:
    keep = set()
    for crop, c in sorted(crops.items()):
        ds, rs, ls = c["dataset"], c["raw_scale"], c["label_scale"]
        em = f"{P}/{ds}/{ds}.zarr/recon-1/em/fibsem-uint8/"
        for meta in (em + ".zattrs", f"{em}{rs}/.zarray"):
            if meta not in names:
                raise ValueError(f"{meta} not in the archive")
            keep.add(meta)
        st, sh, ch = c["raw_start"], c["shape"], c["raw_chunks"]
        for z in range(st[0] // ch[0], (st[0] + sh[0] - 1) // ch[0] + 1):
            for y in range(st[1] // ch[1], (st[1] + sh[1] - 1) // ch[1] + 1):
                for x in range(st[2] // ch[2], (st[2] + sh[2] - 1) // ch[2] + 1):
                    n = f"{em}{rs}/{z}/{y}/{x}"
                    if n in names:
                        keep.add(n)
        lab = f"{P}/{ds}/{ds}.zarr/recon-1/labels/groundtruth/crop{crop}/"
        for cls in c["classes"]:
            level = [n for n in names if n.startswith(f"{lab}{cls}/{ls}/") and not n.endswith("/")]   # no folder entries
            if f"{lab}{cls}/{ls}/.zarray" not in level or f"{lab}{cls}/.zattrs" not in names:
                raise ValueError(f"crop{crop}/{cls}/{ls} is not in the archive")
            keep.update(level)
            keep.add(f"{lab}{cls}/.zattrs")
    return sorted(keep)


def build() -> dict:
    import zipfile
    from data_engine.fetchers import _http_size, _pinned_range, _RangeFile
    from data_engine.registry.ledger import assert_download_allowed, load_entries
    entries = load_entries()
    urls = {str(entries[e]["source"]["download"][0]["ref"]) for e in ENTRIES}
    if len(urls) != 1:
        raise SystemExit(f"the entries name different refs: {urls}")
    url = urls.pop()
    for e in ENTRIES:
        assert_download_allowed(e, url)
    crops = {}
    for e in ENTRIES:
        crops.update({str(k): v for k, v in entries[e]["adapter_args"]["crops"].items()})
    size = _http_size(url)
    with zipfile.ZipFile(_RangeFile(size, _pinned_range(url))) as z:
        names = {i.filename for i in z.infolist()}
    keep = select(names, crops)
    digest = hashlib.sha256("\n".join(keep).encode()).hexdigest()
    for e in ENTRIES:
        if digest != entries[e]["adapter_args"]["group_members_sha256"]:
            raise SystemExit(f"selected members' digest {digest} differs from {e}'s group_members_sha256")
    return {"entries": list(ENTRIES), "source": {"url": url, "archive_bytes": size, "archive_members": len(names)},
            "rule": "per registered crop: EM .zattrs, the raw level's .zarray and the chunks overlapping the crop; each "
                    "registered class's .zattrs and its label level", "n_members": len(keep), "sha256_of_names": digest,
            "members": keep}


def main() -> int:
    data = build()
    OUT.write_text(json.dumps(data, indent=0) + "\n")
    print(json.dumps({k: v for k, v in data.items() if k != "members"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
