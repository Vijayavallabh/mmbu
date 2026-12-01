"""The BAGLS training frame -> video map that the bagls_vf adapter checks BAGLS-VF frames against.

  uv run python -m data_engine.fetch_lists.bagls_training_videos           # writes bagls_training_videos.json beside it
  uv run python -m data_engine.fetch_lists.bagls_training_videos --check   # compares that file with a fresh build

Source: the 'Video Id' field of each BAGLS training frame's .meta JSON (raw/bagls/training/<n>.meta, n = 0..55,749;
registry bagls_glottis, Zenodo 3762320 training.zip, the official training split only). BAGLS-VF (registry bagls_vf) names
every training image 'ID<video>_<k>_img_old_<n>.png'; the adapter keeps a frame only when <n> is a BAGLS training frame and
<video> equals this map's video of <n>, so a frame that is not a BAGLS training frame (e.g. BAGLS test material) is never
used and every frame takes the group of its BAGLS video. The map is committed so the check does not depend on the BAGLS raw
staying on disk (raw release after compaction). Metadata only: no image or mask is read.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

OUT = Path(__file__).with_name("bagls_training_videos.json")
BAGLS_TRAINING = Path("/home/prachh/work/mmbu/raw/bagls/training")
N_FRAMES = 55750


def build(training: Path = BAGLS_TRAINING, n_frames: int = N_FRAMES) -> dict:
    from data_engine.guard import assert_not_quarantined
    assert_not_quarantined(training)
    videos = [int(json.loads((training / f"{n}.meta").read_text())["Video Id"]) for n in range(n_frames)]
    counts = Counter(videos)
    return {"group": "bagls", "source": "raw/bagls/training/<n>.meta field 'Video Id' (BAGLS training.zip, Zenodo 3762320)",
            "frames": n_frames, "videos": len(counts), "frames_per_video": dict(sorted(Counter(counts.values()).items())),
            "video_of_frame": videos}


def main(argv: list[str]) -> int:
    doc = build()
    if "--check" in argv:
        same = json.loads(OUT.read_text()) == json.loads(json.dumps(doc))
        print(f"{OUT.name}: {'matches' if same else 'DIFFERS FROM'} a fresh build")
        return 0 if same else 1
    OUT.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    print(f"{OUT.name}: {doc['frames']} frames, {doc['videos']} videos, frames per video {doc['frames_per_video']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
