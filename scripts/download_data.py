"""Fetch the MOT17 labels, the preview videos and TrackEval into data/.

    python scripts/download_data.py                # labels, TrackEval, the 4 split videos
    python scripts/download_data.py --no-videos    # enough for scoring

Files that already exist and open correctly are not fetched again.
"""

import argparse
import json
import shutil
import sys
import tarfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LABELS_URL = "https://motchallenge.net/data/MOT17Labels.zip"
VIDEO_URL = "https://motchallenge.net/sequenceVideos/{seq}-FRCNN-raw.webm"
# Pinned, so that everyone scores with the same version.
TRACKEVAL_COMMIT = "12c8791b303e0a0b50f753af204249e622d0281a"
TRACKEVAL_URL = f"https://codeload.github.com/JonathonLuiten/TrackEval/tar.gz/{TRACKEVAL_COMMIT}"


def fetch(url: str, dest: Path) -> None:
    """Download to a temporary name first, so an interrupted download is never mistaken for a good file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (dataset download script)"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, open(part, "wb") as out:
            shutil.copyfileobj(response, out)
    except (urllib.error.URLError, TimeoutError) as error:
        part.unlink(missing_ok=True)
        sys.exit(f"ERROR: could not download {url}: {error}")
    part.rename(dest)
    print(f"  {dest.stat().st_size / 1e6:.1f} MB -> {dest.relative_to(ROOT)}")


def get_labels() -> None:
    archive = DATA / "MOT17Labels.zip"
    if not archive.exists():
        fetch(LABELS_URL, archive)
    if not zipfile.is_zipfile(archive):
        archive.unlink()
        sys.exit("ERROR: MOT17Labels.zip is corrupt. It was deleted; run this script again.")
    target = DATA / "MOT17"
    if not target.exists():
        with zipfile.ZipFile(archive) as z:
            # Only the -FRCNN folders are used.
            z.extractall(target, [n for n in z.namelist() if "-FRCNN/" in n])


def get_trackeval() -> None:
    target = DATA / "TrackEval"
    if target.exists():
        return
    archive = DATA / "TrackEval.tar.gz"
    fetch(TRACKEVAL_URL, archive)
    with tarfile.open(archive) as t:
        t.extractall(DATA, filter="data")
    (DATA / f"TrackEval-{TRACKEVAL_COMMIT}").rename(target)
    archive.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-videos", action="store_true", help="skip the preview videos")
    args = parser.parse_args()
    split = json.loads((ROOT / "configs/sequences.json").read_text())
    get_labels()
    get_trackeval()
    if not args.no_videos:
        for entry in split["tuning"] + split["test"]:
            video = DATA / "videos" / f"{entry['sequence']}-FRCNN-raw.webm"
            if not video.exists():
                fetch(VIDEO_URL.format(seq=entry["sequence"]), video)
    print("done")


if __name__ == "__main__":
    main()
