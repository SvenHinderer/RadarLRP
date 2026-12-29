"""Downloads the RadarLRP dataset from Zenodo and unpacks it in the data
folder (DATA_DIR of src/indoor_positioning/config.py).

    python data/download_data.py                 # all archives
    python data/download_data.py --list          # sizes of the archives
    python data/download_data.py demo pso        # only demo* and pso*

The archive <a>__<b>.zip holds the folder <a>/<b>/.
Archives whose folder exists are skipped, unless their zip file is still
there (--keep, or an interrupted call): it is unpacked again and overwrites
the files of the folder. --force gets the archives whose folder exists as
well and overwrites their files. The zip files are deleted after unpacking
(--keep keeps them).
"""
import argparse
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

from indoor_positioning.config import DATA_DIR

RECORD = "25629710"  # Zenodo record id of the dataset (DOI 10.5281/zenodo.25629710)
API = f"https://zenodo.org/api/records/{RECORD}"


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def download(url, path, size):
    part = path.with_name(path.name + ".part")
    with urllib.request.urlopen(url) as r, open(part, "wb") as f:
        while block := r.read(1 << 22):
            f.write(block)
            print(f"\r  {f.tell() / 1e9:.2f} of {size / 1e9:.2f} GB", end="", flush=True)
    print()
    part.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("prefixes", nargs="*", help="name prefixes of the archives to get (default: all)")
    p.add_argument("--list", action="store_true", help="list the archives and exit")
    p.add_argument("--keep", action="store_true", help="keep the zip files after unpacking")
    p.add_argument("--force", action="store_true", help="also get the archives whose folder exists, overwrites their files")
    p.add_argument("--dest", type=Path, default=Path(DATA_DIR), help="data folder (default: DATA_DIR of config.py)")
    args = p.parse_args()

    with urllib.request.urlopen(API) as r:
        files = [f for f in json.load(r)["files"] if f["key"].endswith(".zip")]
    for prefix in args.prefixes:
        if not any(f["key"].startswith(prefix) for f in files):
            raise SystemExit(f"no archive of the record starts with {prefix}")
    files = [f for f in files if f["key"].startswith(tuple(args.prefixes or [""]))]
    if args.list:
        for f in files:
            print(f"{f['size'] / 1e9:7.2f} GB  {f['key']}")
        print(f"{sum(f['size'] for f in files) / 1e9:7.2f} GB  total")
        return

    args.dest.mkdir(parents=True, exist_ok=True)
    for f in files:
        key, archive = f["key"], args.dest / f["key"]
        folder = args.dest / key.removesuffix(".zip").replace("__", "/")
        if folder.exists() and not archive.exists() and not args.force:
            print(f"{key}: {folder} exists, skipped (--force gets it anyway)")
            continue
        checksum = f["checksum"].split(":")[-1]
        if not (archive.exists() and md5(archive) == checksum):
            print(f"{key}: downloading")
            download(f"{API}/files/{key}/content", archive, f["size"])
            if md5(archive) != checksum:
                archive.unlink()
                raise SystemExit(f"{key}: checksum mismatch, run the script again")
        print(f"{key}: unpacking")
        with zipfile.ZipFile(archive) as z:
            z.extractall(args.dest)
        if not args.keep:
            archive.unlink()


if __name__ == "__main__":
    main()
