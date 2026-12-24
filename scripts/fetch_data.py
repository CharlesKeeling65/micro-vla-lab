"""Download pinned OpenVLA demonstrations, no credentials or TensorFlow required."""
import argparse
import concurrent.futures
from pathlib import Path
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "6ce6aaaaabdbe590b1eef5cd29c0d33f14a08551"
HUB = "https://huggingface.co"
DATASET = "openvla/modified_libero_rlds"
TREE = ROOT / "sources" / "openvla-tree.json"

def download(url, dest, check=None):
    dest.parent.mkdir(exist_ok=True, parents=True)
    if dest.is_file() and (check is None or verify(dest, check)):
        return
    temp = dest.with_suffix(dest.suffix + ".part")
    subprocess.run(["curl", "-fsSL", "--retry", "6", "--retry-all-errors", "--retry-delay", "4",
                    "--connect-timeout", "25", "--max-time", "750", url, "-o", str(temp)], check=True)
    if check and not verify(temp, check):
        raise ValueError(f"wrong size/hash {temp}")
    temp.replace(dest)
    print(dest.relative_to(ROOT), dest.stat().st_size, flush=True)

def verify(path, rec):
    if path.stat().st_size != rec["size"]:
        return False
    if rec.get("lfs"):
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == rec["lfs"]["oid"]
    content = path.read_bytes()
    return hashlib.sha1(f"blob {len(content)}\0".encode()+content).hexdigest() == rec["oid"]

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shards", type=int, default=1, help="per suite, 0 = all ~10 GB")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    download(f"{HUB}/api/datasets/{DATASET}/tree/{COMMIT}?recursive=true", TREE)
    rows = [r for r in json.loads(TREE.read_text()) if r["type"] == "file"]
    selected = []
    for r in rows:
        name = r['path']
        if name.startswith('.'):
            continue
        if '.tfrecord-' in name and args.shards and int(name.split("tfrecord-")[1][:5]) >= args.shards:
            continue
        selected.append(r)
    selected.sort(key=lambda r: (r['path'].split("tfrecord-")[-1][:5] if 'tfrecord-' in r['path'] else '', r['path']))
    print(len(selected), 'files, bytes', sum(i["size"] for i in selected),flush=True)
    def fetch(row):
        p = row["path"]
        if ".." in Path(p).parts or Path(p).is_absolute():
            raise ValueError(p)
        download(f"{HUB}/datasets/{DATASET}/resolve/{COMMIT}/{p}", ROOT/'data'/'rlds'/p, row)
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(fetch, selected))

if __name__ == "__main__":
    main()
