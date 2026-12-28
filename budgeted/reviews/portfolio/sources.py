"""Fetch pinned native tokenizers and safe tensor shards from the official model hub."""

import argparse
import hashlib
import json
import re
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

from ...io import check, checked, dump, read, sha

MODELS = {
    "q7": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
    "q05": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
    "m7": ("mistralai/Mistral-7B-Instruct-v0.3", "c170c708c41dac9275d15a8fff4eca08d52bab71"),
    "olmo": ("allenai/OLMo-2-1124-7B-Instruct", "470b1fba1ae01581f270116362ee4aa1b97f4c84"),
}
META = {"config.json", "generation_config.json", "tokenizer_config.json",
        "tokenizer.json", "special_tokens_map.json", "model.safetensors.index.json"}


class HubRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urlparse(newurl)
        check(url.scheme == "https" and (url.hostname == "huggingface.co" or
              url.hostname.endswith((".huggingface.co", ".hf.co"))), "Non-hub redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(key, root, metadata=False):
    name, rev = MODELS[key]
    base = root / key
    base.mkdir(exist_ok=True, parents=True)
    hub = urllib.request.build_opener(HubRedirect())
    url = f"https://huggingface.co/api/models/{name}/revision/{rev}?blobs=true"
    with hub.open(url, timeout=60) as response:
        meta = json.load(response)
    check(meta["sha"] == rev, "Wrong hub revision")
    files = {x["rfilename"]: x for x in meta["siblings"]}
    names = sorted(META & files.keys())
    check({"tokenizer.json", "config.json", "generation_config.json"} <= set(names), "Metadata")
    shards = sorted(k for k in files if re.fullmatch(r"model(-\d{5}-of-\d{5})?\.safetensors", k))
    check(shards, "No safe weights")
    lock = {"repo": name, "revision": rev, "files": {}}
    for file in names + ([] if metadata else shards):
        rec = files[file]
        path = base / file
        size = rec["size"]
        part = path.with_suffix(path.suffix + ".part")
        url = f"https://huggingface.co/{name}/resolve/{rev}/{file}"
        print(key, file, size, flush=True)
        for attempt in range(3):
            try:
                if not path.is_file():
                    offset = part.stat().st_size if part.exists() else 0
                    if offset != size:
                        headers = {"Range": f"bytes={offset}-"} if offset else {}
                        with hub.open(urllib.request.Request(url, headers=headers), timeout=120) as r:
                            if r.status == 206:
                                check(r.headers["Content-Range"].startswith(f"bytes {offset}-"), "Range")
                            with part.open("ab" if r.status == 206 else "wb") as f:
                                while chunk := r.read(4 << 20):
                                    f.write(chunk)
                    check(part.stat().st_size == size, "Incomplete file")
                obj = path if path.is_file() else part
                digest = sha(obj)
                if "lfs" in rec:
                    check(rec["lfs"]["sha256"] == digest, "Hub SHA-256 mismatch")
                else:
                    blob = b"blob " + str(size).encode() + b"\0" + obj.read_bytes()
                    check(hashlib.sha1(blob).hexdigest() == rec["blobId"], "Hub blob mismatch")
                if obj != path:
                    part.replace(path)
                lock["files"][file] = digest
                break
            except (OSError, TimeoutError) as error:
                print(key, file, type(error).__name__, getattr(error, "code", None), flush=True)
                if attempt == 2:
                    raise RuntimeError(f"Transfer failed for {file}") from None
                time.sleep(4 + 4 * attempt)
    if not metadata:
        check(set(shards) == expected_shards(base), "Index does not match hub")
        dump(base / "lock.json", lock)
    print(key, "metadata ready" if metadata else "verified", flush=True)


def expected_shards(base):
    index = base / "model.safetensors.index.json"
    if not index.exists():
        return {"model.safetensors"}
    return set(read(index)["weight_map"].values())


def verify(key, base):
    lock = read(base / "lock.json")
    check((lock["repo"], lock["revision"]) == MODELS[key], "Wrong snapshot")
    files = lock["files"]
    check(set(files) - META == expected_shards(base), "Shard inventory changed")
    check({"config.json", "generation_config.json", "tokenizer.json"} <= set(files), "Metadata missing")
    for name, digest in files.items():
        check(Path(name).name == name, "File outside snapshot")
        checked(base / name, digest)
    return sha(base / "lock.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--metadata", action="store_true")
    args = parser.parse_args()
    fetch(args.model, args.root, args.metadata)
