#!/usr/bin/env python3
"""Capture public checkpoint revisions and hashes; never download weights/PDF/TXT."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from snapshot_io import save_new


def fetch(url):
    with urlopen(Request(url, headers={"User-Agent": "paper-reading-notes/1.0"}), timeout=45) as response:
        raw = response.read()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    path = args.output_dir / "model_metadata.json"
    if path.exists():
        parser.error(f"snapshot already exists, choose another output directory: {path}")
    output = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "scope": "metadata_only", "huggingface": [], "modelscope": {}}
    for model in ("deepseek-ai/DeepSeek-V4.1-Flash", "deepseek-ai/DeepSeek-V4.1-Flash-1017"):
        metadata_url = f"https://huggingface.co/api/models/{model}"
        meta, _ = fetch(metadata_url)
        revision = meta["sha"]
        config_url = f"https://huggingface.co/{model}/resolve/{revision}/config.json"
        config, digest = fetch(config_url)
        output["huggingface"].append({"model": model, "metadata_url": metadata_url, "revision": revision, "last_modified": meta.get("lastModified"), "config_url": config_url, "config_sha256": digest, "config": config, "safetensors_metadata": meta.get("safetensors"), "reference_code": [f"https://huggingface.co/{model}/blob/{revision}/inference/{name}.py" for name in ("model", "kernel", "engram", "vision")]})

    base = "https://www.modelscope.cn/api/v1/models/metax-tech/GLM-5.3-Flash-W8A8"
    files_url = base + "/repo/files?" + urlencode({"Revision": "master", "Recursive": "true"})
    listing, _ = fetch(files_url)
    records = {entry["Path"]: entry for entry in listing["Data"]["Files"]}
    saved_files = {}
    parsed = {}
    for name in ("config.json", "model.safetensors.index.json"):
        item = records[name]
        url = base + "/repo?" + urlencode({"Revision": item["Revision"], "FilePath": name})
        data, digest = fetch(url)
        if digest != item["Sha256"]:
            raise ValueError(f"File hash mismatch: {name}")
        saved_files[name] = {"url": url, "revision": item["Revision"], "sha256": digest, "bytes": item["Size"]}
        parsed[name] = data
    config = parsed["config.json"]
    text_config = config.get("text_config", config)
    weight_map = parsed["model.safetensors.index.json"]["weight_map"]
    layer_counts = Counter()
    for key in weight_map:
        match = re.search(r"model\.language_model\.layers\.(\d+)\.", key)
        if match:
            layer_counts[match.group(1)] += 1
    layer45 = {key: shard for key, shard in weight_map.items() if key.startswith("model.language_model.layers.45.")}
    output["modelscope"] = {"model": "metax-tech/GLM-5.3-Flash-W8A8", "listing_url": files_url, "files": saved_files, "text_config": {key: text_config.get(key) for key in ("num_hidden_layers", "num_nextn_predict_layers", "hidden_size", "architectures")}, "layer_tensor_counts": dict(sorted(layer_counts.items(), key=lambda pair: int(pair[0]))), "layer45_tensor_count": len(layer45), "layer45_shards": sorted(set(layer45.values())), "layer45_special_tensors": {key: value for key, value in layer45.items() if any(term in key for term in ("eh_proj", "enorm", "hnorm", "shared_head"))}}
    save_new(path, output)
    print(json.dumps({"output": str(path), "hf_revisions": [item["revision"] for item in output["huggingface"]], "modelscope_files": saved_files, "mtp": output["modelscope"]["text_config"], "layer45_tensor_count": len(layer45), "layer45_shards": sorted(set(layer45.values()))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
