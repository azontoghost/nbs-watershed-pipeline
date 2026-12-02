"""Build Cache Manager.
Tracks MD5 checksums of stage input files and configurations to avoid redundant
computational reruns in multi-stage scientific pipelines.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def compute_file_hash(path: Path) -> str:
    if not path.exists():
        return ""
    hasher = hashlib.md5()
    hasher.update(path.read_bytes())
    return hasher.hexdigest()


class StageCache:
    def __init__(self, cache_file: Path):
        self.cache_file = cache_file
        self.cache = {}
        if cache_file.exists():
            try:
                self.cache = json.loads(cache_file.read_text(encoding="utf-8"))
            except Exception:
                self.cache = {}

    def is_stale(self, stage_name: str, input_paths: list[Path], config_dict: dict) -> bool:
        stage_info = self.cache.get(stage_name, {})
        last_cfg_hash = stage_info.get("config_hash", "")
        cur_cfg_hash = hashlib.md5(json.dumps(config_dict, sort_keys=True).encode("utf-8")).hexdigest()
        
        if last_cfg_hash != cur_cfg_hash:
            return True
            
        old_hashes = stage_info.get("file_hashes", {})
        for p in input_paths:
            h = compute_file_hash(p)
            if old_hashes.get(str(p), "") != h:
                return True
                
        return False

    def update(self, stage_name: str, input_paths: list[Path], config_dict: dict) -> None:
        cur_cfg_hash = hashlib.md5(json.dumps(config_dict, sort_keys=True).encode("utf-8")).hexdigest()
        file_hashes = {str(p): compute_file_hash(p) for p in input_paths}
        self.cache[stage_name] = {
            "config_hash": cur_cfg_hash,
            "file_hashes": file_hashes
        }
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        self.cache_file.write_text(json.dumps(self.cache, indent=2), encoding="utf-8")
