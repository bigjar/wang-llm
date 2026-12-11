"""Streaming HuggingFace subset downloader for bilingual (Chinese + English) corpora.

Uses HTTP Range requests to sample diverse slices from large open-source datasets
(e.g., MiniMind pretrain/SFT/DPO and TinyStories) without downloading gigabytes of data.
"""

from __future__ import annotations

import json
import os
import random
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_url
from tqdm import tqdm

MINIMIND_REPO = "jingyaogong/minimind_dataset"
TINYSTORIES_REPO = "roneneldan/TinyStories"


def _fetch_range(
    url: str,
    start: int,
    end: int,
    max_retries: int = 5,
    timeout: int = 30,
) -> bytes:
    """Download an exact byte slice `[start, end]` with exponential-backoff retries."""
    headers = {
        "Range": f"bytes={start}-{end}",
        "User-Agent": "wang-llm-downloader/0.1",
    }
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (OSError, urllib.error.URLError) as exc:
            last_err = exc
            time.sleep(min(2**attempt, 8))
    raise RuntimeError(f"Failed to fetch bytes {start}-{end} from {url}: {last_err}") from last_err


_REPO_SIZE_CACHE: dict[tuple[str, str | None], dict[str, int]] = {}


def _get_remote_file_size(
    repo_id: str,
    filename: str,
    endpoint: str | None = None,
    max_retries: int = 5,
) -> int:
    cache_key = (repo_id, endpoint)
    if cache_key not in _REPO_SIZE_CACHE:
        api = HfApi(endpoint=endpoint)
        last_err: Exception | None = None
        for attempt in range(max_retries):
            try:
                info = api.repo_info(repo_id=repo_id, repo_type="dataset", files_metadata=True)
                _REPO_SIZE_CACHE[cache_key] = {
                    sib.rfilename: int(sib.size) for sib in info.siblings if sib.size
                }
                break
            except (OSError, RuntimeError, ConnectionError) as exc:
                last_err = exc
                time.sleep(min(2**attempt, 8))
        else:
            raise RuntimeError(f"Failed to query repo_info for {repo_id}: {last_err}") from last_err

    sizes = _REPO_SIZE_CACHE[cache_key]
    if filename not in sizes:
        raise FileNotFoundError(f"Could not resolve size of {repo_id}/{filename}")
    return sizes[filename]


def stream_jsonl_slices(
    repo_id: str,
    filename: str,
    target_mb: float,
    num_slices: int = 4,
    min_offset_bytes: int = 0,
    endpoint: str | None = None,
) -> list[dict[str, Any]]:
    """Sample valid JSONL records from `num_slices` evenly spaced byte ranges."""
    if target_mb <= 0:
        return []
    total_size = _get_remote_file_size(repo_id, filename, endpoint=endpoint)
    url = hf_hub_url(repo_id=repo_id, filename=filename, repo_type="dataset", endpoint=endpoint)

    target_bytes = int(target_mb * 1024 * 1024)
    usable_start = min(min_offset_bytes, max(0, total_size - target_bytes))
    usable_span = max(1, total_size - usable_start)

    if target_bytes >= usable_span:
        num_slices = 1
        slice_bytes = usable_span
    else:
        slice_bytes = max(64 * 1024, target_bytes // num_slices)

    stride = max(slice_bytes, usable_span // num_slices)
    records: list[dict[str, Any]] = []

    pbar = tqdm(range(num_slices), desc=f"Downloading {filename} (~{target_mb:.1f}MB)")
    for i in pbar:
        start = usable_start + i * stride
        end = min(total_size - 1, start + slice_bytes - 1)
        if start >= total_size:
            break
        raw = _fetch_range(url, start, end).decode("utf-8", errors="ignore")
        lines = raw.splitlines()
        # Drop potentially truncated boundary lines when slicing mid-file
        if start > 0 and len(lines) > 1:
            lines = lines[1:]
        if end < total_size - 1 and len(lines) > 1:
            lines = lines[:-1]
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    records.append(obj)
            except json.JSONDecodeError:
                continue

    return records


def stream_tinystories(
    target_mb: float,
    endpoint: str | None = None,
) -> list[dict[str, str]]:
    """Fetch English TinyStories documents separated by `<|endoftext|>`."""
    if target_mb <= 0:
        return []
    filename = "TinyStoriesV2-GPT4-valid.txt"
    total_size = _get_remote_file_size(TINYSTORIES_REPO, filename, endpoint=endpoint)
    url = hf_hub_url(
        repo_id=TINYSTORIES_REPO,
        filename=filename,
        repo_type="dataset",
        endpoint=endpoint,
    )
    target_bytes = min(total_size, int(target_mb * 1024 * 1024))
    chunk_size = 1024 * 1024  # 1MB chunks for clean progress reporting
    chunks: list[bytes] = []

    pbar = tqdm(
        range(0, target_bytes, chunk_size),
        desc=f"Downloading {filename} (~{target_bytes / 1e6:.1f}MB)",
    )
    for start in pbar:
        end = min(target_bytes - 1, start + chunk_size - 1)
        chunks.append(_fetch_range(url, start, end))

    text = b"".join(chunks).decode("utf-8", errors="ignore")
    stories = [s.strip() for s in text.split("<|endoftext|>") if len(s.strip()) >= 40]
    # Drop the very first and last partial stories
    if len(stories) > 2:
        stories = stories[1:-1]
    return [{"text": s, "source": "tinystories_en"} for s in stories]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def download_bilingual_subset(
    output_root: str | Path = "data",
    zh_pretrain_mb: float = 8.0,
    en_pretrain_mb: float = 4.0,
    sft_mb: float = 4.0,
    dpo_mb: float = 1.0,
    val_ratio: float = 0.05,
    hf_endpoint: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Download a compact, diverse Chinese + English corpus subset ready for wang-llm."""
    endpoint = hf_endpoint or os.environ.get("HF_ENDPOINT")
    root = Path(output_root)
    rng = random.Random(seed)
    summary: dict[str, Any] = {}

    # 1. Pre-training: MiniMind Chinese + TinyStories English
    pretrain_rows: list[dict[str, Any]] = []
    if zh_pretrain_mb > 0:
        zh_raw = stream_jsonl_slices(
            MINIMIND_REPO,
            "pretrain_t2t_mini.jsonl",
            target_mb=zh_pretrain_mb,
            num_slices=4,
            endpoint=endpoint,
        )
        for rec in zh_raw:
            text = str(rec.get("text", "")).strip()
            if len(text) >= 20:
                pretrain_rows.append({"text": text, "source": "minimind_zh"})

    if en_pretrain_mb > 0:
        pretrain_rows.extend(stream_tinystories(target_mb=en_pretrain_mb, endpoint=endpoint))

    if pretrain_rows:
        rng.shuffle(pretrain_rows)
        pt_path = root / "raw" / "pretrain_bilingual.jsonl"
        _write_jsonl(pt_path, pretrain_rows)
        summary["pretrain"] = {
            "path": str(pt_path),
            "num_docs": len(pretrain_rows),
            "size_mb": round(pt_path.stat().st_size / (1024 * 1024), 2),
        }

    # 2. SFT: MiniMind Chinese/bilingual conversations (start past initial identity block)
    if sft_mb > 0:
        sft_raw = stream_jsonl_slices(
            MINIMIND_REPO,
            "sft_t2t_mini.jsonl",
            target_mb=sft_mb,
            num_slices=4,
            min_offset_bytes=50 * 1024 * 1024,
            endpoint=endpoint,
        )
        sft_clean: list[dict[str, Any]] = []
        for rec in sft_raw:
            convs = rec.get("conversations") or rec.get("messages")
            if not isinstance(convs, list) or len(convs) < 2:
                continue
            msgs = []
            valid = True
            for turn in convs:
                role = str(turn.get("role") or turn.get("from") or "").strip()
                content = str(turn.get("content") or turn.get("value") or "").strip()
                if role in ("human",):
                    role = "user"
                elif role in ("gpt",):
                    role = "assistant"
                if role not in ("system", "user", "assistant") or not content:
                    valid = False
                    break
                msgs.append({"role": role, "content": content})
            if valid and any(m["role"] == "assistant" for m in msgs):
                sft_clean.append({"messages": msgs})

        rng.shuffle(sft_clean)
        n_val = max(1, int(len(sft_clean) * val_ratio)) if len(sft_clean) > 10 else 0
        sft_val = sft_clean[:n_val]
        sft_train = sft_clean[n_val:]

        _write_jsonl(root / "sft" / "train.jsonl", sft_train)
        if sft_val:
            _write_jsonl(root / "sft" / "val.jsonl", sft_val)
        summary["sft"] = {
            "train_path": str(root / "sft" / "train.jsonl"),
            "val_path": str(root / "sft" / "val.jsonl") if sft_val else None,
            "train_samples": len(sft_train),
            "val_samples": len(sft_val),
        }

    # 3. DPO: MiniMind preference pairs
    if dpo_mb > 0:
        dpo_raw = stream_jsonl_slices(
            MINIMIND_REPO,
            "dpo.jsonl",
            target_mb=dpo_mb,
            num_slices=2,
            endpoint=endpoint,
        )
        dpo_clean: list[dict[str, Any]] = []
        for rec in dpo_raw:
            chosen = rec.get("chosen")
            rejected = rec.get("rejected")
            if isinstance(chosen, list) and isinstance(rejected, list) and chosen and rejected:
                dpo_clean.append({"chosen": chosen, "rejected": rejected})

        rng.shuffle(dpo_clean)
        n_val = max(1, int(len(dpo_clean) * val_ratio)) if len(dpo_clean) > 10 else 0
        dpo_val = dpo_clean[:n_val]
        dpo_train = dpo_clean[n_val:]
        _write_jsonl(root / "dpo" / "train.jsonl", dpo_train)
        if dpo_val:
            _write_jsonl(root / "dpo" / "val.jsonl", dpo_val)
        summary["dpo"] = {
            "train_path": str(root / "dpo" / "train.jsonl"),
            "val_path": str(root / "dpo" / "val.jsonl") if dpo_val else None,
            "train_samples": len(dpo_train),
            "val_samples": len(dpo_val),
        }

    return summary
