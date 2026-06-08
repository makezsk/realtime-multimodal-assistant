from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


DEFAULT_REPO_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"
DEFAULT_LOCAL_DIR = Path("models/SmolVLM-256M-Instruct")


def download_model(repo_id: str, local_dir: Path) -> Path:
    local_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_dir),
        local_dir_use_symlinks=False,
        resume_download=True,
    )
    return local_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="下载 SmolVLM 到当前项目目录")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--local-dir", type=Path, default=DEFAULT_LOCAL_DIR)
    args = parser.parse_args()

    path = download_model(args.repo_id, args.local_dir)
    print(f"模型已下载到：{path.resolve()}")


if __name__ == "__main__":
    main()
