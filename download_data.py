"""Download PushT keypoint demonstration parquet file from HuggingFace."""
import os
from pathlib import Path

os.environ["HF_HUB_DISABLE_XET"] = "1"

from huggingface_hub import hf_hub_download

DATA_DIR = Path(__file__).parent / "data" / "pusht_keypoints"


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = hf_hub_download(
        repo_id="lerobot/pusht_keypoints",
        repo_type="dataset",
        filename="data/chunk-000/file-000.parquet",
        local_dir=str(DATA_DIR),
    )
    print(f"Downloaded: {path}")


if __name__ == "__main__":
    main()
