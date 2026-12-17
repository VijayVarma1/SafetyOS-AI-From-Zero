import json
from pathlib import Path

import numpy as np
import torch


class ShardDataset:
    """Memory-mapped SafetyOS token shard dataset."""

    def __init__(
        self,
        shard_dir="data/shard",
        context_length=512,
        vocabulary_size=259,
        seed=1234,
    ):
        self.shard_dir = Path(shard_dir)
        self.context_length = int(context_length)
        self.vocabulary_size = int(vocabulary_size)
        self.rng = np.random.default_rng(seed)

        if self.context_length <= 0:
            raise ValueError("context_length must be positive.")

        if not self.shard_dir.exists():
            raise FileNotFoundError(
                f"Shard directory not found: {self.shard_dir}"
            )

        metadata_path = self.shard_dir / "metadata.json"
        if metadata_path.exists():
            self.metadata = json.loads(
                metadata_path.read_text(encoding="utf-8")
            )
        else:
            self.metadata = None

        self.shard_paths = sorted(
            p for p in self.shard_dir.glob("*.bin") if p.is_file()
        )

        if not self.shard_paths:
            raise ValueError(
                f"No .bin token shards found in {self.shard_dir}"
            )

        self.shards = []
        self.total_tokens = 0

        for path in self.shard_paths:
            data = np.memmap(path, dtype=np.uint16, mode="r")
            if data.size <= self.context_length:
                del data
                continue

            self.shards.append(
                {
                    "path": path,
                    "data": data,
                    "tokens": int(data.size),
                }
            )
            self.total_tokens += int(data.size)

        if not self.shards:
            raise ValueError(
                "No shard contains enough tokens for "
                f"context_length={self.context_length}."
            )

    def __len__(self):
        return sum(
            shard["tokens"] - self.context_length
            for shard in self.shards
        )

    def _validate_tokens(self):
        for shard in self.shards:
            data = shard["data"]
            if data.size == 0:
                continue

            minimum = int(data.min())
            maximum = int(data.max())

            if minimum < 0 or maximum >= self.vocabulary_size:
                raise ValueError(
                    f"Invalid token range in {shard['path']}: "
                    f"min={minimum}, max={maximum}"
                )

    def sample(self, batch_size, device=None):
        batch_size = int(batch_size)

        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        inputs = np.empty(
            (batch_size, self.context_length),
            dtype=np.int64,
        )
        targets = np.empty_like(inputs)

        for row in range(batch_size):
            shard = self.shards[
                int(
                    self.rng.integers(
                        0,
                        len(self.shards),
                    )
                )
            ]

            max_start = (
                shard["tokens"]
                - self.context_length
                - 1
            )

            start = int(
                self.rng.integers(
                    0,
                    max_start + 1,
                )
            )

            inputs[row] = shard["data"][
                start:start + self.context_length
            ]

            targets[row] = shard["data"][
                start + 1:start + self.context_length + 1
            ]

        if device is None:
            device = torch.device("cpu")
        else:
            device = torch.device(device)

        return (
            torch.from_numpy(inputs).to(
                device=device,
                dtype=torch.long,
            ),
            torch.from_numpy(targets).to(
                device=device,
                dtype=torch.long,
            ),
        )

    def stats(self):
        return {
            "shard_count": len(self.shards),
            "total_tokens": self.total_tokens,
            "valid_windows": len(self),
            "context_length": self.context_length,
            "vocabulary_size": self.vocabulary_size,
            "shards": [
                {
                    "path": str(item["path"]),
                    "tokens": item["tokens"],
                }
                for item in self.shards
            ],
        }

    def close(self):
        """Release Windows file mappings and other shard resources."""
        for shard in self.shards:
            data = shard.get("data")
            if data is not None:
                try:
                    data._mmap.close()
                except Exception:
                    pass
                shard["data"] = None

        self.shards.clear()
        self.total_tokens = 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
