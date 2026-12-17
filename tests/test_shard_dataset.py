import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from training.shard_dataset import ShardDataset


def main():
    temp = tempfile.TemporaryDirectory()

    try:
        root = Path(temp.name)
        shard_dir = root / "shard"
        shard_dir.mkdir()

        tokens = np.asarray(
            list(range(128)) + list(range(128)),
            dtype=np.uint16,
        )
        tokens.tofile(shard_dir / "000001.bin")

        metadata = {
            "format": "safetyos-token-shards-v1",
            "tokenizer": "byte",
            "vocabulary_size": 259,
            "documents": 1,
            "unique_documents": 1,
            "characters": 256,
            "tokens": int(tokens.size),
            "shards": [],
        }

        (shard_dir / "metadata.json").write_text(
            json.dumps(metadata),
            encoding="utf-8",
        )

        dataset = ShardDataset(
            shard_dir=shard_dir,
            context_length=32,
            vocabulary_size=259,
            seed=42,
        )

        stats = dataset.stats()

        assert stats["shard_count"] == 1
        assert stats["total_tokens"] == 256
        assert stats["context_length"] == 32
        assert len(dataset) == 224

        dataset._validate_tokens()

        x, y = dataset.sample(
            batch_size=4,
            device="cpu",
        )

        assert x.shape == (4, 32)
        assert y.shape == (4, 32)
        assert x.dtype == torch.long
        assert y.dtype == torch.long

        for row in range(4):
            assert x[row, 1:].tolist() == y[row, :-1].tolist()

        assert int(x.min()) >= 0
        assert int(x.max()) < 259
        assert int(y.min()) >= 0
        assert int(y.max()) < 259

        dataset.close()
        dataset = None

    finally:
        temp.cleanup()

    print("SHARD DISCOVERY: PASS")
    print("MEMORY-MAPPED TOKENS: PASS")
    print("BATCH SAMPLING: PASS")
    print("INPUT/TARGET SHIFT: PASS")
    print("DEVICE TENSORS: PASS")
    print("WINDOWS MEMMAP CLEANUP: PASS")
    print("SHARD DATASET TESTS PASSED")


if __name__ == "__main__":
    main()
