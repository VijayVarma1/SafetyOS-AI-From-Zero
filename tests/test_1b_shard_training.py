import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from data.build_corpus import build_corpus
from training.shard_dataset import ShardDataset
from training.local_1b_shard import SafetyOS1B, parameter_count


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)

        raw_dir = root / "raw"
        shard_dir = root / "shard"

        raw_dir.mkdir()

        text = (
            "Safety is important. "
            "Process safety protects people, equipment, "
            "and the environment. "
            "Workers should identify hazards before work. "
            "Risk assessment considers hazards, consequences, "
            "barriers, and human factors. "
        ) * 50

        (raw_dir / "safety.md").write_text(
            text,
            encoding="utf-8",
        )

        metadata = build_corpus(
            raw_dir,
            shard_dir,
        )

        assert metadata["tokens"] > 1024

        dataset = ShardDataset(
            shard_dir=shard_dir,
            context_length=512,
            vocabulary_size=259,
            seed=123,
        )

        x, y = dataset.sample(
            batch_size=1,
            device="cuda",
        )

        model = SafetyOS1B().to(
            device="cuda",
            dtype=torch.float16,
        )

        params = parameter_count(model)

        assert 0.9e9 <= params <= 1.1e9

        logits = model(x)

        assert logits.shape == (
            1,
            512,
            259,
        )

        loss = torch.nn.functional.cross_entropy(
            logits.float().reshape(
                -1,
                259,
            ),
            y.reshape(-1),
        )

        assert torch.isfinite(loss)

        loss.backward()

        peak_vram = (
            torch.cuda.max_memory_allocated()
            / 1024**3
        )

        print(
            f"Shard corpus tokens: "
            f"{metadata['tokens']:,}"
        )

        print(
            f"Model parameters: "
            f"{params:,}"
        )

        print(
            f"Loss: {loss.item():.6f}"
        )

        print(
            f"Peak VRAM: "
            f"{peak_vram:.2f} GB"
        )

        assert peak_vram < 12.0

        dataset.close()

        del model

        torch.cuda.empty_cache()

    print("REAL SHARD → 1B MODEL: PASS")
    print("REAL SHARD BACKWARD: PASS")
    print("1B SHARD TRAINING INTEGRATION PASSED")


if __name__ == "__main__":
    main()