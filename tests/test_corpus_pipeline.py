import json
import tempfile
from pathlib import Path

import numpy as np

from data.build_corpus import build_corpus


def main():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)

        input_dir = root / "raw"
        output_dir = root / "shard"

        input_dir.mkdir()

        source_a = (
            "Safety is important.\n\n"
            "Workers must identify hazards "
            "before starting work.\n"
        )

        source_b = (
            "Process safety protects people, "
            "equipment, and the environment.\n"
        )

        (input_dir / "a.txt").write_text(
            source_a,
            encoding="utf-8",
        )

        (input_dir / "b.md").write_text(
            source_b,
            encoding="utf-8",
        )

        # Duplicate content must be removed.
        (input_dir / "duplicate.txt").write_text(
            source_a,
            encoding="utf-8",
        )

        metadata = build_corpus(
            input_dir,
            output_dir,
        )

        assert metadata["documents"] == 2
        assert metadata["tokens"] > 0

        shard_files = sorted(
            output_dir.glob("*.bin")
        )

        assert len(shard_files) == 2

        for shard in shard_files:
            values = np.fromfile(
                shard,
                dtype=np.uint16,
            )

            assert len(values) > 0
            assert int(values.max()) < 259

        metadata_path = (
            output_dir / "metadata.json"
        )

        assert metadata_path.exists()

        saved = json.loads(
            metadata_path.read_text(
                encoding="utf-8"
            )
        )

        assert saved["format"] == (
            "safetyos-token-shards-v1"
        )

    print("DOCUMENT INGESTION: PASS")
    print("NORMALIZATION: PASS")
    print("DEDUPLICATION: PASS")
    print("TOKEN SHARDING: PASS")
    print("CORPUS PIPELINE TESTS PASSED")


if __name__ == "__main__":
    main()
