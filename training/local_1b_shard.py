import argparse
import gc
import json
import os
import time

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from nn.cpu_adafactor import CPUAdafactor
from training.shard_dataset import ShardDataset


VOCAB_SIZE = 259
D_MODEL = 2048
N_HEADS = 16
N_LAYERS = 24
FFN_DIM = 5504
CONTEXT_LENGTH = 512


class CheckpointedBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.TransformerEncoderLayer(
            d_model=D_MODEL,
            nhead=N_HEADS,
            dim_feedforward=FFN_DIM,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )

    def forward(self, x, mask):
        return checkpoint(
            lambda hidden: self.block(hidden, src_mask=mask),
            x,
            use_reentrant=False,
        )


class SafetyOS1B(nn.Module):
    def __init__(self):
        super().__init__()

        self.token_embedding = nn.Embedding(VOCAB_SIZE, D_MODEL)
        self.position_embedding = nn.Embedding(
            CONTEXT_LENGTH,
            D_MODEL,
        )

        self.blocks = nn.ModuleList(
            [CheckpointedBlock() for _ in range(N_LAYERS)]
        )

        self.norm = nn.LayerNorm(D_MODEL, eps=1e-5)

        self.lm_head = nn.Linear(
            D_MODEL,
            VOCAB_SIZE,
            bias=False,
        )

        self.lm_head.weight = self.token_embedding.weight

        self._initialize()

    def _initialize(self):
        with torch.no_grad():
            nn.init.normal_(
                self.token_embedding.weight,
                mean=0.0,
                std=0.02,
            )
            nn.init.normal_(
                self.position_embedding.weight,
                mean=0.0,
                std=0.02,
            )

            for module in self.modules():
                if (
                    isinstance(module, nn.Linear)
                    and module is not self.lm_head
                ):
                    nn.init.normal_(
                        module.weight,
                        mean=0.0,
                        std=0.02,
                    )
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

    def forward(self, token_ids):
        sequence_length = token_ids.shape[1]

        if sequence_length > CONTEXT_LENGTH:
            raise ValueError(
                "Sequence length exceeds model context length."
            )

        positions = torch.arange(
            sequence_length,
            device=token_ids.device,
        )

        x = (
            self.token_embedding(token_ids)
            + self.position_embedding(positions)
        )

        mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                device=token_ids.device,
                dtype=torch.bool,
            ),
            diagonal=1,
        )

        for block in self.blocks:
            x = block(x, mask)

        x = self.norm(x)

        return self.lm_head(x)


def parameter_count(model):
    return sum(
        parameter.numel()
        for parameter in model.parameters()
    )


def save_checkpoint(
    model,
    optimizer,
    step,
    tokens_seen,
    loss,
    path,
):
    os.makedirs(
        os.path.dirname(path) or ".",
        exist_ok=True,
    )

    torch.save(
        {
            "format": "safetyos-1b-adafactor-v1",
            "step": int(step),
            "tokens_seen": int(tokens_seen),
            "loss": float(loss),
            "model_config": {
                "vocabulary_size": VOCAB_SIZE,
                "d_model": D_MODEL,
                "n_heads": N_HEADS,
                "n_layers": N_LAYERS,
                "ffn_dim": FFN_DIM,
                "context_length": CONTEXT_LENGTH,
            },
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        },
        path,
    )


def train(args):
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for local SafetyOS-1B training."
        )

    device = torch.device("cuda")

    print(
        f"GPU: {torch.cuda.get_device_name(0)}"
    )

    dataset = ShardDataset(
        shard_dir=args.shard_dir,
        context_length=CONTEXT_LENGTH,
        vocabulary_size=VOCAB_SIZE,
        seed=args.seed,
    )

    dataset._validate_tokens()

    stats = dataset.stats()

    print(
        f"Shards: {stats['shard_count']}"
    )
    print(
        f"Corpus tokens available: "
        f"{stats['total_tokens']:,}"
    )
    print(
        f"Valid windows: "
        f"{stats['valid_windows']:,}"
    )

    if stats["total_tokens"] < args.min_tokens:
        dataset.close()
        raise ValueError(
            "The shard corpus is too small for this run. "
            f"Found {stats['total_tokens']:,} tokens; "
            f"required at least {args.min_tokens:,}."
        )

    model = SafetyOS1B().to(
        device=device,
        dtype=torch.float16,
    )

    parameters = parameter_count(model)

    print(
        f"Parameters: {parameters:,} "
        f"({parameters / 1e9:.3f}B)"
    )

    optimizer = CPUAdafactor(
        model.parameters(),
        learning_rate=args.learning_rate,
        beta2_decay=-0.8,
        epsilon1=1e-30,
        epsilon2=1e-3,
        clipping_threshold=1.0,
        weight_decay=0.0,
    )

    print(
        "Optimizer: CPUAdafactor "
        "(factored state in system RAM)"
    )

    model.train()

    optimizer.zero_grad()

    tokens_seen = 0
    start_time = time.perf_counter()
    last_loss = None

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    for step in range(
        1,
        args.steps + 1,
    ):
        inputs, targets = dataset.sample(
            batch_size=args.batch_size,
            device=device,
        )

        with torch.amp.autocast(
            "cuda",
            dtype=torch.float16,
        ):
            logits = model(inputs)

            loss = nn.functional.cross_entropy(
                logits.float().reshape(
                    -1,
                    VOCAB_SIZE,
                ),
                targets.reshape(-1),
            )

            scaled_loss = (
                loss / args.gradient_accumulation
            )

        if not torch.isfinite(loss):
            dataset.close()
            raise RuntimeError(
                f"Non-finite loss at step {step}: "
                f"{loss.item()}"
            )

        scaled_loss.backward()

        tokens_seen += (
            args.batch_size
            * CONTEXT_LENGTH
        )

        if (
            step
            % args.gradient_accumulation
            == 0
        ):
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()
            optimizer.zero_grad()

        last_loss = loss.item()

        if (
            step == 1
            or step % args.print_every == 0
        ):
            elapsed = (
                time.perf_counter()
                - start_time
            )

            throughput = (
                tokens_seen / elapsed
                if elapsed > 0
                else 0.0
            )

            peak_vram = (
                torch.cuda.max_memory_allocated()
                / 1024**3
            )

            print(
                f"step={step:06d} "
                f"loss={last_loss:.6f} "
                f"tokens={tokens_seen:,} "
                f"tok/s={throughput:,.0f} "
                f"VRAM={peak_vram:.2f}GB"
            )

    elapsed = (
        time.perf_counter()
        - start_time
    )

    throughput = (
        tokens_seen / elapsed
        if elapsed > 0
        else 0.0
    )

    peak_vram = (
        torch.cuda.max_memory_allocated()
        / 1024**3
    )

    save_checkpoint(
        model,
        optimizer,
        step=args.steps,
        tokens_seen=tokens_seen,
        loss=last_loss,
        path=args.checkpoint,
    )

    metadata = {
        "format": "safetyos-1b-adafactor-v1",
        "parameters": parameters,
        "steps": args.steps,
        "tokens_seen": tokens_seen,
        "final_loss": float(last_loss),
        "tokens_per_second": throughput,
        "peak_vram_gb": peak_vram,
        "shard_dir": args.shard_dir,
        "corpus_tokens_available": stats["total_tokens"],
        "checkpoint": args.checkpoint,
    }

    metadata_path = (
        args.checkpoint
        + ".json"
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            indent=2,
        )

    print()
    print(
        f"Final loss: {last_loss:.6f}"
    )
    print(
        f"Tokens seen: {tokens_seen:,}"
    )
    print(
        f"Average throughput: "
        f"{throughput:,.0f} tokens/sec"
    )
    print(
        f"Peak VRAM: {peak_vram:.2f} GB"
    )
    print(
        f"Checkpoint: {args.checkpoint}"
    )
    print(
        f"Metadata: {metadata_path}"
    )

    dataset.close()

    del optimizer
    del model

    gc.collect()
    torch.cuda.empty_cache()

    return metadata


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Train SafetyOS-1B from token shards "
            "using CPU-offloaded factored Adafactor state."
        )
    )

    parser.add_argument(
        "--shard-dir",
        default="data/shard",
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--gradient-accumulation",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-3,
    )

    parser.add_argument(
        "--print-every",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--min-tokens",
        type=int,
        default=1024,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=1234,
    )

    parser.add_argument(
        "--checkpoint",
        default=(
            "checkpoints/"
            "safetyos-1b-adafactor-pilot.pt"
        ),
    )

    train(
        parser.parse_args()
    )


if __name__ == "__main__":
    main()
