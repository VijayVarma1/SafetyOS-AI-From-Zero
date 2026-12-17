import argparse
import gc
import json
import os
import time

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


# Runtime vocabulary for the current byte tokenizer:
# 0..255 bytes, 256 BOS, 257 EOS, 258 PAD.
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
            lambda hidden: self.block(
                hidden,
                src_mask=mask,
            ),
            x,
            use_reentrant=False,
        )


class SafetyOS1B(nn.Module):
    def __init__(self):
        super().__init__()

        self.token_embedding = nn.Embedding(
            VOCAB_SIZE,
            D_MODEL,
        )

        self.position_embedding = nn.Embedding(
            CONTEXT_LENGTH,
            D_MODEL,
        )

        self.blocks = nn.ModuleList(
            [
                CheckpointedBlock()
                for _ in range(N_LAYERS)
            ]
        )

        self.norm = nn.LayerNorm(
            D_MODEL,
            eps=1e-5,
        )

        self.lm_head = nn.Linear(
            D_MODEL,
            VOCAB_SIZE,
            bias=False,
        )

        # Keep the output head tied to the input embedding.
        # This is the model used by the local pilot.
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
                        nn.init.zeros_(
                            module.bias,
                        )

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
            x = block(
                x,
                mask,
            )

        x = self.norm(x)

        return self.lm_head(x)


def parameter_count(model):
    return sum(
        parameter.numel()
        for parameter in model.parameters()
    )


def default_pilot_text():
    # The earlier fallback was only 400 bytes and was therefore
    # shorter than the 512-token context window.
    #
    # Repeat a compact Safety corpus so the pilot always has
    # enough contiguous training examples.
    unit = (
        "Safety is important. "
        "People must identify hazards before starting work. "
        "Process safety protects people, equipment, and the environment. "
        "Safe work practices reduce risk and prevent incidents. "
        "Workers should verify barriers, procedures, and controls. "
        "Incident learning improves future safety performance. "
        "Risk assessment should consider hazards, consequences, "
        "barrier effectiveness, and human factors. "
        "Emergency preparedness requires clear procedures and training. "
        "Good safety leadership encourages reporting and learning. "
    )

    return unit * 20


def load_pilot_text(path):
    if os.path.exists(path):
        with open(
            path,
            "r",
            encoding="utf-8",
        ) as file:
            text = file.read().strip()

        if text:
            if len(text.encode("utf-8")) < CONTEXT_LENGTH + 2:
                raise ValueError(
                    "The supplied corpus is shorter than the model "
                    "context window. Provide a longer corpus."
                )

            return text

    return default_pilot_text()


def encode_bytes(text):
    return list(
        text.encode("utf-8")
    )


def sample_batch(
    tokens,
    batch_size,
    context_length,
    device,
):
    max_start = (
        len(tokens)
        - context_length
        - 1
    )

    if max_start <= 0:
        raise ValueError(
            "Training corpus is too short for the requested "
            "context length."
        )

    starts = torch.randint(
        0,
        max_start + 1,
        (batch_size,),
    ).tolist()

    inputs = [
        tokens[
            start:start + context_length
        ]
        for start in starts
    ]

    targets = [
        tokens[
            start + 1:start + context_length + 1
        ]
        for start in starts
    ]

    return (
        torch.tensor(
            inputs,
            dtype=torch.long,
            device=device,
        ),
        torch.tensor(
            targets,
            dtype=torch.long,
            device=device,
        ),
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
            "CUDA is required for the local 1B pilot."
        )

    device = torch.device("cuda")

    print(
        f"GPU: {torch.cuda.get_device_name(0)}"
    )

    text = load_pilot_text(
        args.corpus,
    )

    token_ids = encode_bytes(
        text,
    )

    print(
        f"Corpus characters: {len(text):,}"
    )

    print(
        f"Corpus bytes/tokens: {len(token_ids):,}"
    )

    model = SafetyOS1B().to(
        device=device,
        dtype=torch.float16,
    )

    parameters = parameter_count(
        model,
    )

    print(
        f"Parameters: {parameters:,} "
        f"({parameters / 1e9:.3f}B)"
    )

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.learning_rate,
    )

    model.train()

    optimizer.zero_grad(
        set_to_none=True,
    )

    tokens_seen = 0

    start_time = time.perf_counter()

    last_loss = None

    for step in range(
        1,
        args.steps + 1,
    ):
        inputs, targets = sample_batch(
            token_ids,
            args.batch_size,
            CONTEXT_LENGTH,
            device,
        )

        with torch.amp.autocast(
            "cuda",
            dtype=torch.float16,
        ):
            logits = model(
                inputs,
            )

            loss = nn.functional.cross_entropy(
                logits.float().reshape(
                    -1,
                    VOCAB_SIZE,
                ),
                targets.reshape(-1),
            )

            scaled_loss = (
                loss
                / args.gradient_accumulation
            )

        if not torch.isfinite(loss):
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

            optimizer.zero_grad(
                set_to_none=True,
            )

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

            vram = (
                torch.cuda.max_memory_allocated()
                / 1024**3
            )

            print(
                f"step={step:06d} "
                f"loss={last_loss:.6f} "
                f"tokens={tokens_seen:,} "
                f"tok/s={throughput:,.0f} "
                f"VRAM={vram:.2f}GB"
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

    checkpoint_path = args.checkpoint

    save_checkpoint(
        model,
        optimizer,
        step=args.steps,
        tokens_seen=tokens_seen,
        loss=last_loss,
        path=checkpoint_path,
    )

    peak_vram = (
        torch.cuda.max_memory_allocated()
        / 1024**3
    )

    metadata = {
        "parameters": parameters,
        "steps": args.steps,
        "tokens_seen": tokens_seen,
        "final_loss": float(last_loss),
        "tokens_per_second": throughput,
        "peak_vram_gb": peak_vram,
        "checkpoint": checkpoint_path,
    }

    metadata_path = (
        checkpoint_path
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
        f"Peak VRAM: "
        f"{peak_vram:.2f} GB"
    )

    print(
        f"Checkpoint: {checkpoint_path}"
    )

    print(
        f"Metadata: {metadata_path}"
    )

    del optimizer
    del model

    gc.collect()

    torch.cuda.empty_cache()

    return metadata


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Local SafetyOS-1B pilot trainer."
        )
    )

    parser.add_argument(
        "--corpus",
        default=(
            "data/ingest/pilot_safety.txt"
        ),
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
        default=1e-4,
    )

    parser.add_argument(
        "--print-every",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--checkpoint",
        default=(
            "checkpoints/"
            "safetyos-1b-pilot.pt"
        ),
    )

    train(
        parser.parse_args()
    )


if __name__ == "__main__":
    main()
