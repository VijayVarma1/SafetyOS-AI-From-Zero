import time

import torch
import torch.nn as nn


class MiniCausalTransformer(nn.Module):
    def __init__(
            self,
            vocab_size=32768,
            d_model=768,
            n_heads=12,
            n_layers=4,
            context_length=512,
    ):
        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size,
            d_model,
        )

        self.position_embedding = nn.Embedding(
            context_length,
            d_model,
        )

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )

        self.blocks = nn.TransformerEncoder(
            layer,
            num_layers=n_layers,
        )

        self.norm = nn.LayerNorm(
            d_model,
            eps=1e-5,
        )

        self.lm_head = nn.Linear(
            d_model,
            vocab_size,
            bias=False,
        )

        self.lm_head.weight = (
            self.token_embedding.weight
        )

        self.context_length = context_length

        self._initialize()

    def _initialize(self):
        """
        Conservative initialization so the tiny benchmark
        remains numerically stable under mixed precision.
        """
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
            if isinstance(module, nn.Linear):
                if module.weight is self.lm_head.weight:
                    continue

                nn.init.normal_(
                    module.weight,
                    mean=0.0,
                    std=0.02,
                )

                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, tokens):
        _, sequence_length = tokens.shape

        positions = torch.arange(
            sequence_length,
            device=tokens.device,
        )

        x = (
                self.token_embedding(tokens)
                + self.position_embedding(positions)
        )

        causal_mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                device=tokens.device,
                dtype=torch.bool,
            ),
            diagonal=1,
        )

        x = self.blocks(
            x,
            mask=causal_mask,
        )

        x = self.norm(x)

        return self.lm_head(x)


def main():
    assert torch.cuda.is_available()

    device = torch.device("cuda")

    model = MiniCausalTransformer(
        vocab_size=32768,
        d_model=768,
        n_heads=12,
        n_layers=4,
        context_length=512,
    ).to(device)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(
        f"Benchmark model parameters: "
        f"{parameter_count:,} "
        f"({parameter_count / 1e6:.1f}M)"
    )

    batch_size = 1
    sequence_length = 512

    tokens = torch.randint(
        0,
        32768,
        (
            batch_size,
            sequence_length,
        ),
        device=device,
        dtype=torch.long,
    )

    targets = torch.randint(
        0,
        32768,
        (
            batch_size,
            sequence_length,
        ),
        device=device,
        dtype=torch.long,
    )

    # Keep optimizer/master weights in FP32.
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
    )

    # RTX 3060 supports CUDA FP16 autocasting.
    scaler = torch.cuda.amp.GradScaler(
        enabled=True,
    )

    # Warmup
    for _ in range(3):
        optimizer.zero_grad(
            set_to_none=True
        )

        with torch.cuda.amp.autocast(
                enabled=True,
                dtype=torch.float16,
        ):
            logits = model(tokens)

            loss = nn.functional.cross_entropy(
                logits.float().reshape(
                    -1,
                    logits.shape[-1],
                ),
                targets.reshape(-1),
            )

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Warmup produced non-finite loss: "
                f"{loss.item()}"
            )

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    torch.cuda.synchronize()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    steps = 10

    for _ in range(steps):
        optimizer.zero_grad(
            set_to_none=True
        )

        with torch.cuda.amp.autocast(
                enabled=True,
                dtype=torch.float16,
        ):
            logits = model(tokens)

            loss = nn.functional.cross_entropy(
                logits.float().reshape(
                    -1,
                    logits.shape[-1],
                ),
                targets.reshape(-1),
            )

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Training produced non-finite loss: "
                f"{loss.item()}"
            )

        scaler.scale(loss).backward()

        # Unscale before optional clipping.
        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )

        scaler.step(optimizer)
        scaler.update()

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    total_tokens = (
            steps
            * batch_size
            * sequence_length
    )

    tokens_per_second = (
            total_tokens / elapsed
    )

    peak_vram = (
            torch.cuda.max_memory_allocated()
            / 1024**3
    )

    print(
        f"Time: {elapsed:.3f} s"
    )

    print(
        f"Peak VRAM: {peak_vram:.2f} GB"
    )

    print(
        f"Loss: {loss.item():.6f}"
    )

    print(
        f"Throughput: "
        f"{tokens_per_second:,.0f} tokens/sec"
    )

    assert torch.isfinite(loss)

    print(
        "GPU TRANSFORMER BENCHMARK PASSED"
    )


if __name__ == "__main__":
    main()