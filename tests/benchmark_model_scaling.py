import gc
import time

import torch
import torch.nn as nn


CONFIGS = [
    {
        "name": "100M",
        "vocab_size": 32768,
        "d_model": 768,
        "n_heads": 12,
        "n_layers": 8,
        "ffn_dim": 3072,
        "context_length": 512,
    },
    {
        "name": "300M",
        "vocab_size": 32768,
        "d_model": 1024,
        "n_heads": 16,
        "n_layers": 12,
        "ffn_dim": 4096,
        "context_length": 512,
    },
    {
        "name": "1B",
        "vocab_size": 32768,
        "d_model": 2048,
        "n_heads": 16,
        "n_layers": 24,
        "ffn_dim": 5504,
        "context_length": 512,
    },
]


class BenchmarkTransformer(nn.Module):
    def __init__(
            self,
            vocab_size,
            d_model,
            n_heads,
            n_layers,
            ffn_dim,
            context_length,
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
            dim_feedforward=ffn_dim,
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
                if isinstance(module, nn.Linear):
                    if module is self.lm_head:
                        continue

                    nn.init.normal_(
                        module.weight,
                        mean=0.0,
                        std=0.02,
                    )

                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

    def forward(self, tokens):
        sequence_length = tokens.shape[1]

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


def count_parameters(model):
    return sum(
        parameter.numel()
        for parameter in model.parameters()
    )


def benchmark(config):
    device = torch.device("cuda")

    print()
    print("=" * 72)
    print(f"TESTING {config['name']}")
    print("=" * 72)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    gc.collect()

    model = None
    optimizer = None
    scaler = None

    try:
        model = BenchmarkTransformer(
            **{
                key: value
                for key, value in config.items()
                if key != "name"
            }
        ).to(device)

        parameter_count = count_parameters(model)

        print(
            f"Parameters: "
            f"{parameter_count:,} "
            f"({parameter_count / 1e9:.3f}B)"
        )

        # IMPORTANT:
        # Batch size is deliberately tiny because the goal is
        # determining whether the model can perform a complete
        # forward/backward/update step on this 12 GB GPU.
        batch_size = 1
        sequence_length = 512

        tokens = torch.randint(
            0,
            config["vocab_size"],
            (
                batch_size,
                sequence_length,
            ),
            device=device,
            dtype=torch.long,
        )

        targets = torch.randint(
            0,
            config["vocab_size"],
            (
                batch_size,
                sequence_length,
            ),
            device=device,
            dtype=torch.long,
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=1e-4,
        )

        scaler = torch.cuda.amp.GradScaler(
            enabled=True,
        )

        # One warm-up step.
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
                f"Non-finite loss: {loss.item()}"
            )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )

        scaler.step(optimizer)
        scaler.update()

        torch.cuda.synchronize()

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        # Timed steps.
        timed_steps = 3

        start = time.perf_counter()

        for _ in range(timed_steps):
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
                    f"Non-finite training loss: "
                    f"{loss.item()}"
                )

            scaler.scale(loss).backward()

            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            scaler.step(optimizer)
            scaler.update()

        torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

        processed_tokens = (
                timed_steps
                * batch_size
                * sequence_length
        )

        tokens_per_second = (
                processed_tokens / elapsed
        )

        peak_vram = (
                torch.cuda.max_memory_allocated()
                / 1024**3
        )

        reserved_vram = (
                torch.cuda.max_memory_reserved()
                / 1024**3
        )

        print(
            f"Loss: {loss.item():.6f}"
        )
        print(
            f"Peak allocated VRAM: "
            f"{peak_vram:.2f} GB"
        )
        print(
            f"Peak reserved VRAM: "
            f"{reserved_vram:.2f} GB"
        )
        print(
            f"Throughput: "
            f"{tokens_per_second:,.0f} tokens/sec"
        )

        del optimizer
        del scaler
        del model
        del tokens
        del targets
        del logits
        del loss

        torch.cuda.empty_cache()
        gc.collect()

        return {
            "name": config["name"],
            "parameters": parameter_count,
            "vram_gb": peak_vram,
            "tokens_per_second": tokens_per_second,
            "status": "PASS",
        }

    except torch.cuda.OutOfMemoryError as exc:
        print("CUDA OUT OF MEMORY")

        del optimizer
        del scaler
        del model

        torch.cuda.empty_cache()
        gc.collect()

        print(
            f"OOM detail: {str(exc).splitlines()[0]}"
        )

        return {
            "name": config["name"],
            "parameters": (
                count_parameters(model)
                if model is not None
                else 0
            ),
            "vram_gb": None,
            "tokens_per_second": None,
            "status": "OOM",
        }

    except Exception as exc:
        print(
            f"FAILED: {type(exc).__name__}: {exc}"
        )

        del optimizer
        del scaler
        del model

        torch.cuda.empty_cache()
        gc.collect()

        return {
            "name": config["name"],
            "parameters": 0,
            "vram_gb": None,
            "tokens_per_second": None,
            "status": "FAIL",
        }


def main():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available."
        )

    print(
        f"GPU: {torch.cuda.get_device_name(0)}"
    )

    total_vram = (
            torch.cuda.get_device_properties(0)
            .total_memory
            / 1024**3
    )

    print(
        f"GPU VRAM: {total_vram:.2f} GB"
    )

    results = []

    for config in CONFIGS:
        result = benchmark(config)
        results.append(result)

    print()
    print("=" * 72)
    print("MODEL SCALING SUMMARY")
    print("=" * 72)

    print(
        f"{'Model':<10}"
        f"{'Params':>14}"
        f"{'VRAM':>12}"
        f"{'Tokens/s':>16}"
        f"{'Status':>10}"
    )

    for result in results:
        parameters = (
            f"{result['parameters'] / 1e9:.3f}B"
            if result["parameters"]
            else "-"
        )

        vram = (
            f"{result['vram_gb']:.2f} GB"
            if result["vram_gb"] is not None
            else "-"
        )

        throughput = (
            f"{result['tokens_per_second']:,.0f}"
            if result["tokens_per_second"]
               is not None
            else "-"
        )

        print(
            f"{result['name']:<10}"
            f"{parameters:>14}"
            f"{vram:>12}"
            f"{throughput:>16}"
            f"{result['status']:>10}"
        )

    print()
    print(
        "MODEL SCALING BENCHMARK COMPLETE"
    )


if __name__ == "__main__":
    main()