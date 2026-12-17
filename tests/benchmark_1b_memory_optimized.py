import gc
import time

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


VOCAB_SIZE = 32768
D_MODEL = 2048
N_HEADS = 16
N_LAYERS = 24
FFN_DIM = 5504
CONTEXT_LENGTH = 512

BATCH_SIZE = 1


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

    def forward(self, x, causal_mask):

        def run_block(hidden):
            return self.block(
                hidden,
                src_mask=causal_mask,
            )

        return checkpoint(
            run_block,
            x,
            use_reentrant=False,
        )


class SafetyOS1BMemoryModel(nn.Module):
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

        # Tie the output projection to the token embedding.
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
                        nn.init.zeros_(
                            module.bias
                        )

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

        for block in self.blocks:
            x = block(
                x,
                causal_mask,
            )

        x = self.norm(x)

        return self.lm_head(x)


def parameter_count(model):
    return sum(
        parameter.numel()
        for parameter in model.parameters()
    )


def gb(value):
    return value / (1024 ** 3)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available."
        )

    device = torch.device("cuda")

    total_vram = (
        torch.cuda.get_device_properties(0)
        .total_memory
    )

    print(
        f"GPU: {torch.cuda.get_device_name(0)}"
    )

    print(
        f"Total VRAM: "
        f"{gb(total_vram):.2f} GB"
    )

    print()
    print("=" * 72)
    print(
        "SAFETYOS-1B MEMORY-OPTIMIZED BENCHMARK"
    )
    print("=" * 72)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    gc.collect()

    model = None
    optimizer = None
    tokens = None
    targets = None
    logits = None
    loss = None

    try:
        print("Constructing 1B model...")

        # The model is stored in FP16 to minimize parameter,
        # activation, and gradient memory.
        model = SafetyOS1BMemoryModel().to(
            device=device,
            dtype=torch.float16,
        )

        parameters = parameter_count(model)

        print(
            f"Parameters: {parameters:,}"
        )

        print(
            f"Parameters: "
            f"{parameters / 1e9:.3f}B"
        )

        tokens = torch.randint(
            0,
            VOCAB_SIZE,
            (
                BATCH_SIZE,
                CONTEXT_LENGTH,
            ),
            device=device,
            dtype=torch.long,
        )

        targets = torch.randint(
            0,
            VOCAB_SIZE,
            (
                BATCH_SIZE,
                CONTEXT_LENGTH,
            ),
            device=device,
            dtype=torch.long,
        )

        # SGD is intentionally used here.
        #
        # We are measuring whether the model + gradients + activations
        # can fit inside 12 GB. Adam would add large optimizer states
        # and answer a different question.
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=1e-4,
        )

        print(
            "Running one memory-optimized "
            "forward/backward/update step..."
        )

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        start = time.perf_counter()

        optimizer.zero_grad(
            set_to_none=True
        )

        with torch.amp.autocast(
                "cuda",
                dtype=torch.float16,
        ):
            logits = model(tokens)

            # Compute loss in FP32 for stability.
            loss = nn.functional.cross_entropy(
                logits.float().reshape(
                    -1,
                    VOCAB_SIZE,
                ),
                targets.reshape(-1),
            )

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite loss: {loss.item()}"
            )

        # No GradScaler here.
        #
        # GradScaler cannot unscale gradients belonging to
        # FP16 model parameters. This benchmark intentionally
        # keeps parameters in FP16 to minimize memory.
        loss.backward()

        # Gradient clipping improves numerical stability.
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )

        optimizer.step()

        torch.cuda.synchronize()

        elapsed = (
                time.perf_counter() - start
        )

        peak_allocated = (
            torch.cuda.max_memory_allocated()
        )

        peak_reserved = (
            torch.cuda.max_memory_reserved()
        )

        print()
        print(
            f"Loss: {loss.item():.6f}"
        )

        print(
            f"Peak allocated VRAM: "
            f"{gb(peak_allocated):.2f} GB"
        )

        print(
            f"Peak reserved VRAM: "
            f"{gb(peak_reserved):.2f} GB"
        )

        print(
            f"Step time: {elapsed:.3f} s"
        )

        tokens_processed = (
                BATCH_SIZE * CONTEXT_LENGTH
        )

        throughput = (
                tokens_processed / elapsed
        )

        print(
            f"Tokens processed: "
            f"{tokens_processed:,}"
        )

        print(
            f"Step throughput: "
            f"{throughput:,.0f} tokens/sec"
        )

        print()

        memory_fits = (
                peak_allocated <= total_vram
        )

        if memory_fits:
            print(
                "GPU MEMORY FIT: PASS"
            )
        else:
            print(
                "GPU MEMORY FIT: FAIL"
            )

        assert memory_fits

        assert torch.isfinite(loss)

        print(
            "1B MEMORY-OPTIMIZED "
            "BENCHMARK PASSED"
        )

    except torch.cuda.OutOfMemoryError as exc:
        print()
        print(
            "CUDA OUT OF MEMORY"
        )

        print(
            f"Allocated at failure: "
            f"{gb(torch.cuda.memory_allocated()):.2f} GB"
        )

        print(
            f"Reserved at failure: "
            f"{gb(torch.cuda.memory_reserved()):.2f} GB"
        )

        raise RuntimeError(
            "The current 1B configuration "
            "does not fit within the GPU memory."
        ) from exc

    finally:
        optimizer = None
        model = None
        tokens = None
        targets = None
        logits = None
        loss = None

        torch.cuda.empty_cache()
        gc.collect()


if __name__ == "__main__":
    main()