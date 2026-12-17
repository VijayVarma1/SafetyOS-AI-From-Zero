import torch


def main():
    assert torch.cuda.is_available()

    from training.local_1b_pilot import (
        SafetyOS1B,
        parameter_count,
        encode_bytes,
        sample_batch,
        VOCAB_SIZE,
        CONTEXT_LENGTH,
    )

    model = SafetyOS1B().to(
        device="cuda",
        dtype=torch.float16,
    )

    params = parameter_count(model)
    assert 0.9e9 <= params <= 1.1e9

    text = (
        "Safety is important. "
        "Process safety protects people. "
        "Safe work prevents incidents. "
    ) * 100

    tokens = encode_bytes(text)
    x, y = sample_batch(
        tokens,
        batch_size=1,
        context_length=CONTEXT_LENGTH,
        device="cuda",
    )

    logits = model(x)

    assert logits.shape == (
        1,
        CONTEXT_LENGTH,
        VOCAB_SIZE,
    )

    loss = torch.nn.functional.cross_entropy(
        logits.float().reshape(-1, VOCAB_SIZE),
        y.reshape(-1),
    )

    assert torch.isfinite(loss)

    loss.backward()

    peak_vram = torch.cuda.max_memory_allocated() / 1024**3

    print(f"1B parameters: {params:,}")
    print(f"Loss: {loss.item():.6f}")
    print(f"Peak VRAM: {peak_vram:.2f} GB")

    assert peak_vram < 12.0

    del model
    torch.cuda.empty_cache()

    print("1B LOCAL TRAINING CORE TEST PASSED")


if __name__ == "__main__":
    main()
