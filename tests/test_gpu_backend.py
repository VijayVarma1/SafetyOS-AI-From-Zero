import time

import torch


def main():
    assert torch.cuda.is_available()

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)

    print(f"GPU: {gpu_name}")
    print(
        f"VRAM total: "
        f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
    )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    batch_size = 2
    sequence_length = 512
    dimension = 768

    x = torch.randn(
        batch_size,
        sequence_length,
        dimension,
        device=device,
        dtype=torch.float16,
        requires_grad=True,
    )

    weight = torch.randn(
        dimension,
        dimension,
        device=device,
        dtype=torch.float16,
        requires_grad=True,
    )

    torch.cuda.synchronize()

    start = time.perf_counter()

    for _ in range(20):
        y = x @ weight
        loss = y.square().mean()
        loss.backward()

        with torch.no_grad():
            weight -= 0.001 * weight.grad
            weight.grad.zero_()

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    peak_memory = (
            torch.cuda.max_memory_allocated() / 1024**3
    )

    tokens = (
            20
            * batch_size
            * sequence_length
    )

    tokens_per_second = tokens / elapsed

    print(f"Benchmark time: {elapsed:.3f} s")
    print(f"Peak VRAM: {peak_memory:.2f} GB")
    print(f"Tokens processed: {tokens:,}")
    print(f"Approx tokens/sec: {tokens_per_second:,.0f}")

    print("GPU BACKEND TEST PASSED")


if __name__ == "__main__":
    main()