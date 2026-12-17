import os
import tempfile

import torch

from nn.cpu_adam import CPUAdam


def main():
    torch.manual_seed(123)

    parameter = torch.nn.Parameter(
        torch.tensor(
            [1.0, -2.0, 3.0],
            dtype=torch.float16,
        ),
        requires_grad=True,
    )

    optimizer = CPUAdam(
        [parameter],
        learning_rate=0.01,
    )

    original = parameter.detach().clone()

    parameter.grad = torch.tensor(
        [0.5, -0.25, 1.0],
        dtype=torch.float16,
    )

    optimizer.step()

    updated = parameter.detach().clone()

    assert not torch.equal(
        original,
        updated,
    )

    state = optimizer.state_dict()

    assert optimizer.step_count == 1
    assert state["step_count"] == 1
    assert len(state["m"]) == 1
    assert len(state["v"]) == 1

    # Windows keeps NamedTemporaryFile handles open, which can
    # prevent torch.save from reopening the same file. Create the
    # path first, close the handle, then let PyTorch own the file.
    with tempfile.TemporaryDirectory() as temp_dir:
        checkpoint_path = os.path.join(
            temp_dir,
            "cpu_adam_state.pt",
        )

        torch.save(
            state,
            checkpoint_path,
        )

        loaded_state = torch.load(
            checkpoint_path,
            map_location="cpu",
        )

    parameter.grad = torch.tensor(
        [0.25, -0.5, 0.75],
        dtype=torch.float16,
    )

    optimizer.load_state_dict(
        loaded_state,
    )

    optimizer.step()

    assert optimizer.step_count == 2
    assert torch.isfinite(
        parameter
    ).all()

    print(
        "CPU ADAM PARAMETER UPDATE: PASS"
    )
    print(
        "CPU ADAM MOMENT STATE: PASS"
    )
    print(
        "CPU ADAM CHECKPOINT STATE: PASS"
    )
    print(
        "CPU ADAM SECOND STEP: PASS"
    )
    print(
        "CPU ADAM TESTS PASSED"
    )


if __name__ == "__main__":
    main()
