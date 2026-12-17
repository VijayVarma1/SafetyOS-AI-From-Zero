import os
import tempfile

import torch

from nn.cpu_adafactor import CPUAdafactor


def main():
    torch.manual_seed(123)

    matrix = torch.nn.Parameter(
        torch.tensor(
            [
                [1.0, -2.0, 3.0],
                [4.0, -5.0, 6.0],
            ],
            dtype=torch.float16,
        ),
        requires_grad=True,
    )

    vector = torch.nn.Parameter(
        torch.tensor(
            [0.5, -0.25, 1.0],
            dtype=torch.float16,
        ),
        requires_grad=True,
    )

    optimizer = CPUAdafactor(
        [matrix, vector],
        learning_rate=1e-2,
    )

    original_matrix = matrix.detach().clone()
    original_vector = vector.detach().clone()

    matrix.grad = torch.tensor(
        [
            [0.5, -0.25, 1.0],
            [0.75, -0.5, 0.25],
        ],
        dtype=torch.float16,
    )

    vector.grad = torch.tensor(
        [0.25, -0.5, 0.75],
        dtype=torch.float16,
    )

    optimizer.step()

    assert not torch.equal(
        original_matrix,
        matrix.detach(),
    )

    assert not torch.equal(
        original_vector,
        vector.detach(),
    )

    state = optimizer.state_dict()

    assert optimizer.step_count == 1
    assert len(state["states"]) == 2

    matrix_state = state["states"][
        str(id(matrix))
    ]

    vector_state = state["states"][
        str(id(vector))
    ]

    assert matrix_state["factored"] is True
    assert vector_state["factored"] is False

    with tempfile.TemporaryDirectory() as temp_dir:
        checkpoint = os.path.join(
            temp_dir,
            "adafactor_state.pt",
        )

        torch.save(
            state,
            checkpoint,
        )

        restored = torch.load(
            checkpoint,
            map_location="cpu",
        )

    optimizer.load_state_dict(
        restored
    )

    matrix.grad = torch.tensor(
        [
            [0.25, -0.5, 0.75],
            [0.5, -0.25, 0.5],
        ],
        dtype=torch.float16,
    )

    vector.grad = torch.tensor(
        [0.5, -0.25, 0.25],
        dtype=torch.float16,
    )

    optimizer.step()

    assert optimizer.step_count == 2
    assert torch.isfinite(
        matrix
    ).all()
    assert torch.isfinite(
        vector
    ).all()

    print(
        "ADAFACTOR PARAMETER UPDATE: PASS"
    )
    print(
        "ADAFACTOR FACTORED STATE: PASS"
    )
    print(
        "ADAFACTOR VECTOR STATE: PASS"
    )
    print(
        "ADAFACTOR CHECKPOINT STATE: PASS"
    )
    print(
        "ADAFACTOR SECOND STEP: PASS"
    )
    print(
        "ADAFACTOR TESTS PASSED"
    )


if __name__ == "__main__":
    main()
