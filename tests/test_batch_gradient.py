from tensor.tensor import Tensor


def close(a, b, tolerance=1e-5):
    return abs(a - b) < tolerance


def test_batched_matmul_gradient_values():
    x_data = [
        [
            [1.0, 2.0],
            [3.0, 4.0],
        ],
        [
            [5.0, 6.0],
            [7.0, 8.0],
        ],
    ]

    w_data = [
        [
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        [
            [2.0, 0.0],
            [0.0, 2.0],
        ],
    ]

    x = Tensor(
        x_data,
        requires_grad=True,
    )

    w = Tensor(
        w_data,
        requires_grad=True,
    )

    y = x @ w

    loss = y.sum()

    loss.backward()

    # ---------------------------------------------------------
    # Analytical gradients
    #
    # Since loss = sum(Y):
    #
    # dL/dX = dL/dY @ W^T
    # dL/dW = X^T @ dL/dY
    # ---------------------------------------------------------

    expected_x_grad = [
        [
            [1.0, 1.0],
            [1.0, 1.0],
        ],
        [
            [2.0, 2.0],
            [2.0, 2.0],
        ],
    ]

    expected_w_grad = [
        [
            [4.0, 4.0],
            [6.0, 6.0],
        ],
        [
            [12.0, 12.0],
            [14.0, 14.0],
        ],
    ]

    for b in range(2):
        for i in range(2):
            for j in range(2):
                assert close(
                    x.grad[b][i][j],
                    expected_x_grad[b][i][j],
                )

    for b in range(2):
        for i in range(2):
            for j in range(2):
                assert close(
                    w.grad[b][i][j],
                    expected_w_grad[b][i][j],
                )

    print("X gradients:", x.grad)
    print("W gradients:", w.grad)

    print(
        "BATCHED MATMUL GRADIENT VALUES PASSED"
    )


if __name__ == "__main__":
    test_batched_matmul_gradient_values()