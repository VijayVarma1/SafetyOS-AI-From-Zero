from tensor.tensor import Tensor


def test_rank3_shape():
    x = Tensor([
        [
            [1.0, 2.0],
            [3.0, 4.0],
        ],
        [
            [5.0, 6.0],
            [7.0, 8.0],
        ],
    ])

    assert x.shape == (2, 2, 2)
    assert x.ndim == 3

    print("Rank-3 tensor:", x.shape)


def test_batched_matmul():
    x = Tensor([
        [
            [1.0, 2.0],
            [3.0, 4.0],
        ],
        [
            [5.0, 6.0],
            [7.0, 8.0],
        ],
    ])

    w = Tensor([
        [
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        [
            [2.0, 0.0],
            [0.0, 2.0],
        ],
    ])

    y = x @ w

    assert y.shape == (2, 2, 2)

    # Batch 0:
    #
    # [[1, 2],     [[1, 0],
    #  [3, 4]]  @  [0, 1]]
    #
    # = [[1, 2],
    #    [3, 4]]

    assert y.data[0] == [
        [1.0, 2.0],
        [3.0, 4.0],
    ]

    # Batch 1:
    #
    # [[5, 6],     [[2, 0],
    #  [7, 8]]  @  [0, 2]]
    #
    # = [[10, 12],
    #    [14, 16]]

    assert y.data[1] == [
        [10.0, 12.0],
        [14.0, 16.0],
    ]

    print("Batched matmul:", y.data)


def test_batched_matmul_gradient():
    x = Tensor([
        [
            [1.0, 2.0],
            [3.0, 4.0],
        ],
        [
            [5.0, 6.0],
            [7.0, 8.0],
        ],
    ], requires_grad=True)

    w = Tensor([
        [
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        [
            [2.0, 0.0],
            [0.0, 2.0],
        ],
    ], requires_grad=True)

    y = x @ w

    loss = y.sum()

    loss.backward()

    assert x.grad is not None
    assert w.grad is not None

    print("Batched matmul gradients: PASS")


if __name__ == "__main__":
    test_rank3_shape()
    test_batched_matmul()
    test_batched_matmul_gradient()

    print("BATCH TENSOR TESTS PASSED")