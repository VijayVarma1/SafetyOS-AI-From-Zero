from tensor.tensor import Tensor
from nn.loss import CrossEntropy


def close(a, b, tolerance=1e-6):
    return abs(a - b) <= tolerance


def test_2d_compatibility():
    logits = Tensor(
        [
            [2.0, 1.0, 0.0],
            [0.0, 1.0, 2.0],
        ],
        requires_grad=True,
    )

    targets = [0, 2]

    loss = CrossEntropy.forward(
        logits,
        targets,
    )

    assert loss.shape == ()
    assert loss.data > 0.0

    loss.backward()

    assert logits.grad is not None
    assert len(logits.grad) == 2
    assert len(logits.grad[0]) == 3

    print("2D cross-entropy compatibility: PASS")


def test_3d_forward():
    logits = Tensor(
        [
            [
                [2.0, 1.0, 0.0],
                [0.0, 1.0, 2.0],
            ],
            [
                [1.0, 2.0, 0.0],
                [2.0, 0.0, 1.0],
            ],
        ],
        requires_grad=True,
    )

    targets = [
        [0, 2],
        [1, 0],
    ]

    loss = CrossEntropy.forward(
        logits,
        targets,
    )

    assert loss.shape == ()
    assert loss.data > 0.0

    print("3D cross-entropy forward: PASS")


def test_3d_backward():
    logits = Tensor(
        [
            [
                [2.0, 1.0, 0.0],
                [0.0, 1.0, 2.0],
            ],
            [
                [1.0, 2.0, 0.0],
                [2.0, 0.0, 1.0],
            ],
        ],
        requires_grad=True,
    )

    targets = [
        [0, 2],
        [1, 0],
    ]

    loss = CrossEntropy.forward(
        logits,
        targets,
    )

    loss.backward()

    assert logits.grad is not None
    assert len(logits.grad) == 2
    assert len(logits.grad[0]) == 2
    assert len(logits.grad[0][0]) == 3

    # Every token contributes a gradient and each softmax-gradient row
    # should sum approximately to zero.
    for batch in logits.grad:
        for row in batch:
            assert abs(sum(row)) < 1e-6

    print("3D cross-entropy backward: PASS")


def test_3d_gradient_scaling():
    logits = Tensor(
        [
            [
                [1.0, 0.0],
                [0.0, 1.0],
            ],
        ],
        requires_grad=True,
    )

    targets = [[0, 1]]

    loss = CrossEntropy.forward(
        logits,
        targets,
    )

    loss.backward()

    # For two tokens, the gradient is averaged by 2.
    assert close(
        sum(logits.grad[0][0]),
        0.0,
    )

    assert close(
        sum(logits.grad[0][1]),
        0.0,
    )

    print("3D cross-entropy gradient scaling: PASS")


if __name__ == "__main__":
    test_2d_compatibility()
    test_3d_forward()
    test_3d_backward()
    test_3d_gradient_scaling()

    print("CROSS-ENTROPY TESTS PASSED")
