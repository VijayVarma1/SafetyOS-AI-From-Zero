from tensor.tensor import Tensor


def test_creation():
    x = Tensor(5)

    assert x.shape == ()
    assert x.ndim == 0
    assert x.numel() == 1
    assert x.data == 5.0


def test_vector():
    x = Tensor([1, 2, 3])

    assert x.shape == (3,)
    assert x.numel() == 3


def test_matrix():
    x = Tensor([
        [1, 2],
        [3, 4],
    ])

    assert x.shape == (2, 2)
    assert x.numel() == 4


def test_addition():
    a = Tensor([1, 2, 3])
    b = Tensor([4, 5, 6])

    c = a + b

    assert c.data == [5.0, 7.0, 9.0]


def test_multiplication():
    a = Tensor([2, 3, 4])
    b = Tensor([5, 6, 7])

    c = a * b

    assert c.data == [10.0, 18.0, 28.0]


def test_matmul():
    a = Tensor([
        [1, 2],
        [3, 4],
    ])

    b = Tensor([
        [5, 6],
        [7, 8],
    ])

    c = a @ b

    assert c.data == [
        [19.0, 22.0],
        [43.0, 50.0],
    ]


def test_sum():
    x = Tensor([
        [1, 2],
        [3, 4],
    ])

    assert x.sum().data == 10.0


def test_mean():
    x = Tensor([
        [1, 2],
        [3, 4],
    ])

    assert x.mean().data == 2.5


def test_relu():
    x = Tensor([-2, 0, 3])

    y = x.relu()

    assert y.data == [0.0, 0.0, 3.0]


def test_tanh():
    x = Tensor([0])

    y = x.tanh()

    assert abs(y.data[0]) < 1e-12


def test_add_gradient():
    x = Tensor([2], requires_grad=True)
    y = Tensor([3], requires_grad=True)

    z = x + y
    loss = z.sum()

    loss.backward()

    assert x.grad == [1.0]
    assert y.grad == [1.0]


def test_multiply_gradient():
    x = Tensor([2], requires_grad=True)
    y = Tensor([3], requires_grad=True)

    z = x * y
    loss = z.sum()

    loss.backward()

    assert x.grad == [3.0]
    assert y.grad == [2.0]


def test_matrix_gradient():
    x = Tensor([
        [1, 2],
        [3, 4],
    ], requires_grad=True)

    w = Tensor([
        [5, 6],
        [7, 8],
    ], requires_grad=True)

    y = x @ w
    loss = y.sum()

    loss.backward()

    assert x.grad == [
        [11.0, 15.0],
        [11.0, 15.0],
    ]

    assert w.grad == [
        [4.0, 4.0],
        [6.0, 6.0],
    ]


def test_relu_gradient():
    x = Tensor([-2, 0, 3], requires_grad=True)

    y = x.relu()
    loss = y.sum()

    loss.backward()

    assert x.grad == [0.0, 0.0, 1.0]


def test_tanh_gradient():
    x = Tensor([0], requires_grad=True)

    y = x.tanh()
    loss = y.sum()

    loss.backward()

    assert abs(x.grad[0] - 1.0) < 1e-12


def test_power_gradient():
    x = Tensor([3], requires_grad=True)

    y = x ** 2
    loss = y.sum()

    loss.backward()

    assert y.data == [9.0]
    assert x.grad == [6.0]


if __name__ == "__main__":
    test_creation()
    test_vector()
    test_matrix()
    test_addition()
    test_multiplication()
    test_matmul()
    test_sum()
    test_mean()
    test_relu()
    test_tanh()
    test_add_gradient()
    test_multiply_gradient()
    test_matrix_gradient()
    test_relu_gradient()
    test_tanh_gradient()
    test_power_gradient()

    print("TENSOR + AUTOGRAD TESTS PASSED")