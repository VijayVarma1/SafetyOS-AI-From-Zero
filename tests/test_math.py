from math_engine.scalar import Scalar


def test_scalar_creation():
    x = Scalar(5)

    assert x.value == 5.0
    assert x.gradient == 0.0


def test_scalar_addition():
    x = Scalar(2)
    y = Scalar(3)

    z = x + y

    assert z.value == 5.0


def test_scalar_addition_with_number():
    x = Scalar(2)

    z = x + 3

    assert z.value == 5.0


def test_scalar_multiplication():
    x = Scalar(2)
    y = Scalar(3)

    z = x * y

    assert z.value == 6.0


def test_scalar_multiplication_with_number():
    x = Scalar(2)

    z = x * 3

    assert z.value == 6.0


def test_addition_gradient():
    x = Scalar(2)
    y = Scalar(3)

    z = x + y
    z.backward()

    assert x.gradient == 1.0
    assert y.gradient == 1.0


def test_multiplication_gradient():
    x = Scalar(2)
    y = Scalar(3)

    z = x * y
    z.backward()

    assert x.gradient == 3.0
    assert y.gradient == 2.0


def test_power_gradient():
    x = Scalar(3)

    z = x ** 2
    z.backward()

    assert z.value == 9.0
    assert x.gradient == 6.0


def test_complex_expression_gradient():
    x = Scalar(2)
    y = Scalar(3)

    z = x * y + x

    z.backward()

    assert z.value == 8.0
    assert x.gradient == 4.0
    assert y.gradient == 2.0


def test_tanh():
    x = Scalar(0)

    y = x.tanh()

    assert abs(y.value) < 1e-12


def test_gradient_accumulation():
    x = Scalar(2)

    y = x * x
    y.backward()

    assert y.value == 4.0
    assert x.gradient == 4.0


if __name__ == "__main__":
    test_scalar_creation()
    test_scalar_addition()
    test_scalar_addition_with_number()
    test_scalar_multiplication()
    test_scalar_multiplication_with_number()
    test_addition_gradient()
    test_multiplication_gradient()
    test_power_gradient()
    test_complex_expression_gradient()
    test_tanh()
    test_gradient_accumulation()

    print("ALL TESTS PASSED")