class Scalar:
    def __init__(self, value, parents=(), operation=""):
        self.value = float(value)
        self.gradient = 0.0
        self.parents = set(parents)
        self.operation = operation
        self._backward = lambda: None

    def __repr__(self):
        return f"Scalar({self.value})"

    def __add__(self, other):
        other = other if isinstance(other, Scalar) else Scalar(other)

        result = Scalar(
            self.value + other.value,
            parents=(self, other),
            operation="+",
            )

        def backward():
            self.gradient += result.gradient
            other.gradient += result.gradient

        result._backward = backward
        return result

    def __radd__(self, other):
        return self + other

    def __neg__(self):
        result = Scalar(
            -self.value,
            parents=(self,),
            operation="neg",
        )

        def backward():
            self.gradient -= result.gradient

        result._backward = backward
        return result

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __mul__(self, other):
        other = other if isinstance(other, Scalar) else Scalar(other)

        result = Scalar(
            self.value * other.value,
            parents=(self, other),
            operation="*",
            )

        def backward():
            self.gradient += other.value * result.gradient
            other.gradient += self.value * result.gradient

        result._backward = backward
        return result

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        other = other if isinstance(other, Scalar) else Scalar(other)

        return self * (other ** -1)

    def __rtruediv__(self, other):
        return Scalar(other) * (self ** -1)

    def __pow__(self, exponent):
        if isinstance(exponent, Scalar):
            exponent = exponent.value

        result = Scalar(
            self.value ** exponent,
            parents=(self,),
            operation=f"**{exponent}",
            )

        def backward():
            if self.value != 0:
                self.gradient += (
                        exponent
                        * (self.value ** (exponent - 1))
                        * result.gradient
                )

        result._backward = backward
        return result

    def tanh(self):
        value = (2.0 / (1.0 + self._exp(-2.0 * self.value))) - 1.0

        result = Scalar(
            value,
            parents=(self,),
            operation="tanh",
        )

        def backward():
            self.gradient += (
                    (1.0 - result.value ** 2)
                    * result.gradient
            )

        result._backward = backward
        return result

    @staticmethod
    def _exp(value):
        # We intentionally implement exp without importing an ML library.
        # math.exp is part of Python's standard library and is mathematically
        # fundamental rather than an AI implementation.
        import math
        return math.exp(value)

    def backward(self):
        topology = []
        visited = set()

        def build(node):
            if node not in visited:
                visited.add(node)

                for parent in node.parents:
                    build(parent)

                topology.append(node)

        build(self)

        self.gradient = 1.0

        for node in reversed(topology):
            node._backward()

    def zero_gradient(self):
        topology = []
        visited = set()

        def build(node):
            if node not in visited:
                visited.add(node)

                for parent in node.parents:
                    build(parent)

                topology.append(node)

        build(self)

        for node in topology:
            node.gradient = 0.0