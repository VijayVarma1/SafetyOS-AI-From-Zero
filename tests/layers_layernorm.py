import math
import random

from tensor.tensor import Tensor
from nn.module import Module, Parameter


class Linear(Module):
    def __init__(self, input_size, output_size):
        super().__init__()

        limit = 1.0 / math.sqrt(input_size)

        weights = [
            [
                random.uniform(-limit, limit)
                for _ in range(output_size)
            ]
            for _ in range(input_size)
        ]

        bias = [0.0 for _ in range(output_size)]

        self.weight = Parameter(
            Tensor(weights, requires_grad=True)
        )

        self.bias = Parameter(
            Tensor(bias, requires_grad=True)
        )

        self.register_parameter("weight", self.weight)
        self.register_parameter("bias", self.bias)

    def forward(self, x):
        output = x @ self.weight.tensor

        # Broadcast bias across every leading dimension.
        def broadcast_bias(shape, bias):
            if not shape:
                return list(bias)

            if shape[-1] != len(bias):
                raise ValueError(
                    f"Linear output feature dimension {shape[-1]} "
                    f"does not match bias size {len(bias)}."
                )

            if len(shape) == 1:
                return list(bias)

            def build(depth):
                if depth == len(shape) - 1:
                    return list(bias)

                return [
                    build(depth + 1)
                    for _ in range(shape[depth])
                ]

            return build(0)

        expanded_bias = Tensor(
            broadcast_bias(output.shape, self.bias.data),
            requires_grad=self.bias.tensor.requires_grad,
            parents=(self.bias.tensor,),
            operation="broadcast_bias",
        )

        def backward():
            if not self.bias.tensor.requires_grad:
                return

            if output.grad is None:
                return

            gradient = [
                0.0 for _ in range(len(self.bias.data))
            ]

            def accumulate(node):
                if isinstance(node, list):
                    if node and not isinstance(node[0], list):
                        if len(node) != len(gradient):
                            raise ValueError(
                                "Linear bias gradient has an unexpected "
                                f"feature dimension: {len(node)}."
                            )

                        for j, value in enumerate(node):
                            gradient[j] += value
                        return

                    for child in node:
                        accumulate(child)
                    return

                raise TypeError(
                    "Linear bias backward expected a nested gradient "
                    f"structure, received {type(node).__name__}."
                )

            accumulate(output.grad)

            self.bias.tensor._accumulate_grad(gradient)

        expanded_bias._backward = backward

        return output + expanded_bias


class ReLU(Module):
    def forward(self, x):
        return x.relu()


class GELU(Module):
    def forward(self, x):
        coefficient = math.sqrt(2.0 / math.pi)

        cubic = x ** 3
        inner = x + cubic * 0.044715
        inner = inner * coefficient

        return (
            x
            * 0.5
            * (inner.tanh() + 1.0)
        )


class Embedding(Module):
    def __init__(self, vocabulary_size, embedding_size):
        super().__init__()

        scale = 1.0 / math.sqrt(embedding_size)

        weights = [
            [
                random.uniform(-scale, scale)
                for _ in range(embedding_size)
            ]
            for _ in range(vocabulary_size)
        ]

        self.weight = Parameter(
            Tensor(weights, requires_grad=True)
        )

        self.register_parameter("weight", self.weight)

    def forward(self, token_ids):
        rows = []

        for token_id in token_ids:
            index = int(token_id)

            if not 0 <= index < self.weight.tensor.shape[0]:
                raise IndexError(
                    f"Token ID {index} outside vocabulary."
                )

            rows.append(
                list(self.weight.data[index])
            )

        result = Tensor(
            rows,
            requires_grad=True,
            parents=(self.weight.tensor,),
            operation="embedding",
        )

        def backward():
            if self.weight.tensor.requires_grad:
                gradient = self.weight.tensor._zeros_like(
                    self.weight.tensor.data
                )

                if result.grad is None:
                    return

                for output_row, token_id in zip(
                    result.grad,
                    token_ids
                ):
                    index = int(token_id)

                    for j, value in enumerate(output_row):
                        gradient[index][j] += value

                self.weight.tensor._accumulate_grad(
                    gradient
                )

        result._backward = backward

        return result


class LayerNorm(Module):
    """
    Layer normalization over the final dimension.

    Supports arbitrary tensor rank >= 1.

    Examples:
        [S,H]       -> normalize each S row
        [B,S,H]     -> normalize each B,S row
        [B,S,H,...] -> normalize every final-dimension vector

    Parameters:
        gamma: learned scale, shape [H]
        beta:  learned shift, shape [H]
    """

    def __init__(self, dimension, epsilon=1e-5):
        super().__init__()

        self.dimension = dimension
        self.epsilon = epsilon

        self.gamma = Parameter(
            Tensor(
                [1.0 for _ in range(dimension)],
                requires_grad=True
            )
        )

        self.beta = Parameter(
            Tensor(
                [0.0 for _ in range(dimension)],
                requires_grad=True
            )
        )

        self.register_parameter("gamma", self.gamma)
        self.register_parameter("beta", self.beta)

    @staticmethod
    def _flatten_last_dimension(data, dimension):
        rows = []

        def walk(node):
            if not isinstance(node, list):
                raise ValueError(
                    "LayerNorm input must have at least one dimension."
                )

            if len(node) == dimension:
                if any(isinstance(value, list) for value in node):
                    for child in node:
                        walk(child)
                    return

                rows.append(node)
                return

            for child in node:
                walk(child)

        walk(data)
        return rows

    @staticmethod
    def _map_rows_to_shape(rows, shape, dimension):
        iterator = iter(rows)

        def build(depth, current_shape):
            if len(current_shape) == 1:
                return list(next(iterator))

            return [
                build(depth + 1, current_shape[1:])
                for _ in range(current_shape[0])
            ]

        return build(0, shape)

    def forward(self, x):
        if x.ndim < 1:
            raise ValueError(
                "LayerNorm requires a tensor with at least one dimension."
            )

        if x.shape[-1] != self.dimension:
            raise ValueError(
                f"LayerNorm expected final dimension "
                f"{self.dimension}, received {x.shape[-1]}."
            )

        rows = self._flatten_last_dimension(
            x.data,
            self.dimension
        )

        normalized_rows = []
        inverses = []

        output_rows = []

        for row in rows:
            mean = sum(row) / self.dimension

            variance = (
                sum(
                    (value - mean) ** 2
                    for value in row
                )
                / self.dimension
            )

            inverse = 1.0 / math.sqrt(
                variance + self.epsilon
            )

            normalized = [
                (value - mean) * inverse
                for value in row
            ]

            output = [
                normalized[i] * self.gamma.data[i]
                + self.beta.data[i]
                for i in range(self.dimension)
            ]

            normalized_rows.append(normalized)
            inverses.append(inverse)
            output_rows.append(output)

        result_data = self._map_rows_to_shape(
            output_rows,
            x.shape,
            self.dimension
        )

        result = Tensor(
            result_data,
            requires_grad=(
                x.requires_grad
                or self.gamma.tensor.requires_grad
                or self.beta.tensor.requires_grad
            ),
            parents=(
                x,
                self.gamma.tensor,
                self.beta.tensor,
            ),
            operation="layernorm",
        )

        def backward():
            if result.grad is None:
                return

            grad_rows = self._flatten_last_dimension(
                result.grad,
                self.dimension
            )

            gamma_gradient = [
                0.0 for _ in range(self.dimension)
            ]

            beta_gradient = [
                0.0 for _ in range(self.dimension)
            ]

            for row_index, row_grad in enumerate(grad_rows):
                normalized = normalized_rows[row_index]

                for j in range(self.dimension):
                    gradient = row_grad[j]

                    gamma_gradient[j] += (
                        gradient * normalized[j]
                    )

                    beta_gradient[j] += gradient

            if self.gamma.tensor.requires_grad:
                self.gamma.tensor._accumulate_grad(
                    gamma_gradient
                )

            if self.beta.tensor.requires_grad:
                self.beta.tensor._accumulate_grad(
                    beta_gradient
                )

            if x.requires_grad:
                input_rows = []

                gamma_values = self.gamma.data
                n = self.dimension

                for row_index, row_grad in enumerate(grad_rows):
                    normalized = normalized_rows[row_index]
                    inverse = inverses[row_index]

                    sum_grad = 0.0
                    sum_grad_norm = 0.0

                    for j in range(n):
                        g = (
                            row_grad[j]
                            * gamma_values[j]
                        )

                        sum_grad += g
                        sum_grad_norm += (
                            g * normalized[j]
                        )

                    dx = [0.0] * n

                    for j in range(n):
                        g = (
                            row_grad[j]
                            * gamma_values[j]
                        )

                        dx[j] = (
                            inverse
                            / n
                            * (
                                n * g
                                - sum_grad
                                - normalized[j]
                                * sum_grad_norm
                            )
                        )

                    input_rows.append(dx)

                input_gradient = self._map_rows_to_shape(
                    input_rows,
                    x.shape,
                    self.dimension
                )

                x._accumulate_grad(
                    input_gradient
                )

        result._backward = backward

        return result


class Softmax(Module):
    def __init__(self, axis=-1):
        super().__init__()

        self.axis = axis

    def forward(self, x):
        if x.ndim != 2:
            raise ValueError(
                "Softmax currently expects a 2D tensor."
            )

        probabilities = []

        for row in x.data:
            maximum = max(row)

            exponentials = [
                math.exp(value - maximum)
                for value in row
            ]

            total = sum(exponentials)

            probabilities.append([
                value / total
                for value in exponentials
            ])

        result = Tensor(
            probabilities,
            requires_grad=x.requires_grad,
            parents=(x,),
            operation="softmax",
        )

        def backward():
            if not x.requires_grad:
                return

            if result.grad is None:
                return

            input_gradient = []

            for probability_row, gradient_row in zip(
                result.data,
                result.grad
            ):
                dot = sum(
                    p * g
                    for p, g in zip(
                        probability_row,
                        gradient_row
                    )
                )

                input_gradient.append([
                    p * (g - dot)
                    for p, g in zip(
                        probability_row,
                        gradient_row
                    )
                ])

            x._accumulate_grad(
                input_gradient
            )

        result._backward = backward

        return result
