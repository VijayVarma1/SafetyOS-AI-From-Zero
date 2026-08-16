import math


class Tensor:
    def __init__(self, data, requires_grad=False, parents=(), operation=""):
        self.data = self._deep_copy(data)
        self.requires_grad = requires_grad

        self.grad = None
        self.parents = set(parents)
        self.operation = operation
        self._backward = lambda: None

        self.shape = self._infer_shape(self.data)
        self.ndim = len(self.shape)

        if requires_grad:
            self.grad = self._zeros_like(self.data)

    # =========================================================
    # BASIC UTILITIES
    # =========================================================

    @staticmethod
    def _deep_copy(data):
        if isinstance(data, list):
            return [Tensor._deep_copy(x) for x in data]
        return float(data)

    @staticmethod
    def _infer_shape(data):
        if not isinstance(data, list):
            return ()

        if len(data) == 0:
            return (0,)

        child_shape = Tensor._infer_shape(data[0])

        for item in data:
            if Tensor._infer_shape(item) != child_shape:
                raise ValueError("Tensor has inconsistent dimensions.")

        return (len(data),) + child_shape

    @staticmethod
    def _zeros_like(data):
        if isinstance(data, list):
            return [Tensor._zeros_like(x) for x in data]
        return 0.0

    @staticmethod
    def _ones_like(data):
        if isinstance(data, list):
            return [Tensor._ones_like(x) for x in data]
        return 1.0

    @staticmethod
    def _add_data(a, b):
        if isinstance(a, list):
            return [
                Tensor._add_data(x, y)
                for x, y in zip(a, b)
            ]
        return a + b

    @staticmethod
    def _sub_data(a, b):
        if isinstance(a, list):
            return [
                Tensor._sub_data(x, y)
                for x, y in zip(a, b)
            ]
        return a - b

    @staticmethod
    def _mul_data(a, b):
        if isinstance(a, list):
            return [
                Tensor._mul_data(x, y)
                for x, y in zip(a, b)
            ]
        return a * b

    @staticmethod
    def _div_data(a, b):
        if isinstance(a, list):
            return [
                Tensor._div_data(x, y)
                for x, y in zip(a, b)
            ]
        return a / b

    @staticmethod
    def _map_data(data, function):
        if isinstance(data, list):
            return [
                Tensor._map_data(x, function)
                for x in data
            ]
        return function(data)

    @staticmethod
    def _sum_data(data):
        if isinstance(data, list):
            total = 0.0
            for item in data:
                total += Tensor._sum_data(item)
            return total
        return data

    @staticmethod
    def _scale_data(data, scalar):
        if isinstance(data, list):
            return [
                Tensor._scale_data(x, scalar)
                for x in data
            ]
        return data * scalar

    @staticmethod
    def _broadcast_scalar(value, shape):
        if not shape:
            return float(value)

        return [
            Tensor._broadcast_scalar(value, shape[1:])
            for _ in range(shape[0])
        ]

    @staticmethod
    def _sum_to_shape(data, shape):
        """
        Reduce a broadcasted gradient to the original shape.

        Supports:
            exact shape
            scalar
            [B,S,H] -> [H]
            [B,S,H] -> [B,H]
            [B,S,H] -> [S,H]
            [B,H]   -> [H]
        """

        data_shape = Tensor._infer_shape(data)

        if data_shape == shape:
            return data

        if shape == ():
            return Tensor._sum_data(data)

        if len(shape) > len(data_shape):
            raise ValueError(
                f"Cannot reduce gradient shape "
                f"{data_shape} to {shape}."
            )

        # Special case used by the Linear bias path:
        #
        #   [B,S,H] -> [B,H]
        #
        # The [B,H] value is expanded across the sequence
        # dimension, so backward must sum over S.
        if (
            len(data_shape) == 3
            and len(shape) == 2
            and shape[0] == data_shape[0]
            and shape[1] == data_shape[2]
        ):
            batch, sequence, hidden = data_shape

            reduced = [
                [0.0 for _ in range(hidden)]
                for _ in range(batch)
            ]

            for b in range(batch):
                for s in range(sequence):
                    for h in range(hidden):
                        reduced[b][h] += data[b][s][h]

            return reduced

        # The target shape is aligned to the right.
        # A dimension of 1 is a broadcast dimension.
        padding = len(data_shape) - len(shape)
        aligned_shape = (1,) * padding + shape

        for data_dim, target_dim in zip(
            data_shape,
            aligned_shape
        ):
            if target_dim != 1 and target_dim != data_dim:
                raise ValueError(
                    f"Cannot reduce gradient shape "
                    f"{data_shape} to {shape}."
                )

        def reduce_recursive(
            current,
            dimension
        ):
            target_dim = aligned_shape[dimension]

            # Last dimension.
            if dimension == len(data_shape) - 1:
                if target_dim == 1:
                    total = 0.0
                    for value in current:
                        total += value
                    return [total]

                return list(current)

            # Broadcast dimension: sum over it.
            if target_dim == 1:
                reduced = reduce_recursive(
                    current[0],
                    dimension + 1
                )

                for index in range(1, len(current)):
                    candidate = reduce_recursive(
                        current[index],
                        dimension + 1
                    )
                    reduced = Tensor._add_data(
                        reduced,
                        candidate
                    )

                return [reduced]

            return [
                reduce_recursive(
                    item,
                    dimension + 1
                )
                for item in current
            ]

        reduced = reduce_recursive(data, 0)

        # Remove dimensions introduced by left alignment.
        for _ in range(padding):
            if (
                isinstance(reduced, list)
                and len(reduced) == 1
            ):
                reduced = reduced[0]

        return reduced

    def __repr__(self):
        return f"Tensor(shape={self.shape}, data={self.data})"

    def numel(self):
        if not self.shape:
            return 1

        result = 1

        for dimension in self.shape:
            result *= dimension

        return result

    # =========================================================
    # GRADIENT
    # =========================================================

    def _accumulate_grad(self, gradient):
        if not self.requires_grad:
            return

        if self.grad is None:
            self.grad = self._zeros_like(self.data)

        self.grad = self._add_data(
            self.grad,
            gradient
        )

    def zero_grad(self):
        if self.requires_grad:
            self.grad = self._zeros_like(self.data)

    def backward(self, gradient=None):
        if not self.requires_grad:
            raise RuntimeError(
                "Cannot call backward() on a tensor "
                "that does not require gradients."
            )

        topology = []
        visited = set()

        def build(node):
            if node not in visited:
                visited.add(node)

                for parent in node.parents:
                    build(parent)

                topology.append(node)

        build(self)

        if gradient is None:
            if self.shape != ():
                raise RuntimeError(
                    "Gradient must be provided for "
                    "non-scalar tensors."
                )

            gradient = 1.0

        self.grad = gradient

        for node in reversed(topology):
            node._backward()

    # =========================================================
    # OPERAND PREPARATION / BROADCASTING
    # =========================================================

    def _prepare_other(self, other):
        other = self._ensure_tensor(other)

        # Exact shape.
        if other.shape == self.shape:
            return other, other.data

        # Scalar broadcasting.
        if other.shape == ():
            return (
                other,
                self._broadcast_scalar(
                    other.data,
                    self.shape
                )
            )

        # General NumPy-style trailing broadcasting for the
        # rank-2/rank-3 cases needed by the current NN engine.
        #
        # Examples:
        #   [B,S,H] + [H]
        #   [B,S,H] + [S,H]
        #   [B,S,H] + [B,H]
        #   [B,H]   + [H]

        target_shape = self.shape
        other_shape = other.shape

        if len(other_shape) > len(target_shape):
            raise ValueError(
                f"Shape mismatch: "
                f"{self.shape} vs {other.shape}."
            )

        # Explicitly support [B,H] -> [B,S,H].
        if (
            len(target_shape) == 3
            and len(other_shape) == 2
            and other_shape[0] == target_shape[0]
            and other_shape[1] == target_shape[2]
        ):
            batch, sequence, hidden = target_shape

            expanded = [
                [
                    list(other.data[b])
                    for _ in range(sequence)
                ]
                for b in range(batch)
            ]

            return other, expanded

        # Explicitly support [S,H] -> [B,S,H].
        if (
            len(target_shape) == 3
            and len(other_shape) == 2
            and other_shape[0] == target_shape[1]
            and other_shape[1] == target_shape[2]
        ):
            batch, sequence, hidden = target_shape

            expanded = [
                [
                    list(other.data[s])
                    for s in range(sequence)
                ]
                for _ in range(batch)
            ]

            return other, expanded

        # [H] -> [B,S,H] or [B,H].
        if (
            len(other_shape) == 1
            and other_shape[0] == target_shape[-1]
        ):
            if len(target_shape) == 2:
                expanded = [
                    list(other.data)
                    for _ in range(target_shape[0])
                ]

                return other, expanded

            if len(target_shape) == 3:
                expanded = [
                    [
                        list(other.data)
                        for _ in range(target_shape[1])
                    ]
                    for _ in range(target_shape[0])
                ]

                return other, expanded

        raise ValueError(
            f"Shape mismatch: "
            f"{self.shape} vs {other.shape}."
        )

    # =========================================================
    # ADDITION
    # =========================================================

    def add(self, other):
        other, other_data = self._prepare_other(other)

        result = Tensor(
            self._add_data(
                self.data,
                other_data
            ),
            requires_grad=(
                self.requires_grad
                or other.requires_grad
            ),
            parents=(self, other),
            operation="+",
        )

        def backward():
            if result.grad is None:
                return

            if self.requires_grad:
                gradient = self._sum_to_shape(
                    result.grad,
                    self.shape
                )

                self._accumulate_grad(gradient)

            if other.requires_grad:
                gradient = self._sum_to_shape(
                    result.grad,
                    other.shape
                )

                other._accumulate_grad(gradient)

        result._backward = backward

        return result

    def __add__(self, other):
        return self.add(other)

    def __radd__(self, other):
        return self + other

    # =========================================================
    # SUBTRACTION
    # =========================================================

    def sub(self, other):
        other, other_data = self._prepare_other(other)

        result = Tensor(
            self._sub_data(
                self.data,
                other_data
            ),
            requires_grad=(
                self.requires_grad
                or other.requires_grad
            ),
            parents=(self, other),
            operation="-",
        )

        def backward():
            if result.grad is None:
                return

            if self.requires_grad:
                gradient = self._sum_to_shape(
                    result.grad,
                    self.shape
                )

                self._accumulate_grad(gradient)

            if other.requires_grad:
                gradient = self._scale_data(
                    result.grad,
                    -1.0
                )

                gradient = self._sum_to_shape(
                    gradient,
                    other.shape
                )

                other._accumulate_grad(gradient)

        result._backward = backward

        return result

    def __sub__(self, other):
        return self.sub(other)

    def __rsub__(self, other):
        return self._ensure_tensor(other) - self

    # =========================================================
    # MULTIPLICATION
    # =========================================================

    def mul(self, other):
        other, other_data = self._prepare_other(other)

        result = Tensor(
            self._mul_data(
                self.data,
                other_data
            ),
            requires_grad=(
                self.requires_grad
                or other.requires_grad
            ),
            parents=(self, other),
            operation="*",
        )

        def backward():
            if result.grad is None:
                return

            if self.requires_grad:
                gradient = self._mul_data(
                    other_data,
                    result.grad
                )

                gradient = self._sum_to_shape(
                    gradient,
                    self.shape
                )

                self._accumulate_grad(gradient)

            if other.requires_grad:
                gradient = self._mul_data(
                    self.data,
                    result.grad
                )

                gradient = self._sum_to_shape(
                    gradient,
                    other.shape
                )

                other._accumulate_grad(gradient)

        result._backward = backward

        return result

    def __mul__(self, other):
        return self.mul(other)

    def __rmul__(self, other):
        return self * other

    # =========================================================
    # DIVISION
    # =========================================================

    def div(self, other):
        other, other_data = self._prepare_other(other)

        result = Tensor(
            self._div_data(
                self.data,
                other_data
            ),
            requires_grad=(
                self.requires_grad
                or other.requires_grad
            ),
            parents=(self, other),
            operation="/",
        )

        def backward():
            if result.grad is None:
                return

            if self.requires_grad:
                gradient = self._div_data(
                    result.grad,
                    other_data
                )

                gradient = self._sum_to_shape(
                    gradient,
                    self.shape
                )

                self._accumulate_grad(gradient)

            if other.requires_grad:
                denominator = self._mul_data(
                    other_data,
                    other_data
                )

                numerator = self._mul_data(
                    self.data,
                    result.grad
                )

                gradient = self._div_data(
                    self._scale_data(
                        numerator,
                        -1.0
                    ),
                    denominator
                )

                gradient = self._sum_to_shape(
                    gradient,
                    other.shape
                )

                other._accumulate_grad(gradient)

        result._backward = backward

        return result

    def __truediv__(self, other):
        return self.div(other)

    def __rtruediv__(self, other):
        return self._ensure_tensor(other) / self

    # =========================================================
    # POWER
    # =========================================================

    def pow(self, exponent):
        result_data = self._map_data(
            self.data,
            lambda x: x ** exponent
        )

        result = Tensor(
            result_data,
            requires_grad=self.requires_grad,
            parents=(self,),
            operation=f"**{exponent}",
        )

        def backward():
            if result.grad is None:
                return

            if self.requires_grad:
                derivative = self._map_data(
                    self.data,
                    lambda x:
                    exponent * (
                        x ** (exponent - 1)
                    )
                )

                gradient = self._mul_data(
                    derivative,
                    result.grad
                )

                self._accumulate_grad(gradient)

        result._backward = backward

        return result

    def __pow__(self, exponent):
        return self.pow(exponent)

    # =========================================================
    # NEGATION
    # =========================================================

    def neg(self):
        result = Tensor(
            self._scale_data(
                self.data,
                -1.0
            ),
            requires_grad=self.requires_grad,
            parents=(self,),
            operation="neg",
        )

        def backward():
            if result.grad is None:
                return

            if self.requires_grad:
                self._accumulate_grad(
                    self._scale_data(
                        result.grad,
                        -1.0
                    )
                )

        result._backward = backward

        return result

    def __neg__(self):
        return self.neg()

    # =========================================================
    # MATRIX MULTIPLICATION
    # =========================================================

    def matmul(self, other):
        other = self._ensure_tensor(other)

        # =====================================================
        # 2D @ 2D
        # [M,K] @ [K,N] -> [M,N]
        # =====================================================

        if self.ndim == 2 and other.ndim == 2:
            rows_a, cols_a = self.shape
            rows_b, cols_b = other.shape

            if cols_a != rows_b:
                raise ValueError(
                    f"Cannot multiply shapes "
                    f"{self.shape} and {other.shape}."
                )

            result_data = []

            for i in range(rows_a):
                row = []

                for j in range(cols_b):
                    value = 0.0

                    for k in range(cols_a):
                        value += (
                            self.data[i][k]
                            * other.data[k][j]
                        )

                    row.append(value)

                result_data.append(row)

            result = Tensor(
                result_data,
                requires_grad=(
                    self.requires_grad
                    or other.requires_grad
                ),
                parents=(self, other),
                operation="@",
            )

            def backward():
                if result.grad is None:
                    return

                if self.requires_grad:
                    gradient = (
                        Tensor(result.grad)
                        @ other.transpose()
                    )

                    self._accumulate_grad(
                        gradient.data
                    )

                if other.requires_grad:
                    gradient = (
                        self.transpose()
                        @ Tensor(result.grad)
                    )

                    other._accumulate_grad(
                        gradient.data
                    )

            result._backward = backward

            return result

        # =====================================================
        # 3D @ 2D
        #
        # [B,S,K] @ [K,N] -> [B,S,N]
        #
        # The same weight matrix is shared across every batch
        # and every sequence position.
        # =====================================================

        if self.ndim == 3 and other.ndim == 2:
            batch, rows, inner = self.shape
            rows_b, cols = other.shape

            if inner != rows_b:
                raise ValueError(
                    f"Cannot multiply shapes "
                    f"{self.shape} and {other.shape}."
                )

            result_data = []

            for b in range(batch):
                batch_result = []

                for i in range(rows):
                    row = []

                    for j in range(cols):
                        value = 0.0

                        for k in range(inner):
                            value += (
                                self.data[b][i][k]
                                * other.data[k][j]
                            )

                        row.append(value)

                    batch_result.append(row)

                result_data.append(batch_result)

            result = Tensor(
                result_data,
                requires_grad=(
                    self.requires_grad
                    or other.requires_grad
                ),
                parents=(self, other),
                operation="@",
            )

            def backward():
                if result.grad is None:
                    return

                # dX[b,i,k] =
                # sum_j dY[b,i,j] * W[k,j]
                if self.requires_grad:
                    gradient_x = []

                    for b in range(batch):
                        batch_gradient = []

                        for i in range(rows):
                            row = []

                            for k in range(inner):
                                value = 0.0

                                for j in range(cols):
                                    value += (
                                        result.grad[b][i][j]
                                        * other.data[k][j]
                                    )

                                row.append(value)

                            batch_gradient.append(row)

                        gradient_x.append(batch_gradient)

                    self._accumulate_grad(
                        gradient_x
                    )

                # dW[k,j] =
                # sum_b,i X[b,i,k] * dY[b,i,j]
                if other.requires_grad:
                    gradient_w = [
                        [
                            0.0
                            for _ in range(cols)
                        ]
                        for _ in range(inner)
                    ]

                    for b in range(batch):
                        for i in range(rows):
                            for k in range(inner):
                                for j in range(cols):
                                    gradient_w[k][j] += (
                                        self.data[b][i][k]
                                        * result.grad[b][i][j]
                                    )

                    other._accumulate_grad(
                        gradient_w
                    )

            result._backward = backward

            return result

        # =====================================================
        # 3D @ 3D
        #
        # [B,M,K] @ [B,K,N] -> [B,M,N]
        # =====================================================

        if self.ndim == 3 and other.ndim == 3:
            batch_a, rows_a, cols_a = self.shape
            batch_b, rows_b, cols_b = other.shape

            if batch_a != batch_b:
                raise ValueError(
                    "Batched matmul requires matching "
                    f"batch dimensions: "
                    f"{self.shape} vs {other.shape}."
                )

            if cols_a != rows_b:
                raise ValueError(
                    f"Cannot multiply shapes "
                    f"{self.shape} and {other.shape}."
                )

            result_data = []

            for batch in range(batch_a):
                batch_result = []

                for i in range(rows_a):
                    row = []

                    for j in range(cols_b):
                        value = 0.0

                        for k in range(cols_a):
                            value += (
                                self.data[batch][i][k]
                                * other.data[batch][k][j]
                            )

                        row.append(value)

                    batch_result.append(row)

                result_data.append(batch_result)

            result = Tensor(
                result_data,
                requires_grad=(
                    self.requires_grad
                    or other.requires_grad
                ),
                parents=(self, other),
                operation="@",
            )

            def backward():
                if result.grad is None:
                    return

                if self.requires_grad:
                    gradient_a = []

                    for batch in range(batch_a):
                        batch_gradient = []

                        for i in range(rows_a):
                            row = []

                            for k in range(cols_a):
                                value = 0.0

                                for j in range(cols_b):
                                    value += (
                                        result.grad[batch][i][j]
                                        * other.data[batch][k][j]
                                    )

                                row.append(value)

                            batch_gradient.append(row)

                        gradient_a.append(batch_gradient)

                    self._accumulate_grad(
                        gradient_a
                    )

                if other.requires_grad:
                    gradient_b = []

                    for batch in range(batch_a):
                        batch_gradient = []

                        for k in range(rows_b):
                            row = []

                            for j in range(cols_b):
                                value = 0.0

                                for i in range(rows_a):
                                    value += (
                                        self.data[batch][i][k]
                                        * result.grad[batch][i][j]
                                    )

                                row.append(value)

                            batch_gradient.append(row)

                        gradient_b.append(batch_gradient)

                    other._accumulate_grad(
                        gradient_b
                    )

            result._backward = backward

            return result

        raise ValueError(
            "matmul currently supports "
            "2D @ 2D, 3D @ 2D, or 3D @ 3D tensors. "
            f"Received {self.shape} @ {other.shape}."
        )

    def __matmul__(self, other):
        return self.matmul(other)

    # =========================================================
    # TRANSPOSE
    # =========================================================

    def transpose(self):
        if self.ndim != 2:
            raise ValueError(
                "transpose currently requires "
                "a 2D tensor."
            )

        rows, cols = self.shape

        result_data = []

        for j in range(cols):
            row = []

            for i in range(rows):
                row.append(self.data[i][j])

            result_data.append(row)

        result = Tensor(
            result_data,
            requires_grad=self.requires_grad,
            parents=(self,),
            operation="transpose",
        )

        def backward():
            if result.grad is None:
                return

            if self.requires_grad:
                gradient = Tensor(
                    result.grad
                ).transpose()

                self._accumulate_grad(
                    gradient.data
                )

        result._backward = backward

        return result

    T = transpose

    # =========================================================
    # SUM
    # =========================================================

    def sum(self):
        value = self._sum_data(self.data)

        result = Tensor(
            value,
            requires_grad=self.requires_grad,
            parents=(self,),
            operation="sum",
        )

        def backward():
            if result.grad is None:
                return

            if self.requires_grad:
                gradient = self._scale_data(
                    self._ones_like(self.data),
                    result.grad
                )

                self._accumulate_grad(
                    gradient
                )

        result._backward = backward

        return result

    # =========================================================
    # MEAN
    # =========================================================

    def mean(self):
        result = self.sum() / self.numel()
        result.operation = "mean"
        return result

    # =========================================================
    # ACTIVATIONS
    # =========================================================

    def tanh(self):
        value = self._map_data(
            self.data,
            math.tanh
        )

        result = Tensor(
            value,
            requires_grad=self.requires_grad,
            parents=(self,),
            operation="tanh",
        )

        def backward():
            if result.grad is None:
                return

            if self.requires_grad:
                derivative = self._map_data(
                    result.data,
                    lambda y:
                    1.0 - y * y
                )

                gradient = self._mul_data(
                    derivative,
                    result.grad
                )

                self._accumulate_grad(
                    gradient
                )

        result._backward = backward

        return result

    def relu(self):
        value = self._map_data(
            self.data,
            lambda x:
            max(0.0, x)
        )

        result = Tensor(
            value,
            requires_grad=self.requires_grad,
            parents=(self,),
            operation="relu",
        )

        def backward():
            if result.grad is None:
                return

            if self.requires_grad:
                derivative = self._map_data(
                    self.data,
                    lambda x:
                    1.0 if x > 0 else 0.0
                )

                gradient = self._mul_data(
                    derivative,
                    result.grad
                )

                self._accumulate_grad(
                    gradient
                )

        result._backward = backward

        return result

    # =========================================================
    # HELPERS
    # =========================================================

    @staticmethod
    def _ensure_tensor(value):
        if isinstance(value, Tensor):
            return value

        return Tensor(value)

    def _check_same_shape(self, other):
        if self.shape != other.shape:
            raise ValueError(
                f"Shape mismatch: "
                f"{self.shape} vs {other.shape}."
            )
