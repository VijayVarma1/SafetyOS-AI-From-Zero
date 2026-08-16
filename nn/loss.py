import math

from tensor.tensor import Tensor


class CrossEntropy:
    """
    Numerically stable cross-entropy loss.

    Supported:
        logits [N, V]       targets [N]
        logits [B, S, V]    targets [B, S]
        logits [1, S, V]    targets [S]  (single-example Trainer path)
    """

    @staticmethod
    def forward(logits, targets):
        if logits.ndim == 2:
            return CrossEntropy._forward_2d(logits, targets)

        if logits.ndim == 3:
            return CrossEntropy._forward_3d(logits, targets)

        raise ValueError(
            "CrossEntropy expects 2D or 3D logits."
        )

    @staticmethod
    def _forward_2d(logits, targets):
        batch_size = logits.shape[0]

        if len(targets) != batch_size:
            raise ValueError(
                "Number of targets must equal batch size."
            )

        probabilities = []
        losses = []

        for row, target in zip(logits.data, targets):
            target = int(target)

            if target < 0 or target >= len(row):
                raise ValueError(
                    f"Target {target} is outside vocabulary "
                    f"range 0..{len(row) - 1}."
                )

            maximum = max(row)
            exponentials = [
                math.exp(value - maximum)
                for value in row
            ]
            total = sum(exponentials)

            probs = [
                value / total
                for value in exponentials
            ]

            probabilities.append(probs)
            probability = max(probs[target], 1e-12)
            losses.append(-math.log(probability))

        loss_value = sum(losses) / batch_size

        result = Tensor(
            loss_value,
            requires_grad=True,
            parents=(logits,),
            operation="cross_entropy",
        )

        def backward():
            if result.grad is None:
                return

            gradient = []
            upstream = result.grad

            for row_index in range(batch_size):
                row_gradient = list(
                    probabilities[row_index]
                )

                target = int(targets[row_index])
                row_gradient[target] -= 1.0

                row_gradient = [
                    value * upstream / batch_size
                    for value in row_gradient
                ]

                gradient.append(row_gradient)

            logits._accumulate_grad(gradient)

        result._backward = backward
        return result

    @staticmethod
    def _forward_3d(logits, targets):
        batch_size = logits.shape[0]
        sequence_length = logits.shape[1]
        vocabulary_size = logits.shape[2]

        # Existing Trainer supplies a single sequence:
        # logits = [1, S, V], targets = [S].
        if (
            isinstance(targets, list)
            and (
                len(targets) == 0
                or not isinstance(targets[0], list)
            )
        ):
            if batch_size != 1:
                raise ValueError(
                    "1D targets are only valid for a batch size of 1."
                )

            targets = [targets]

        if len(targets) != batch_size:
            raise ValueError(
                "Target batch size must match logits."
            )

        for row in targets:
            if len(row) != sequence_length:
                raise ValueError(
                    "Target sequence length must match logits."
                )

        token_count = batch_size * sequence_length

        if token_count == 0:
            raise ValueError(
                "CrossEntropy cannot operate on an empty batch."
            )

        probabilities = []
        losses = []

        for batch_index in range(batch_size):
            probability_rows = []

            for sequence_index in range(sequence_length):
                row = logits.data[
                    batch_index
                ][sequence_index]

                target = int(
                    targets[batch_index][sequence_index]
                )

                if target < 0 or target >= vocabulary_size:
                    raise ValueError(
                        f"Target {target} is outside vocabulary "
                        f"range 0..{vocabulary_size - 1}."
                    )

                maximum = max(row)

                exponentials = [
                    math.exp(value - maximum)
                    for value in row
                ]

                total = sum(exponentials)

                probs = [
                    value / total
                    for value in exponentials
                ]

                probability_rows.append(probs)

                probability = max(
                    probs[target],
                    1e-12,
                )

                losses.append(-math.log(probability))

            probabilities.append(probability_rows)

        loss_value = sum(losses) / token_count

        result = Tensor(
            loss_value,
            requires_grad=True,
            parents=(logits,),
            operation="cross_entropy_3d",
        )

        def backward():
            if result.grad is None:
                return

            gradient = []
            upstream = result.grad

            for batch_index in range(batch_size):
                batch_gradient = []

                for sequence_index in range(sequence_length):
                    row_gradient = list(
                        probabilities[
                            batch_index
                        ][sequence_index]
                    )

                    target = int(
                        targets[
                            batch_index
                        ][sequence_index]
                    )

                    row_gradient[target] -= 1.0

                    row_gradient = [
                        value * upstream / token_count
                        for value in row_gradient
                    ]

                    batch_gradient.append(row_gradient)

                gradient.append(batch_gradient)

            logits._accumulate_grad(gradient)

        result._backward = backward
        return result
