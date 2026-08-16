class BatchLoader:
    def __init__(
            self,
            tokens,
            context_length,
            batch_size,
    ):
        if context_length <= 0:
            raise ValueError(
                "context_length must be positive."
            )

        if batch_size <= 0:
            raise ValueError(
                "batch_size must be positive."
            )

        if len(tokens) <= context_length:
            raise ValueError(
                "Token stream is too short."
            )

        self.tokens = list(tokens)
        self.context_length = context_length
        self.batch_size = batch_size

        self.example_count = (
                len(self.tokens)
                - context_length
        )

    def __len__(self):
        return self.example_count

    def get(self, index):
        if not 0 <= index < self.example_count:
            raise IndexError(
                "Batch example index out of range."
            )

        start = index

        inputs = self.tokens[
                 start:
                 start + self.context_length
                 ]

        targets = self.tokens[
                  start + 1:
                  start + self.context_length + 1
                  ]

        return inputs, targets

    def batch(self, start_index):
        inputs = []
        targets = []

        for offset in range(
                self.batch_size
        ):
            index = (
                            start_index + offset
                    ) % self.example_count

            x, y = self.get(index)

            inputs.append(x)
            targets.append(y)

        return inputs, targets