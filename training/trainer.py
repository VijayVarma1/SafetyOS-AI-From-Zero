import math

from nn.loss import CrossEntropy


class Trainer:
    def __init__(
            self,
            model,
            optimizer,
            dataset,
    ):
        self.model = model
        self.optimizer = optimizer
        self.dataset = dataset

    def train_step(self, inputs, targets):
        self.optimizer.zero_grad()

        logits = self.model(inputs)

        loss = CrossEntropy.forward(
            logits,
            targets,
        )

        loss.backward()

        self.optimizer.step()

        return loss.data

    def train(
            self,
            steps,
            print_every=10,
    ):
        if len(self.dataset) <= 0:
            raise ValueError(
                "Dataset contains no training examples."
            )

        losses = []

        for step in range(steps):
            index = step % len(self.dataset)

            inputs, targets = self.dataset.get(
                index
            )

            loss = self.train_step(
                inputs,
                targets,
            )

            losses.append(loss)

            if (
                    print_every > 0
                    and (
                    step == 0
                    or (step + 1) % print_every == 0
            )
            ):
                print(
                    f"step={step + 1:04d} "
                    f"loss={loss:.6f}"
                )

        return losses

    @staticmethod
    def average_loss(losses):
        if not losses:
            return math.inf

        return sum(losses) / len(losses)