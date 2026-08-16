class Adam:
    def __init__(
            self,
            parameters,
            learning_rate=0.001,
            beta1=0.9,
            beta2=0.999,
            epsilon=1e-8,
    ):
        self.parameters = list(parameters)
        self.learning_rate = learning_rate

        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon

        self.step_count = 0

        self.m = {}
        self.v = {}

        for parameter in self.parameters:
            self.m[id(parameter)] = (
                self._zeros_like(parameter.data)
            )

            self.v[id(parameter)] = (
                self._zeros_like(parameter.data)
            )

    def step(self):
        self.step_count += 1

        for parameter in self.parameters:
            if parameter.grad is None:
                continue

            key = id(parameter)

            self.m[key] = self._update_m(
                self.m[key],
                parameter.grad
            )

            self.v[key] = self._update_v(
                self.v[key],
                parameter.grad
            )

            m_hat = self._scale(
                self.m[key],
                1.0 / (
                        1.0
                        - self.beta1 ** self.step_count
                )
            )

            v_hat = self._scale(
                self.v[key],
                1.0 / (
                        1.0
                        - self.beta2 ** self.step_count
                )
            )

            update = self._adam_update(
                m_hat,
                v_hat
            )

            parameter.tensor.data = (
                self._subtract(
                    parameter.data,
                    self._scale(
                        update,
                        self.learning_rate
                    )
                )
            )

    def zero_grad(self):
        for parameter in self.parameters:
            parameter.zero_grad()

    def _update_m(self, old, gradient):
        return self._combine(
            old,
            gradient,
            lambda m, g:
            self.beta1 * m
            + (1.0 - self.beta1) * g
        )

    def _update_v(self, old, gradient):
        return self._combine(
            old,
            gradient,
            lambda v, g:
            self.beta2 * v
            + (1.0 - self.beta2) * g * g
        )

    def _adam_update(self, m, v):
        return self._combine(
            m,
            v,
            lambda mean, variance:
            mean
            / (
                    variance ** 0.5
                    + self.epsilon
            )
        )

    @staticmethod
    def _zeros_like(data):
        if isinstance(data, list):
            return [
                Adam._zeros_like(x)
                for x in data
            ]

        return 0.0

    @staticmethod
    def _combine(a, b, operation):
        if isinstance(a, list):
            return [
                Adam._combine(
                    x,
                    y,
                    operation
                )
                for x, y in zip(a, b)
            ]

        return operation(a, b)

    @staticmethod
    def _scale(data, factor):
        if isinstance(data, list):
            return [
                Adam._scale(x, factor)
                for x in data
            ]

        return data * factor

    @staticmethod
    def _subtract(a, b):
        if isinstance(a, list):
            return [
                Adam._subtract(x, y)
                for x, y in zip(a, b)
            ]

        return a - b