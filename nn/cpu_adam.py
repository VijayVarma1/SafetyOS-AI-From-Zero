import math


class CPUAdam:
    """
    CPU-offloaded Adam optimizer.

    Parameter tensors remain on their existing device.
    First/second moment state is stored as CPU float32 tensors.

    This is intentionally simple and correctness-oriented:
    - GPU gradients are copied to CPU
    - Adam state is updated on CPU
    - the computed parameter update is copied back to GPU

    This reduces GPU VRAM pressure substantially, but it is
    slower than a fused GPU Adam implementation because every
    parameter update requires host/device transfers.
    """

    def __init__(
        self,
        parameters,
        learning_rate=1e-4,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8,
        weight_decay=0.0,
    ):
        self.parameters = [
            parameter
            for parameter in parameters
            if parameter.requires_grad
        ]

        if learning_rate <= 0:
            raise ValueError(
                "learning_rate must be positive."
            )

        if not 0.0 < beta1 < 1.0:
            raise ValueError(
                "beta1 must be in (0, 1)."
            )

        if not 0.0 < beta2 < 1.0:
            raise ValueError(
                "beta2 must be in (0, 1)."
            )

        if epsilon <= 0:
            raise ValueError(
                "epsilon must be positive."
            )

        if weight_decay < 0:
            raise ValueError(
                "weight_decay cannot be negative."
            )

        self.learning_rate = float(
            learning_rate
        )
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.epsilon = float(epsilon)
        self.weight_decay = float(
            weight_decay
        )

        self.step_count = 0

        self.m = {}
        self.v = {}

        self._initialize_state()

    def _initialize_state(self):
        for parameter in self.parameters:
            self.m[id(parameter)] = (
                parameter.detach()
                .to(
                    device="cpu",
                    dtype=__import__("torch").float32,
                )
                .clone()
                .zero_()
            )

            self.v[id(parameter)] = (
                parameter.detach()
                .to(
                    device="cpu",
                    dtype=__import__("torch").float32,
                )
                .clone()
                .zero_()
            )

    def zero_grad(self):
        for parameter in self.parameters:
            if parameter.grad is not None:
                parameter.grad = None

    def step(self):
        import torch

        self.step_count += 1

        beta1_correction = (
            1.0
            - self.beta1 ** self.step_count
        )

        beta2_correction = (
            1.0
            - self.beta2 ** self.step_count
        )

        for parameter in self.parameters:
            gradient = parameter.grad

            if gradient is None:
                continue

            if not gradient.is_floating_point():
                raise TypeError(
                    "CPUAdam requires floating-point gradients."
                )

            gradient_cpu = (
                gradient.detach()
                .to(
                    device="cpu",
                    dtype=torch.float32,
                )
            )

            state_id = id(parameter)

            m = self.m[state_id]
            v = self.v[state_id]

            if m.shape != gradient_cpu.shape:
                raise RuntimeError(
                    "CPUAdam optimizer-state shape mismatch."
                )

            if (
                not torch.isfinite(
                    gradient_cpu
                ).all()
            ):
                raise FloatingPointError(
                    "Non-finite gradient encountered."
                )

            m.mul_(self.beta1).add_(
                gradient_cpu,
                alpha=1.0 - self.beta1,
            )

            v.mul_(self.beta2).addcmul_(
                gradient_cpu,
                gradient_cpu,
                value=1.0 - self.beta2,
            )

            m_hat = m / beta1_correction
            v_hat = v / beta2_correction

            update = (
                m_hat
                / (
                    torch.sqrt(v_hat)
                    + self.epsilon
                )
            )

            if self.weight_decay != 0.0:
                parameter_cpu = (
                    parameter.detach()
                    .to(
                        device="cpu",
                        dtype=torch.float32,
                    )
                )

                update = (
                    update
                    + self.weight_decay
                    * parameter_cpu
                )

            # Transfer only the computed update to the parameter's
            # device. The model parameters themselves remain where
            # the model keeps them.
            update_device = update.to(
                device=parameter.device,
                dtype=parameter.dtype,
                non_blocking=False,
            )

            with torch.no_grad():
                parameter.add_(
                    update_device,
                    alpha=-self.learning_rate,
                )

            del gradient_cpu
            del m_hat
            del v_hat
            del update
            del update_device

    def state_dict(self):
        return {
            "learning_rate": self.learning_rate,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "epsilon": self.epsilon,
            "weight_decay": self.weight_decay,
            "step_count": self.step_count,
            "m": {
                str(key): value.clone()
                for key, value in self.m.items()
            },
            "v": {
                str(key): value.clone()
                for key, value in self.v.items()
            },
            "parameter_shapes": {
                str(id(parameter)): list(
                    parameter.shape
                )
                for parameter in self.parameters
            },
        }

    def load_state_dict(self, state):
        if len(self.parameters) != len(
            state.get("parameter_shapes", {})
        ):
            raise ValueError(
                "CPUAdam parameter-count mismatch."
            )

        self.learning_rate = float(
            state["learning_rate"]
        )
        self.beta1 = float(
            state["beta1"]
        )
        self.beta2 = float(
            state["beta2"]
        )
        self.epsilon = float(
            state["epsilon"]
        )
        self.weight_decay = float(
            state.get(
                "weight_decay",
                0.0,
            )
        )
        self.step_count = int(
            state["step_count"]
        )

        saved_m = state["m"]
        saved_v = state["v"]

        for parameter in self.parameters:
            key = str(id(parameter))

            if key not in saved_m:
                raise ValueError(
                    "CPUAdam state is missing a parameter."
                )

            if key not in saved_v:
                raise ValueError(
                    "CPUAdam state is missing a parameter."
                )

            self.m[id(parameter)] = (
                saved_m[key]
                .detach()
                .to(
                    device="cpu",
                    dtype=__import__("torch").float32,
                )
                .clone()
            )

            self.v[id(parameter)] = (
                saved_v[key]
                .detach()
                .to(
                    device="cpu",
                    dtype=__import__("torch").float32,
                )
                .clone()
            )
