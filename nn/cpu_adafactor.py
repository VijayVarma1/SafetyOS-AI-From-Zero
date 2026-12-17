import math

import torch


class CPUAdafactor:
    """
    Memory-efficient Adafactor optimizer.

    Large matrix parameters use factored second-moment state:
        row_factor + column_factor

    Vector/scalar parameters use a full second-moment tensor.

    The states remain on CPU, while gradients are transferred once
    per update. This is intended to reduce the optimizer-state memory
    and CPU/GPU transfer volume compared with full CPU Adam.

    This implementation is intentionally simple and correctness-first.
    It is not a fused production optimizer.
    """

    def __init__(
        self,
        parameters,
        learning_rate=1e-3,
        beta2_decay=-0.8,
        epsilon1=1e-30,
        epsilon2=1e-3,
        clipping_threshold=1.0,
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

        if epsilon1 <= 0 or epsilon2 <= 0:
            raise ValueError(
                "epsilon values must be positive."
            )

        if clipping_threshold <= 0:
            raise ValueError(
                "clipping_threshold must be positive."
            )

        if weight_decay < 0:
            raise ValueError(
                "weight_decay cannot be negative."
            )

        self.learning_rate = float(
            learning_rate
        )
        self.beta2_decay = float(
            beta2_decay
        )
        self.epsilon1 = float(
            epsilon1
        )
        self.epsilon2 = float(
            epsilon2
        )
        self.clipping_threshold = float(
            clipping_threshold
        )
        self.weight_decay = float(
            weight_decay
        )

        self.step_count = 0
        self.state = {}

        self._initialize_state()

    @staticmethod
    def _is_factored(parameter):
        return (
            parameter.ndim >= 2
            and parameter.shape[-1] > 1
            and parameter.shape[-2] > 1
        )

    @staticmethod
    def _make_state(parameter):
        shape = tuple(parameter.shape)

        if (
            parameter.ndim >= 2
            and shape[-1] > 1
            and shape[-2] > 1
        ):
            # For tensors with more than two dimensions, flatten all
            # leading dimensions into a single row dimension.
            rows = 1
            for dimension in shape[:-1]:
                rows *= dimension

            cols = shape[-1]

            return {
                "factored": True,
                "row_shape": (rows, 1),
                "col_shape": (1, cols),
                "row": torch.zeros(
                    (rows, 1),
                    dtype=torch.float32,
                    device="cpu",
                ),
                "col": torch.zeros(
                    (1, cols),
                    dtype=torch.float32,
                    device="cpu",
                ),
                "shape": shape,
            }

        return {
            "factored": False,
            "v": torch.zeros(
                shape,
                dtype=torch.float32,
                device="cpu",
            ),
            "shape": shape,
        }

    def _initialize_state(self):
        for parameter in self.parameters:
            self.state[id(parameter)] = (
                self._make_state(parameter)
            )

    def zero_grad(self):
        for parameter in self.parameters:
            parameter.grad = None

    def _beta2(self):
        # Adafactor-style time-dependent decay.
        return min(
            1.0 - (
                self.step_count
                ** self.beta2_decay
            ),
            0.999,
        )

    def _factored_update(
        self,
        state,
        gradient_cpu,
    ):
        shape = tuple(gradient_cpu.shape)

        rows = 1
        for dimension in shape[:-1]:
            rows *= dimension

        cols = shape[-1]

        matrix = gradient_cpu.reshape(
            rows,
            cols,
        )

        beta2 = self._beta2()

        squared_mean = (
            matrix.square().mean(
                dim=1,
                keepdim=True,
            )
        )

        squared_mean_col = (
            matrix.square().mean(
                dim=0,
                keepdim=True,
            )
        )

        row_state = state["row"]
        col_state = state["col"]

        row_state.mul_(beta2).add_(
            squared_mean,
            alpha=1.0 - beta2,
        )

        col_state.mul_(beta2).add_(
            squared_mean_col,
            alpha=1.0 - beta2,
        )

        row_mean = row_state.mean(
            dim=0,
            keepdim=True,
        )

        normalized_row = (
            row_state
            / row_mean.clamp_min(
                self.epsilon1
            )
        )

        normalized_col = col_state.clamp_min(
            self.epsilon1
        )

        estimated_second_moment = (
            normalized_row
            * normalized_col
        )

        update = (
            matrix
            / torch.sqrt(
                estimated_second_moment
            ).clamp_min(
                self.epsilon1
            )
        )

        rms = torch.sqrt(
            update.square().mean()
            + self.epsilon1
        )

        clipping_scale = max(
            1.0,
            float(
                rms
                / self.clipping_threshold
            ),
        )

        update = update / clipping_scale

        parameter_rms = torch.sqrt(
            (
                gradient_cpu.square().mean()
                + self.epsilon1
            )
        )

        step_size = (
            self.learning_rate
            * max(
                self.epsilon2,
                float(parameter_rms),
            )
        )

        return update.reshape(shape) * step_size

    def _unfactored_update(
        self,
        state,
        gradient_cpu,
    ):
        beta2 = self._beta2()

        v = state["v"]

        v.mul_(beta2).addcmul_(
            gradient_cpu,
            gradient_cpu,
            value=1.0 - beta2,
        )

        update = (
            gradient_cpu
            / torch.sqrt(v).clamp_min(
                self.epsilon1
            )
        )

        rms = torch.sqrt(
            update.square().mean()
            + self.epsilon1
        )

        clipping_scale = max(
            1.0,
            float(
                rms
                / self.clipping_threshold
            ),
        )

        update = update / clipping_scale

        parameter_rms = torch.sqrt(
            gradient_cpu.square().mean()
            + self.epsilon1
        )

        step_size = (
            self.learning_rate
            * max(
                self.epsilon2,
                float(parameter_rms),
            )
        )

        return update * step_size

    def step(self):
        self.step_count += 1

        for parameter in self.parameters:
            gradient = parameter.grad

            if gradient is None:
                continue

            if not gradient.is_floating_point():
                raise TypeError(
                    "CPUAdafactor requires floating-point gradients."
                )

            gradient_cpu = (
                gradient.detach()
                .to(
                    device="cpu",
                    dtype=torch.float32,
                )
            )

            if not torch.isfinite(
                gradient_cpu
            ).all():
                raise FloatingPointError(
                    "Non-finite gradient encountered."
                )

            state = self.state[id(parameter)]

            if state["factored"]:
                update_cpu = (
                    self._factored_update(
                        state,
                        gradient_cpu,
                    )
                )
            else:
                update_cpu = (
                    self._unfactored_update(
                        state,
                        gradient_cpu,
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

                update_cpu = (
                    update_cpu
                    + self.weight_decay
                    * parameter_cpu
                )

            update_device = (
                update_cpu
                .to(
                    device=parameter.device,
                    dtype=parameter.dtype,
                )
            )

            with torch.no_grad():
                parameter.add_(
                    update_device,
                    alpha=-1.0,
                )

            del gradient_cpu
            del update_cpu
            del update_device

    def state_dict(self):
        serialized = {
            "learning_rate": self.learning_rate,
            "beta2_decay": self.beta2_decay,
            "epsilon1": self.epsilon1,
            "epsilon2": self.epsilon2,
            "clipping_threshold": (
                self.clipping_threshold
            ),
            "weight_decay": self.weight_decay,
            "step_count": self.step_count,
            "states": {},
        }

        for parameter in self.parameters:
            state = self.state[id(parameter)]
            key = str(id(parameter))

            if state["factored"]:
                serialized["states"][key] = {
                    "factored": True,
                    "shape": list(
                        state["shape"]
                    ),
                    "row": state["row"].clone(),
                    "col": state["col"].clone(),
                }
            else:
                serialized["states"][key] = {
                    "factored": False,
                    "shape": list(
                        state["shape"]
                    ),
                    "v": state["v"].clone(),
                }

        return serialized

    def load_state_dict(self, state):
        self.learning_rate = float(
            state["learning_rate"]
        )
        self.beta2_decay = float(
            state["beta2_decay"]
        )
        self.epsilon1 = float(
            state["epsilon1"]
        )
        self.epsilon2 = float(
            state["epsilon2"]
        )
        self.clipping_threshold = float(
            state["clipping_threshold"]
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

        saved_states = state["states"]

        for parameter in self.parameters:
            key = str(id(parameter))

            if key not in saved_states:
                raise ValueError(
                    "CPUAdafactor state is missing a parameter."
                )

            saved = saved_states[key]
            current = self.state[id(parameter)]

            if tuple(saved["shape"]) != tuple(
                current["shape"]
            ):
                raise ValueError(
                    "CPUAdafactor parameter-shape mismatch."
                )

            if bool(
                saved["factored"]
            ) != bool(
                current["factored"]
            ):
                raise ValueError(
                    "CPUAdafactor factoring mismatch."
                )

            if current["factored"]:
                current["row"] = (
                    saved["row"]
                    .to(
                        device="cpu",
                        dtype=torch.float32,
                    )
                    .clone()
                )

                current["col"] = (
                    saved["col"]
                    .to(
                        device="cpu",
                        dtype=torch.float32,
                    )
                    .clone()
                )

            else:
                current["v"] = (
                    saved["v"]
                    .to(
                        device="cpu",
                        dtype=torch.float32,
                    )
                    .clone()
                )
