class Parameter:
    def __init__(self, tensor):
        if not tensor.requires_grad:
            tensor.requires_grad = True
            tensor.grad = tensor._zeros_like(tensor.data)

        self.tensor = tensor

    @property
    def data(self):
        return self.tensor.data

    @property
    def grad(self):
        return self.tensor.grad

    def zero_grad(self):
        self.tensor.zero_grad()


class Module:
    def __init__(self):
        self._parameters = {}
        self._modules = {}

    def register_parameter(self, name, parameter):
        self._parameters[name] = parameter

    def register_module(self, name, module):
        self._modules[name] = module

    def parameters(self):
        result = []

        for parameter in self._parameters.values():
            result.append(parameter)

        for module in self._modules.values():
            result.extend(module.parameters())

        return result

    def zero_grad(self):
        for parameter in self.parameters():
            parameter.zero_grad()

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):
        raise NotImplementedError