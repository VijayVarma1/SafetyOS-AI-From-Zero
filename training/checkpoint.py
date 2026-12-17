
import json

from language_model.model import LanguageModel as CausalLanguageModel
from transformer.model import LanguageModel as TransformerLanguageModel


FORMAT = "SAFETYOS-AI-ZERO-2"


def _flatten(data, output):
    if isinstance(data, list):
        for item in data:
            _flatten(item, output)
    else:
        output.append(float(data))


def _flatten_copy(data):
    output = []
    _flatten(data, output)
    return output


def _restore(flat_values, shape):
    iterator = iter(flat_values)

    def build(current_shape):
        if not current_shape:
            try:
                return next(iterator)
            except StopIteration as exc:
                raise ValueError(
                    "Checkpoint contains fewer values than expected."
                ) from exc

        return [
            build(current_shape[1:])
            for _ in range(current_shape[0])
        ]

    result = build(tuple(shape))

    try:
        next(iterator)
    except StopIteration:
        return result

    raise ValueError(
        "Checkpoint contains more values than expected."
    )


def model_config(model):
    if isinstance(model, TransformerLanguageModel):
        return {
            "architecture": "SafetyOSTransformerLanguageModel",
            "vocabulary_size": model.vocabulary_size,
            "embedding_size": model.embedding_size,
            "heads": model.heads,
            "layers": model.layers,
            "context_length": model.context_length,
            "hidden_size": model.hidden_size,
        }

    if isinstance(model, CausalLanguageModel):
        return model.configuration()

    raise TypeError(
        f"Unsupported model type: {type(model).__name__}"
    )


def _parameter_record(parameter):
    tensor = parameter.tensor

    values = []
    _flatten(tensor.data, values)

    return {
        "shape": list(tensor.shape),
        "values": values,
    }


def save_model(model, path, training_step=0):
    parameters = [
        _parameter_record(parameter)
        for parameter in model.parameters()
    ]

    artifact = {
        "format": FORMAT,
        "architecture": model_config(model),
        "tokenizer": {
            "type": "bpe",
            "vocabulary_size": model.vocabulary_size,
        },
        "training": {
            "step": int(training_step),
        },
        "parameters": parameters,
    }

    with open(
            path,
            "w",
            encoding="utf-8",
    ) as file:
        json.dump(
            artifact,
            file,
            indent=2,
        )


def load_model(path):
    with open(
            path,
            "r",
            encoding="utf-8",
    ) as file:
        artifact = json.load(file)

    if artifact.get("format") != FORMAT:
        raise ValueError(
            "Unsupported SafetyOS model format."
        )

    config = artifact["architecture"]
    architecture = config.get("architecture")

    if architecture == "SafetyOSTransformerLanguageModel":
        model = TransformerLanguageModel(
            vocabulary_size=config["vocabulary_size"],
            embedding_size=config["embedding_size"],
            heads=config["heads"],
            layers=config["layers"],
            context_length=config["context_length"],
            hidden_size=config["hidden_size"],
        )

    elif architecture == "SafetyOSZeroCausalTransformer":
        model = CausalLanguageModel(
            vocabulary_size=config["vocabulary_size"],
            dimension=config["dimension"],
            num_heads=config["num_heads"],
            num_layers=config["num_layers"],
            context_length=config["context_length"],
            mlp_dimension=config["mlp_dimension"],
        )

    else:
        raise ValueError(
            f"Unsupported model architecture: {architecture}"
        )

    saved_parameters = artifact["parameters"]
    model_parameters = list(model.parameters())

    if len(saved_parameters) != len(model_parameters):
        raise ValueError(
            "Parameter count mismatch: "
            f"checkpoint={len(saved_parameters)}, "
            f"model={len(model_parameters)}."
        )

    for saved, parameter in zip(
            saved_parameters,
            model_parameters,
    ):
        shape = tuple(saved["shape"])

        if shape != parameter.tensor.shape:
            raise ValueError(
                "Parameter shape mismatch: "
                f"checkpoint={shape}, "
                f"model={parameter.tensor.shape}."
            )

        parameter.tensor.data = _restore(
            saved["values"],
            shape,
        )

    return model


def save_checkpoint(model, path, training_step=0):
    save_model(
        model,
        path,
        training_step=training_step,
    )


def load_checkpoint(model, path):
    loaded = load_model(path)

    source_parameters = list(loaded.parameters())
    target_parameters = list(model.parameters())

    if len(source_parameters) != len(target_parameters):
        raise ValueError(
            "Checkpoint parameter count mismatch: "
            f"source={len(source_parameters)}, "
            f"target={len(target_parameters)}."
        )

    for source, target in zip(
            source_parameters,
            target_parameters,
    ):
        if source.tensor.shape != target.tensor.shape:
            raise ValueError(
                "Checkpoint parameter shape mismatch: "
                f"source={source.tensor.shape}, "
                f"target={target.tensor.shape}."
            )

        target.tensor.data = _restore(
            _flatten_copy(source.tensor.data),
            source.tensor.shape,
        )
