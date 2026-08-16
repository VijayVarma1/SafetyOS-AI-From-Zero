import os
import tempfile

from tokenizer.tokenizer import Tokenizer
from training.dataset import TextDataset
from transformer.model import LanguageModel
from nn.optimizer import Adam
from training.trainer import Trainer
from training.checkpoint import (
    save_checkpoint,
    load_checkpoint,
)


CORPUS = """
Safety is important.
Safety protects people.
People follow safe practices.
Safe practices reduce incidents.
Safety means preventing harm.
People learn from incidents.
"""


OVERFIT_CORPUS = """
Safety Safety Safety Safety Safety Safety Safety Safety
"""


def create_model(context_length=16):
    return LanguageModel(
        vocabulary_size=Tokenizer.VOCAB_SIZE,
        embedding_size=8,
        heads=2,
        layers=1,
        context_length=context_length,
        hidden_size=16,
    )


def test_dataset():
    tokenizer = Tokenizer()

    dataset = TextDataset(
        text=CORPUS,
        tokenizer=tokenizer,
        context_length=16,
    )

    assert len(dataset) > 0

    inputs, targets = dataset.get(0)

    assert len(inputs) == 16
    assert len(targets) == 16


def test_training_pipeline():
    tokenizer = Tokenizer()

    dataset = TextDataset(
        text=CORPUS,
        tokenizer=tokenizer,
        context_length=16,
    )

    model = create_model()

    optimizer = Adam(
        model.parameters(),
        learning_rate=0.001,
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        dataset=dataset,
    )

    losses = trainer.train(
        steps=20,
        print_every=5,
    )

    assert len(losses) == 20

    assert all(
        loss > 0
        for loss in losses
    )

    print(
        "Initial loss:",
        losses[0],
    )

    print(
        "Final loss:",
        losses[-1],
    )


def test_overfit():
    tokenizer = Tokenizer()

    dataset = TextDataset(
        text=OVERFIT_CORPUS,
        tokenizer=tokenizer,
        context_length=8,
    )

    model = create_model(
        context_length=8
    )

    optimizer = Adam(
        model.parameters(),
        learning_rate=0.003,
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        dataset=dataset,
    )

    losses = trainer.train(
        steps=100,
        print_every=20,
    )

    initial_loss = losses[0]
    final_loss = losses[-1]

    print(
        "OVERFIT initial:",
        initial_loss,
    )

    print(
        "OVERFIT final:",
        final_loss,
    )

    # The model must demonstrate meaningful learning.
    assert final_loss < initial_loss


def test_checkpoint():
    model = create_model()

    path = os.path.join(
        tempfile.gettempdir(),
        "safetyos_zero_test.json",
    )

    save_checkpoint(
        model,
        path,
    )

    assert os.path.exists(path)

    second_model = create_model()

    load_checkpoint(
        second_model,
        path,
    )

    for first, second in zip(
            model.parameters(),
            second_model.parameters(),
    ):
        assert first.data == second.data

    os.remove(path)


if __name__ == "__main__":
    test_dataset()
    test_training_pipeline()
    test_overfit()
    test_checkpoint()

    print(
        "TRAINING PIPELINE + OVERFIT PASSED"
    )