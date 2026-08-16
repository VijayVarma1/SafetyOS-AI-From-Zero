from tokenizer.tokenizer import Tokenizer
from training.dataset import TextDataset
from training.trainer import Trainer
from training.checkpoint import save_model
from transformer.model import LanguageModel
from nn.optimizer import Adam
from generation import generate


CORPUS = """
Safety is important.
Safety protects people.
People follow safe practices.
Safe practices reduce incidents.
Safety means preventing harm.
People learn from incidents.
"""


def main():
    tokenizer = Tokenizer()

    dataset = TextDataset(
        text=CORPUS,
        tokenizer=tokenizer,
        context_length=16,
    )

    model = LanguageModel(
        vocabulary_size=Tokenizer.VOCAB_SIZE,
        embedding_size=8,
        heads=2,
        layers=1,
        context_length=16,
        hidden_size=16,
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

    print("Training...")

    losses = trainer.train(
        steps=200,
        print_every=20,
    )

    print()
    print(
        "Initial loss:",
        losses[0],
    )

    print(
        "Final loss:",
        losses[-1],
    )

    save_model(
        model,
        "safetyos_zero_model.json",
        training_step=200,
    )

    print()
    print(
        "Model saved:"
        " safetyos_zero_model.json"
    )

    print()
    print("Generation:")

    text = generate(
        model=model,
        tokenizer=tokenizer,
        prompt="Safety",
        max_new_tokens=32,
    )

    print(repr(text))


if __name__ == "__main__":
    main()