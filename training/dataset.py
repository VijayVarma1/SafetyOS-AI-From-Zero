from tokenizer.tokenizer import Tokenizer


class TextDataset:
    def __init__(
            self,
            text,
            tokenizer,
            context_length,
    ):
        self.text = text
        self.tokenizer = tokenizer
        self.context_length = context_length

        self.tokens = tokenizer.encode(
            text,
            add_bos=True,
            add_eos=True,
        )

        if len(self.tokens) <= context_length:
            raise ValueError(
                "Text is too short for the requested context length."
            )

    def __len__(self):
        return (
                len(self.tokens)
                - self.context_length
        )

    def get(self, index):
        start = index
        end = start + self.context_length

        inputs = self.tokens[start:end]
        targets = self.tokens[start + 1:end + 1]

        return inputs, targets


def load_text_dataset(
        text,
        context_length,
):
    tokenizer = Tokenizer()

    return TextDataset(
        text=text,
        tokenizer=tokenizer,
        context_length=context_length,
    )