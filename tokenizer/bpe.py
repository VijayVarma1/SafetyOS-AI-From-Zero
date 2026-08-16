import json


class BPETokenizer:
    FORMAT = "SAFETYOS-BPE-1"

    PAD = 0
    BOS = 1
    EOS = 2
    UNK = 3

    BASE_OFFSET = 4

    def __init__(self):
        self.vocab = {}
        self.merges = []

        self._initialize_base_vocab()

    def _initialize_base_vocab(self):
        self.vocab = {
            self.PAD: b"<PAD>",
            self.BOS: b"<BOS>",
            self.EOS: b"<EOS>",
            self.UNK: b"<UNK>",
        }

        for byte_value in range(256):
            self.vocab[
                self.BASE_OFFSET + byte_value
                ] = bytes([byte_value])

    # =========================================================
    # TRAINING
    # =========================================================

    def train(self, text, vocabulary_size):
        if vocabulary_size < self.BASE_OFFSET + 256:
            raise ValueError(
                "Vocabulary size must be at least 260."
            )

        symbols = [
            self.BASE_OFFSET + byte_value
            for byte_value in text.encode("utf-8")
        ]

        next_id = self.BASE_OFFSET + 256

        while next_id < vocabulary_size:
            pairs = self._count_pairs(symbols)

            if not pairs:
                break

            best_pair = max(
                pairs,
                key=pairs.get,
            )

            new_symbol = (
                    self.vocab[best_pair[0]]
                    + self.vocab[best_pair[1]]
            )

            self.vocab[next_id] = new_symbol

            symbols = self._merge(
                symbols,
                best_pair,
                next_id,
            )

            self.merges.append(
                {
                    "left": best_pair[0],
                    "right": best_pair[1],
                    "token": next_id,
                }
            )

            next_id += 1

    # =========================================================
    # ENCODE
    # =========================================================

    def encode(
            self,
            text,
            add_bos=False,
            add_eos=False,
    ):
        symbols = [
            self.BASE_OFFSET + byte_value
            for byte_value in text.encode("utf-8")
        ]

        for merge in self.merges:
            symbols = self._merge(
                symbols,
                (
                    merge["left"],
                    merge["right"],
                ),
                merge["token"],
            )

        if add_bos:
            symbols.insert(0, self.BOS)

        if add_eos:
            symbols.append(self.EOS)

        return symbols

    # =========================================================
    # DECODE
    # =========================================================

    def decode(self, token_ids):
        output = bytearray()

        for token_id in token_ids:
            token_id = int(token_id)

            if token_id in (
                    self.PAD,
                    self.BOS,
                    self.EOS,
            ):
                continue

            if token_id == self.UNK:
                continue

            if token_id not in self.vocab:
                raise ValueError(
                    f"Unknown token ID: {token_id}"
                )

            output.extend(
                self.vocab[token_id]
            )

        return output.decode(
            "utf-8",
            errors="replace",
        )

    # =========================================================
    # PAIR OPERATIONS
    # =========================================================

    @staticmethod
    def _count_pairs(symbols):
        counts = {}

        for index in range(
                len(symbols) - 1
        ):
            pair = (
                symbols[index],
                symbols[index + 1],
            )

            counts[pair] = (
                    counts.get(pair, 0) + 1
            )

        return counts

    @staticmethod
    def _merge(
            symbols,
            pair,
            replacement,
    ):
        result = []

        index = 0

        while index < len(symbols):
            if (
                    index < len(symbols) - 1
                    and (
                    symbols[index],
                    symbols[index + 1],
            ) == pair
            ):
                result.append(
                    replacement
                )

                index += 2

            else:
                result.append(
                    symbols[index]
                )

                index += 1

        return result

    # =========================================================
    # VOCABULARY
    # =========================================================

    @property
    def vocabulary_size(self):
        return len(self.vocab)

    # =========================================================
    # SAVE
    # =========================================================

    def save(self, path):
        artifact = {
            "format": self.FORMAT,

            "special_tokens": {
                "PAD": self.PAD,
                "BOS": self.BOS,
                "EOS": self.EOS,
                "UNK": self.UNK,
            },

            "vocabulary_size": self.vocabulary_size,

            "merges": self.merges,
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

    # =========================================================
    # LOAD
    # =========================================================

    @classmethod
    def load(cls, path):
        with open(
                path,
                "r",
                encoding="utf-8",
        ) as file:
            artifact = json.load(file)

        if artifact.get("format") != cls.FORMAT:
            raise ValueError(
                "Unsupported tokenizer format."
            )

        tokenizer = cls()

        tokenizer.merges = artifact["merges"]

        for merge in tokenizer.merges:
            left = merge["left"]
            right = merge["right"]
            token = merge["token"]

            tokenizer.vocab[token] = (
                    tokenizer.vocab[left]
                    + tokenizer.vocab[right]
            )

        return tokenizer