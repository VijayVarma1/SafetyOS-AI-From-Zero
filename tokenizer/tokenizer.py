class Tokenizer:
    """
    Minimal byte-level tokenizer.

    Every possible byte becomes a token.
    This gives us a deterministic tokenizer with no
    external vocabulary or pretrained assets.

    Token IDs:
        0-255   = raw byte values
        256     = BOS
        257     = EOS
        258     = PAD
    """

    BOS = 256
    EOS = 257
    PAD = 258

    VOCAB_SIZE = 259

    def __init__(self):
        self.id_to_token = {
            i: bytes([i])
            for i in range(256)
        }

        self.id_to_token[self.BOS] = b"<BOS>"
        self.id_to_token[self.EOS] = b"<EOS>"
        self.id_to_token[self.PAD] = b"<PAD>"

    def encode(
            self,
            text,
            add_bos=False,
            add_eos=False,
    ):
        if not isinstance(text, str):
            raise TypeError("text must be a string.")

        token_ids = []

        if add_bos:
            token_ids.append(self.BOS)

        token_ids.extend(
            text.encode("utf-8")
        )

        if add_eos:
            token_ids.append(self.EOS)

        return token_ids

    def decode(self, token_ids):
        output = bytearray()

        for token_id in token_ids:
            token_id = int(token_id)

            if token_id in (
                    self.BOS,
                    self.EOS,
                    self.PAD,
            ):
                continue

            if not 0 <= token_id <= 255:
                raise ValueError(
                    f"Invalid token ID: {token_id}"
                )

            output.append(token_id)

        return output.decode(
            "utf-8",
            errors="replace",
        )

    def save(self, path):
        with open(path, "w", encoding="utf-8") as file:
            file.write(
                "SafetyOS Zero Byte Tokenizer\n"
            )
            file.write(
                f"VOCAB_SIZE={self.VOCAB_SIZE}\n"
            )

    @classmethod
    def load(cls, path):
        tokenizer = cls()

        with open(
                path,
                "r",
                encoding="utf-8",
        ):
            pass

        return tokenizer