from tokenizer.tokenizer import Tokenizer


def argmax(values):
    best_index = 0
    best_value = values[0]

    for index, value in enumerate(values):
        if value > best_value:
            best_value = value
            best_index = index

    return best_index


def generate(
        model,
        tokenizer,
        prompt,
        max_new_tokens=32,
):
    tokens = tokenizer.encode(prompt)

    for _ in range(max_new_tokens):
        context = tokens[
                  -model.context_length:
                  ]

        logits = model(context)

        last_logits = logits.data[-1]

        next_token = argmax(
            last_logits
        )

        tokens.append(next_token)

        if next_token == tokenizer.EOS:
            break

    return tokenizer.decode(tokens)