"""Train a tiny causal Transformer and generate characters with python -m examples.char_lm."""

import random

from milligrad import (
    Adam, CrossEntropyLoss, Embedding, LayerNorm, Linear, Module, Tensor,
    TransformerEncoderBlock, no_grad,
)


TEXT = "one two one"
VOCAB = "".join(sorted(set(TEXT)))
CONTEXT = 3


def encode(text):
    return [VOCAB.index(char) for char in text]


def training_batch():
    # Each target is the input shifted by one character. After a space the
    # next character is either "t" or "o", depending on what came before.
    ids = encode(TEXT)
    windows = Tensor([ids[i:i + CONTEXT + 1] for i in range(len(ids) - CONTEXT)])
    return windows[:, :-1], windows[:, 1:]


class CharLM(Module):
    """Map a batch of character IDs to next-character logits at every position."""

    def __init__(self):
        super().__init__()
        width = 6
        self.token = Embedding(len(VOCAB), width)
        self.position = Embedding(CONTEXT, width)
        self.block = TransformerEncoderBlock(width, num_heads=2, ff_dim=12, causal=True)
        self.norm = LayerNorm(width)
        self.head = Linear(width, len(VOCAB))

    def forward(self, ids):
        if ids.ndim != 2 or not 1 <= ids.shape[1] <= CONTEXT:
            raise ValueError(f"Expected (batch, time) IDs with 1 to {CONTEXT} positions")
        positions = Tensor(list(range(ids.shape[1])))
        x = self.token(ids) + self.position(positions)
        return self.head(self.norm(self.block(x)))


def loss_for(model, x, y):
    # Cross entropy expects one row of raw scores per target character.
    logits = model(x).reshape((x.size, len(VOCAB)))
    return CrossEntropyLoss()(logits, y.reshape((y.size,)))


def train(steps=12):
    random.seed(42)
    x, y = training_batch()
    model = CharLM()
    optimizer = Adam(model.parameters(), lr=0.07)
    model.eval()
    with no_grad():
        initial = loss_for(model, x, y).item()

    model.train()
    for _ in range(steps):
        optimizer.zero_grad()
        loss = loss_for(model, x, y)
        loss.backward(retain_graph=False)
        optimizer.step()

    model.eval()
    with no_grad():
        final = loss_for(model, x, y).item()
    return model, initial, final


@no_grad()
def generate(model, prompt, new_chars):
    """Greedily extend a prompt using only the most recent context window."""
    if not prompt:
        raise ValueError("The prompt must contain at least one character")
    model.eval()
    ids = encode(prompt)
    for _ in range(new_chars):
        scores = model(Tensor([ids[-CONTEXT:]]))[0, -1].to_list()
        ids.append(scores.index(max(scores)))
    return "".join(VOCAB[i] for i in ids)


def main():
    model, initial, final = train()
    print(f"Training loss fell from {initial:.4f} to {final:.4f}")
    for prompt in ("one ", "two "):
        print(f"{prompt!r} -> {generate(model, prompt, 11)!r}")


if __name__ == "__main__":
    main()
