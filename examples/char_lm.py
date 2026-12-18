"""Train a tiny causal Transformer and generate characters with python -m examples.char_lm."""

import argparse
import random

from milligrad import (
    Adam, CrossEntropyLoss, Embedding, LayerNorm, Linear, Module, Tensor,
    TransformerEncoderBlock, load_checkpoint, no_grad, save_checkpoint,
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


def train(steps=12, *, resume=None, save=None):
    """Run the requested number of additional steps, optionally from a checkpoint."""
    random.seed(42)
    x, y = training_batch()
    model = CharLM()
    optimizer = Adam(model.parameters(), lr=0.07)
    start = load_checkpoint(resume, model, optimizer) if resume is not None else 0
    model.eval()
    with no_grad():
        initial = loss_for(model, x, y).item()

    model.train()
    for _ in range(steps):
        optimizer.zero_grad()
        loss = loss_for(model, x, y)
        loss.backward(retain_graph=False)
        optimizer.step()

    if save is not None:
        save_checkpoint(save, model, optimizer, step=start + steps)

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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, help="Additional training steps (default 12)")
    parser.add_argument("--save", metavar="PATH", help="Save a training checkpoint after the last step")
    parser.add_argument("--resume", metavar="PATH", help="Continue training from a checkpoint")
    parser.add_argument("--load", metavar="PATH", help="Load weights and generate text without training")
    args = parser.parse_args()

    if args.load is not None:
        if args.resume is not None or args.save is not None or args.steps is not None:
            parser.error("--load is for generation only")
        model = CharLM()
        load_checkpoint(args.load, model)
    else:
        steps = 12 if args.steps is None else args.steps
        if steps < 0:
            parser.error("--steps must be nonnegative")
        model, initial, final = train(steps, resume=args.resume, save=args.save)
        print(f"Training loss {initial:.4f} -> {final:.4f}")
    for prompt in ("one ", "two "):
        print(f"{prompt!r} -> {generate(model, prompt, 11)!r}")


if __name__ == "__main__":
    main()
