"""Train a tiny model to predict the next season in a four-token cycle."""

from stdgrad import (
    Adam, CrossEntropyLoss, Dropout, Embedding, LayerNorm, Linear, Sequential,
    Softmax, Tensor, manual_seed, no_grad,
)


def main() -> None:
    manual_seed(42)
    seasons = ("spring", "summer", "autumn", "winter")
    current = Tensor([0, 1, 2, 3])
    following = Tensor([1, 2, 3, 0])
    model = Sequential(
        Embedding(len(seasons), 8),
        LayerNorm(8),
        Dropout(0.2),
        Linear(8, len(seasons)),
    )
    optimizer = Adam(model.parameters(), lr=0.04)
    criterion = CrossEntropyLoss()

    # Measure both losses with dropout disabled for a fair comparison.
    model.eval()
    with no_grad():
        initial_loss = criterion(model(current), following).item()

    model.train()
    for _ in range(20):
        optimizer.zero_grad()
        # CrossEntropyLoss takes raw scores and handles normalization internally.
        loss = criterion(model(current), following)
        loss.backward(retain_graph=False)
        optimizer.step()

    model.eval()
    with no_grad():
        logits = model(current)
        final_loss = criterion(logits, following).item()
        probabilities = Softmax()(logits)
        predictions = probabilities.argmax(axis=-1)

    print(f"Training loss fell from {initial_loss:.4f} to {final_loss:.4f}")
    for i, season in enumerate(seasons):
        prediction = int(predictions[i].item())
        confidence = probabilities[i, prediction].item()
        print(f"{season} -> {seasons[prediction]} ({confidence:.2%})")


if __name__ == "__main__":
    main()
