"""Run the statistical drift check on artificial batches without image data."""
import numpy as np
from scipy.special import softmax
from src.detector import Reference, batch_features


def sample(rng, size):
    labels = rng.integers(3, size=size)
    logits = rng.normal(size=(size, 3)) + np.eye(3)[labels]
    return dict(emb=rng.normal(size=(size, 12)), label=labels,
                prob=softmax(logits, axis=1), imgstats=rng.normal(size=(size, 6)))


def main():
    rng = np.random.default_rng(42)
    reference = Reference(sample(rng, 120), n_perm=500)
    target = sample(rng, 50)
    del target["label"]
    for offset in (0, 2):
        batch = {k: v.copy() for k, v in target.items()}
        batch["emb"][:, :4] += offset
        features = batch_features(reference, batch, seed=42)
        p = features["p_value_unlab"]  # With no labels, only unlabelled tests contribute.
        print(f"Embedding offset {offset} SD | adjusted p = {p:.4g} | drift = {p < .05}")


if __name__ == "__main__":
    main()
