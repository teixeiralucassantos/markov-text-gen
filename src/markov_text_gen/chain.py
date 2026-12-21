"""A Markov chain text generator: build an n-gram model from training
text, then generate new text by sampling, weighted by how often each
word actually followed a given n-gram in the training data.
"""

from __future__ import annotations

import random
from collections import defaultdict

__all__ = ["MarkovChain", "MarkovError"]


class MarkovError(ValueError):
    pass


class MarkovChain:
    def __init__(self, order: int = 2) -> None:
        if order < 1:
            raise MarkovError(f"order must be at least 1, got {order}")
        self.order = order
        # Each key maps to a *list* of observed next words, not a set
        # - a word that followed a given n-gram three times out of
        # five must be three times as likely to be picked again as
        # one that followed it only once. Deduplicating into a set
        # here would silently throw away that frequency information
        # and make every observed continuation equally likely.
        self._transitions: dict[tuple[str, ...], list[str]] = defaultdict(list)
        self._starts: list[tuple[str, ...]] = []

    def train(self, text: str) -> None:
        words = text.split()
        if len(words) <= self.order:
            raise MarkovError(
                f"training text has only {len(words)} words, "
                f"need more than order={self.order} to build any transition"
            )

        self._starts.append(tuple(words[: self.order]))
        for i in range(len(words) - self.order):
            key = tuple(words[i : i + self.order])
            next_word = words[i + self.order]
            self._transitions[key].append(next_word)

    def generate(self, max_words: int = 50, seed: int | None = None) -> str:
        if not self._starts:
            raise MarkovError("no training data - call train() at least once first")

        # A private Random instance, not the shared `random` module -
        # so a seeded generation is reproducible and unaffected by
        # whatever unrelated code elsewhere in the process may have
        # already drawn from the global random state.
        rng = random.Random(seed)

        current = rng.choice(self._starts)
        result = list(current)

        while len(result) < max_words:
            next_words = self._transitions.get(current)
            if not next_words:
                break  # a dead end: this n-gram was never followed by anything
            chosen = rng.choice(next_words)
            result.append(chosen)
            current = tuple(result[-self.order :])

        return " ".join(result)
