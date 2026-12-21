"""Markov chain text generation with configurable n-gram order."""

from .chain import MarkovChain, MarkovError

__version__ = "0.1.0"

__all__ = ["MarkovChain", "MarkovError"]
