import random
from collections import Counter

import pytest

from markov_text_gen.chain import MarkovChain, MarkovError


class TestConstruction:
    def test_order_must_be_at_least_one(self):
        with pytest.raises(MarkovError, match="order must be at least 1"):
            MarkovChain(order=0)

    def test_negative_order_raises(self):
        with pytest.raises(MarkovError):
            MarkovChain(order=-1)


class TestTraining:
    def test_training_text_too_short_for_order_raises(self):
        m = MarkovChain(order=5)
        with pytest.raises(MarkovError, match="need more than order"):
            m.train("only four words")

    def test_generate_without_training_raises(self):
        m = MarkovChain()
        with pytest.raises(MarkovError, match="no training data"):
            m.generate()


class TestGeneration:
    def test_generated_text_stays_within_the_vocabulary(self):
        text = "the cat sat on the mat the cat ran away"
        m = MarkovChain(order=2)
        m.train(text)
        result = m.generate(max_words=20, seed=1)
        vocabulary = set(text.split())
        assert all(word in vocabulary for word in result.split())

    def test_generated_text_respects_max_words(self):
        text = "the cat sat on the mat the dog ran in the yard today"
        m = MarkovChain(order=1)
        m.train(text)
        result = m.generate(max_words=5, seed=1)
        assert len(result.split()) <= 5

    def test_same_seed_produces_identical_output(self):
        text = "the cat sat on the mat the cat ran away the dog sat"
        m = MarkovChain(order=2)
        m.train(text)
        assert m.generate(max_words=15, seed=42) == m.generate(max_words=15, seed=42)

    def test_different_seeds_can_produce_different_output(self):
        text = "a b a c a d a e a f a g a h a i"
        m = MarkovChain(order=1)
        m.train(text)
        outputs = {m.generate(max_words=4, seed=s) for s in range(20)}
        assert len(outputs) > 1

    def test_generation_is_unaffected_by_prior_global_random_state(self):
        """The core correctness concern: generate() must use a private
        Random instance, not the shared `random` module - otherwise
        unrelated code elsewhere in the process drawing from the
        global random state would silently change this chain's
        'reproducible' seeded output."""
        text = "the cat sat on the mat the cat ran away the dog sat"
        m = MarkovChain(order=2)
        m.train(text)
        baseline = m.generate(max_words=15, seed=42)

        random.seed(0)
        for _ in range(1000):
            random.random()

        after_burning_global_state = m.generate(max_words=15, seed=42)
        assert baseline == after_burning_global_state

    def test_a_dead_end_state_stops_generation_early_rather_than_erroring(self):
        """'beta' is never followed by anything in training, so a
        generation that reaches it must stop cleanly instead of
        raising - a dead end is an expected outcome, not an error."""
        text = "alpha beta"
        m = MarkovChain(order=1)
        m.train(text)
        result = m.generate(max_words=50, seed=1)
        assert result.split() == ["alpha", "beta"]


class TestFrequencyWeighting:
    def test_more_frequent_continuations_are_sampled_more_often(self):
        """The core correctness concern for the transition table: a
        word observed following a given n-gram more often in training
        must be proportionally more likely to be picked again - not
        just equally likely because it's merely 'a known option'.
        Checked statistically across many seeded generations."""
        text = "a b a c a b a b a b a b"  # after "a": b appears 5x, c appears 1x
        m = MarkovChain(order=1)
        m.train(text)

        counts = Counter()
        for seed in range(500):
            words = m.generate(max_words=2, seed=seed).split()
            if words[0] == "a" and len(words) > 1:
                counts[words[1]] += 1

        assert counts["b"] > counts["c"] * 2  # b should clearly dominate, not be roughly equal

    def test_a_single_observed_continuation_is_always_chosen(self):
        text = "x y x y x y"
        m = MarkovChain(order=1)
        m.train(text)
        for seed in range(20):
            words = m.generate(max_words=2, seed=seed).split()
            if words[0] == "x":
                assert words[1] == "y"


class TestMultipleTrainingCalls:
    def test_training_on_multiple_texts_accumulates_transitions(self):
        m = MarkovChain(order=1)
        m.train("a b a b")
        m.train("a c a c")
        counts = Counter()
        for seed in range(200):
            words = m.generate(max_words=2, seed=seed).split()
            if words[0] == "a" and len(words) > 1:
                counts[words[1]] += 1
        assert counts["b"] > 0 and counts["c"] > 0
