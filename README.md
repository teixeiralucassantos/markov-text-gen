# markov-text-gen

A Markov chain text generator: builds an n-gram transition model from
training text, then generates new text by sampling, weighted by how
often each word actually followed a given n-gram in the training
data.

## Decisions worth knowing

- **Each n-gram maps to a *list* of observed next words, not a
  set.** A word that followed a given n-gram three times out of five
  in training must be three times as likely to be sampled again as
  one that followed it only once. Deduplicating into a set would
  silently throw away that frequency information and make every
  observed continuation equally likely, defeating the entire point of
  a frequency-weighted Markov model. Verified statistically across
  many seeded generations: a continuation observed 5x in training is
  sampled clearly more often than one observed 1x, not just "also
  possible."
- **`generate()` uses a private `random.Random(seed)` instance, not
  the shared `random` module.** A seeded generation must be
  reproducible regardless of what unrelated code elsewhere in the
  process has already drawn from the global random state - checked
  directly by heavily perturbing `random`'s global state (5000 calls)
  between two generations with the same seed and confirming the
  output is still byte-for-byte identical.
- **A dead end (an n-gram never followed by anything in training)
  stops generation cleanly, rather than raising** - this is an
  expected, valid outcome for any Markov chain trained on finite text,
  not an error condition.
- **Training on text with too few words for the chosen order raises
  immediately**, rather than silently building a chain with zero
  transitions that would only fail confusingly later, at generation
  time.

## Usage

```python
from markov_text_gen import MarkovChain

chain = MarkovChain(order=2)
chain.train(corpus_text)
chain.generate(max_words=50, seed=42)   # reproducible with the same seed
```

## Tests

`pytest` (13 tests) plus an end-to-end demo: training on a short
repeated corpus, generating text that stays within the training
vocabulary, a reproducibility check across heavy global-RNG
perturbation, a statistical frequency-weighting check on real corpus
continuations, and a deliberately-too-short training text for a high
order.

- `test_more_frequent_continuations_are_sampled_more_often` and the
  demo's "jumps vs. runs" check are the direct regression coverage
  for the frequency-weighting decision (list, not set).
- `test_generation_is_unaffected_by_prior_global_random_state` is the
  direct regression coverage for the private-RNG decision.
- `test_a_dead_end_state_stops_generation_early_rather_than_erroring`
  covers the dead-end-is-not-an-error behavior.

## Known limitations

- Tokenization is a plain `str.split()` on whitespace - no punctuation
  stripping, so `"fox."` and `"fox"` are treated as different tokens.
- No smoothing or backoff to a lower order when a high-order n-gram
  has no observed continuations - generation simply stops.
- Training accumulates across multiple `train()` calls on the same
  instance, but there's no way to remove or decay previously trained
  text.
