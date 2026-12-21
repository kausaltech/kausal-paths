"""
Monte Carlo uncertainty: a draft of the pieces in ``docs/plans/monte-carlo-uncertainty.md``.

The data side uses ``distributions`` (a data point's distribution) and ``sampling``
(`DatasetSnapshot.to_sample_frame`, `Context.sample_design`); node computation does not use
any of it yet:

- ``distributions``: distributions as typed objects with named parameters and an inverse CDF (§7).
- ``sampling``: draws by variable, with a seed per variable and Latin hypercube by default, so
  that one quantity gets the same samples wherever it is used and in every scenario (§7).
- ``sample_frames``: samples as a vector column, the representation of option C (§5).
- ``reference``: the outer loop over samples, option B, which the fast route is tested against.
"""
