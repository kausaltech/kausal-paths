"""
Monte Carlo uncertainty; see ``docs/plans/monte-carlo-uncertainty.md``.

- ``distributions``: distributions as typed objects with named parameters and an inverse CDF (§7).
- ``sampling``: draws by variable, with a seed per variable and Latin hypercube by default, so
  that one quantity gets the same samples wherever it is used and in every scenario (§7).
- ``variables``: shared uncertain variables of an instance, which data points and number
  parameters refer to, so that one quantity is one draw wherever it is used.
- ``parameters``: number parameters that refer to a variable, in the loop and in a run of every
  sample at once.
- ``cells``: the samples of a dataset's uncertain cells, shared by the database and DVC stores.
- ``sample_frames``: samples as a vector column, the representation of option C (§5).
- ``reference``: the outer loop over samples, option B, which the fast route is tested against.
- ``vectorised``: every sample at once, option C in its hybrid form.
- ``summaries``: distributions per year for the API, cached.
"""
