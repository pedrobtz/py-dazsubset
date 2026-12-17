"""Shared test settings: the hypothesis profiles.

`HYPOTHESIS_PROFILE` chooses one: `quick` (the default, and the quick CI
profile) or `full` (ten times the examples, the full CI profile's test jobs).
A test that sets its own `max_examples` keeps it.

The brute-force oracles of later stages are in `tests/brute.py`, imported as
`import brute` (pytest puts `tests/` on the path).
"""

import os

from hypothesis import HealthCheck, settings

settings.register_profile("quick", max_examples=100, deadline=None)
settings.register_profile(
    "full", max_examples=1000, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "quick"))
