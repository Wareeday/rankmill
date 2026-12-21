"""Exact overnight checkpoint IDs, kept outside the files hashed by checkpoint.

Only bridge revisions with identical overnight scoring, search and trial data.
Any further engine edit disables the bridge until compatibility is rechecked.
"""

# 0b2d67a (default only) and fc67919 (default and bounded cache).
LEGACY_DEFAULT_ENGINE = "8dc33bf3be9146f76bd850cffd3427090ae084bae68114f1bac95b45de94cb81"
BOUNDED_CACHE_ENGINE = "95bac0fe9bd7124f60d43f05820fbd3e7771300ff6941d53dfe6ce16bf8baf68"
TUNE_FALLBACK_ENGINE = "b2e0009a2fcfec778e42b20ab5fda3a1809294552b7ede522bf0c700beb436db"

# Same overnight search before and after adding a read-only progress snapshot.
# The recipe-bound and relevance-grade validation fixes since then reject invalid
# input but leave the scoring, search and trial sequence of valid runs unchanged.
PRE_PROGRESS_ENGINE = "f47e33e61244f9be07e18af90c2622feed54f22db34b96e35fd62569022fe8e2"
PROGRESS_ENGINE = "7e38cafdc5b77b83e4460b52fc7e6f2ff4659b8e1bd42e39dbbd60410e2e0899"
# Refusing a symlinked best.py changes only the final write, not the search.
BEST_PY_ENGINE = "578dfbedda159557879062854fc4bfc81689991ca9ac915eeabee43c3e2f9379"
