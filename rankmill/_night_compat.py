"""Exact overnight checkpoint IDs, kept outside the files hashed by checkpoint.

Only bridge revisions with identical overnight scoring, search and trial data.
Any further engine edit disables the bridge until compatibility is rechecked.
"""

# 0b2d67a (default only) and fc67919 (default and bounded cache).
LEGACY_DEFAULT_ENGINE = "8dc33bf3be9146f76bd850cffd3427090ae084bae68114f1bac95b45de94cb81"
BOUNDED_CACHE_ENGINE = "95bac0fe9bd7124f60d43f05820fbd3e7771300ff6941d53dfe6ce16bf8baf68"
TUNE_FALLBACK_ENGINE = "b2e0009a2fcfec778e42b20ab5fda3a1809294552b7ede522bf0c700beb436db"

# Same overnight search before and after adding a read-only progress snapshot.
# The recipe-bound, relevance-grade, symlink-save, checkpoint-schema, and
# callable-scorer, and invalid-ranking error-message validation fixes since then reject invalid input but leave
# the scoring, search and trial sequence of valid runs unchanged.
# The fetch-only input handling does not participate in overnight runs.
PRE_PROGRESS_ENGINE = "f53b3e840646d2792a17ddffa773f9f3d6c3a7b3e8ac653280144fbda3fea32f"
# Rejecting underscores in qrels scores preserves valid runs.
PROGRESS_ENGINE = "ef3997fa84aec9aefa96d905ffb4e6c3e45e24d5efb3ceffa1c0df41cded76fc"
