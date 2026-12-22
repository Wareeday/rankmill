"""Exact overnight checkpoint IDs, kept outside the files hashed by checkpoint.

Only bridge revisions with identical overnight scoring, search and trial data.
Any further engine edit disables the bridge until compatibility is rechecked.
"""

# 0b2d67a (default only) and fc67919 (default and bounded cache).
LEGACY_DEFAULT_ENGINE = "8dc33bf3be9146f76bd850cffd3427090ae084bae68114f1bac95b45de94cb81"
BOUNDED_CACHE_ENGINE = "95bac0fe9bd7124f60d43f05820fbd3e7771300ff6941d53dfe6ce16bf8baf68"
TUNE_FALLBACK_ENGINE = "b2e0009a2fcfec778e42b20ab5fda3a1809294552b7ede522bf0c700beb436db"

# Checkpoints hash raw source bytes. Pair each current engine only with its
# matching checkout of ac57d48 (before duplicate-key validation) and d70ccb0
# (before this compatibility change). Neither edit changes valid trials.
PROGRESS_PREDECESSORS = {
    "4977fd3f49abfc2eb5d0776ea9c18d180125ed19ec30c6f5950db959e718e3b3": (  # LF
        "f53b3e840646d2792a17ddffa773f9f3d6c3a7b3e8ac653280144fbda3fea32f",
        "98e8ff67a74157a0bdb411d6dfb48839025311f708459491847dba6d4fef4eeb",
    ),
    "5b9440a99c7ffee6c4ee67a3ccd902aedfea8db69cdce587c5a783c4e5321655": (  # CRLF
        "624d9d0268c0921b42e1c4fadabf9ba107bc49496171d6e68ad9c1fc89343479",
        "03a3972d6f1e6790c8e2165821fcd374f2c458614820384b6227c596d5a8b73c",
    ),
}
