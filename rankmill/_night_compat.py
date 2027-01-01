"""Exact overnight checkpoint IDs, kept outside the files hashed by checkpoint.

Only bridge revisions with identical overnight scoring, search and trial data.
Any further engine edit disables the bridge until compatibility is rechecked.
"""

# 0b2d67a (default only) and fc67919 (default and bounded cache).
LEGACY_DEFAULT_ENGINE = "8dc33bf3be9146f76bd850cffd3427090ae084bae68114f1bac95b45de94cb81"
BOUNDED_CACHE_ENGINE = "95bac0fe9bd7124f60d43f05820fbd3e7771300ff6941d53dfe6ce16bf8baf68"
TUNE_FALLBACK_ENGINE = "b2e0009a2fcfec778e42b20ab5fda3a1809294552b7ede522bf0c700beb436db"

# Same overnight search before and after adding a read-only progress snapshot.
# Successive input-validation and fetch changes did not alter trial data.
PRE_PROGRESS_ENGINE = "518a431c681702883074561406013a381ee30d80a869c4c244d8e067d3e579d7"
PRE_SURROGATE_ENGINE = "a59b86a6c485a55306ba4e01ad4ee00efe3ff134a26f28a7de116d70be1cce3c"
# Including data.py in the tune engine id does not alter overnight trial
# data (the checkpoint digest already hashed data.py), so the previous
# progress engine remains resumable.
PRE_DATA_HASH_ENGINE = "448812536077cfaf17200da67eccbab456c678e5041a5146b04f5f2a4f41ac34"
# The recall denominator now counts only positively graded judgments.
# nDCG, the search and the trial sequence are unchanged, so checkpoints
# remain resumable; trials recorded before this change keep the recall
# definition they were scored with.
PRE_RECALL_FIX_ENGINE = "2705781baba6d6ab032a1e3d8a6b6a0711c0a25d8a0ae1b28e8294d3b968bc06"
# Upstream main after the SciFact streaming change (#247), which altered
# data.py without bumping PROGRESS_ENGINE; trial data is unchanged.
PRE_STREAM_ENGINE = "a7590ea58b19eaedd01eb0cd6d678bff12eb27615ab6e14877bc8e28c8f80f2d"
PROGRESS_ENGINE = "7f6cf57ca65a7102707b8b9c5483158e899f7746ef26c115e603e30ce9c71ef1"

# Adding time and state to progress.json does not change the search or trial data.
PRE_STATE_ENGINE = "c85a5e9ae1ab93557726b8ed92ee757dcb1690c79aa4479297dfaf015b95be23"
STATE_ENGINE = "7b0c0f924088fa7bec7b917bccb81d491e146b5f42db9955b18a14108f607d0a"
