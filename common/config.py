"""Single source of truth shared by ALL members. Change here, everyone gets it."""

from common.vocabulary import LABELS   # our 20 signs live in common/vocabulary.py

SIGNS = LABELS        # same list, kept under the old name so existing scripts keep working

SEQ_LEN = 32          # every sign is resampled to 32 frames
FLIP_INPUT = False    # mirror gotcha: if live accuracy << test accuracy, try True (everywhere!)