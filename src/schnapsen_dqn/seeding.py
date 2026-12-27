"""Named random streams.

Every random generator is derived from a purpose ("train", "validation" or
"evaluation") plus some identifiers. Different purposes can therefore never
share a stream, even if the integer seeds are equal.
"""

import hashlib
import random


def derive_seed(purpose: str, *parts: object) -> int:
    key = "/".join([purpose, *map(str, parts)])
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")


def make_rng(purpose: str, *parts: object) -> random.Random:
    return random.Random(derive_seed(purpose, *parts))
