"""Content keys of cached token blocks."""

from array import array
from collections.abc import Sequence
from hashlib import sha256


def hash_block(parent: bytes, token_ids: Sequence[int]) -> bytes:
    """Key one full block by its tokens and, through ``parent``, all before it.

    ``parent`` is the previous block's key, or empty for the first block. Hits
    are not compared token by token, so the hash must be collision resistant:
    a collision would silently serve another prompt's cache.
    """
    return sha256(parent + array("q", token_ids).tobytes()).digest()
