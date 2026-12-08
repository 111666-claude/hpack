"""
HTTP/2 header encoding for Python.
"""
from __future__ import annotations

from .exceptions import HPACKDecodingError, HPACKError, InvalidTableIndex, InvalidTableIndexError, InvalidTableSizeError, OversizedHeaderListError
from .hpack import ChunkedDecoder, Decoder, Encoder, IncrementalDecoder, StreamingDecoder
from .struct import HeaderTuple, NeverIndexedHeaderTuple

__all__ = [
    "ChunkedDecoder",
    "Decoder",
    "Encoder",
    "HPACKDecodingError",
    "HPACKError",
    "HeaderTuple",
    "IncrementalDecoder",
    "InvalidTableIndex",
    "InvalidTableIndexError",
    "InvalidTableSizeError",
    "NeverIndexedHeaderTuple",
    "OversizedHeaderListError",
    "StreamingDecoder",
]

__version__ = "4.3.0+dev"
