"""
Tests for the reusable incremental (fragmented) HPACK header-block decoder.

The existing :meth:`hpack.Decoder.decode` only accepts a complete header
block. These tests exercise the fragment-level entry points
(``decode_chunk`` / ``decode_incremental`` / ``decode_chunks`` and the
:class:`hpack.IncrementalDecoder` facade) and verify that arbitrary byte
splits -- including splits inside variable-length integers and Huffman
strings -- produce exactly the same field order, raw/text results and
dynamic-table state as a single :meth:`Decoder.decode` call, that consecutive
blocks share context, that incomplete fields are never delivered early, and
that a failed block rolls back without poisoning later blocks.

The hard-coded vector ``824085f2...1697f`` is the 17-byte block

    82                      indexed static entry 2  -> :method: GET
    40 85 f2b24a84ff        incremental literal, Huffman name "x-test"
    88 a0f54cb771d1697f     Huffman value "long-value"

and ``be84`` is the follow-up block that references the newly created dynamic
entry (index 62 -> x-test: long-value) and static entry 4 (:path: /).
"""

from __future__ import annotations

import json
import os
import random

import pytest

from hpack import (
    ChunkedDecoder,
    Decoder,
    Encoder,
    HPACKDecodingError,
    IncrementalDecoder,
    InvalidTableIndex,
    InvalidTableSizeError,
    NeverIndexedHeaderTuple,
    OversizedHeaderListError,
    StreamingDecoder,
)
from hpack.hpack import _IncrementalBlock, encode_integer, peek_integer
from hpack.table import HeaderTable, table_entry_size

VECTOR_BLOCK = bytes.fromhex("824085f2b24a84ff88a0f54cb771d1697f")
FOLLOWUP_BLOCK = bytes.fromhex("be84")

EXPECTED_TEXT = [(":method", "GET"), ("x-test", "long-value")]
EXPECTED_RAW = [(b":method", b"GET"), (b"x-test", b"long-value")]
EXPECTED_FOLLOWUP_TEXT = [("x-test", "long-value"), (":path", "/")]
EXPECTED_FOLLOWUP_RAW = [(b"x-test", b"long-value"), (b":path", b"/")]

LITERAL_AB = b"\x40\x01a\x01b"
# 7-bit prefix saturated at 127 followed by a terminating byte -> index 128.
UNREACHABLE_INDEX = b"\xff\x01"


def _all_compositions(data: bytes):
    """Yield every way of splitting ``data`` into contiguous fragments."""
    n = len(data)
    for mask in range(1 << (n - 1)):
        parts: list[bytes] = []
        start = 0
        for i in range(n - 1):
            if mask & (1 << i):
                parts.append(data[start:i + 1])
                start = i + 1
        parts.append(data[start:])
        yield parts


def _first_compositions(data: bytes, limit: int):
    """Yield at most ``limit`` split patterns without enumerating all."""
    n = len(data)
    produced = 0
    for mask in range(1 << (n - 1)):
        parts: list[bytes] = []
        start = 0
        for i in range(n - 1):
            if mask & (1 << i):
                parts.append(data[start:i + 1])
                start = i + 1
        parts.append(data[start:])
        yield parts
        produced += 1
        if produced >= limit:
            return


class TestAcceptanceVector:
    """The task's concrete verification vectors."""

    def test_vector_is_a_valid_complete_block(self):
        assert Decoder().decode(VECTOR_BLOCK) == EXPECTED_TEXT
        assert Decoder().decode(VECTOR_BLOCK, raw=True) == EXPECTED_RAW

    def test_followup_uses_dynamic_table_from_first_block(self):
        decoder = Decoder()
        assert decoder.decode(VECTOR_BLOCK) == EXPECTED_TEXT
        assert decoder.decode(FOLLOWUP_BLOCK) == EXPECTED_FOLLOWUP_TEXT
        assert decoder.decode(FOLLOWUP_BLOCK, raw=True) == EXPECTED_FOLLOWUP_RAW
        assert list(decoder.header_table.dynamic_entries) == [
            (b"x-test", b"long-value"),
        ]

    @pytest.mark.parametrize("cut", range(len(VECTOR_BLOCK) + 1))
    def test_every_single_cut_via_decode_incremental(self, cut):
        decoder = Decoder()
        headers = decoder.decode_incremental(VECTOR_BLOCK[:cut])
        headers += decoder.decode_incremental(VECTOR_BLOCK[cut:], final=True)
        assert headers == EXPECTED_TEXT
        # The dynamic table ends in exactly the state of one-shot decode.
        reference = Decoder()
        reference.decode(VECTOR_BLOCK)
        assert list(decoder.header_table.dynamic_entries) == list(
            reference.header_table.dynamic_entries,
        )
        assert decoder.decode(FOLLOWUP_BLOCK) == EXPECTED_FOLLOWUP_TEXT

    def test_byte_at_a_time_text_and_raw(self):
        for raw, expected in ((False, EXPECTED_TEXT), (True, EXPECTED_RAW)):
            decoder = Decoder()
            headers: list = []
            for byte in VECTOR_BLOCK:
                headers.extend(decoder.decode_chunk(bytes([byte]), raw=raw))
            decoder.finish_block()
            assert headers == expected
            assert decoder.decode(FOLLOWUP_BLOCK, raw=raw) == (
                EXPECTED_FOLLOWUP_RAW if raw else EXPECTED_FOLLOWUP_TEXT
            )

    def test_all_binary_split_patterns_on_small_blocks(self):
        # Exhaustively exercise every cut/no-cut combination for small but
        # complete blocks (a full enumeration of the 17-byte vector's 65k
        # compositions is redundant with the parametrized cuts, byte-at-a-time
        # and randomized checks above).
        for block in (LITERAL_AB, LITERAL_AB + b"\x82"):
            reference = Decoder()
            expected = reference.decode(block)
            expected_entries = list(reference.header_table.dynamic_entries)
            for parts in _all_compositions(block):
                decoder = Decoder()
                assert decoder.decode_chunks(parts) == expected
                assert list(decoder.header_table.dynamic_entries) == (
                    expected_entries
                )

        # A block referencing the dynamic table (0xbe -> dynamic index 62,
        # which LITERAL_AB creates) must survive every split when the same
        # context is primed first.
        dynamic_followup = b"\xbe\x84"
        reference = Decoder()
        reference.decode(LITERAL_AB)
        expected = reference.decode(dynamic_followup)
        expected_entries = list(reference.header_table.dynamic_entries)
        for parts in _all_compositions(dynamic_followup):
            decoder = Decoder()
            decoder.decode(LITERAL_AB)
            assert decoder.decode_chunks(parts) == expected
            assert list(decoder.header_table.dynamic_entries) == (
                expected_entries
            )

    def test_incremental_then_followup_both_fragmented(self):
        rng = random.Random(143143)
        for _ in range(100):
            cuts = sorted(
                rng.sample(range(1, len(VECTOR_BLOCK)), rng.randint(1, 4)),
            )
            parts, prev = [], 0
            for cut in cuts + [len(VECTOR_BLOCK)]:
                parts.append(VECTOR_BLOCK[prev:cut])
                prev = cut

            decoder = Decoder()
            assert decoder.decode_chunks(parts) == EXPECTED_TEXT

            cut2 = rng.randint(0, len(FOLLOWUP_BLOCK))
            follow = decoder.decode_incremental(FOLLOWUP_BLOCK[:cut2])
            follow += decoder.decode_incremental(
                FOLLOWUP_BLOCK[cut2:], final=True,
            )
            assert follow == EXPECTED_FOLLOWUP_TEXT


class TestDeliverySemantics:
    """Partial fields must never be delivered before they are complete."""

    def test_complete_first_field_delivered_while_second_is_partial(self):
        decoder = Decoder()
        # Only the first byte of the second field (0x40) has arrived: the
        # indexed :method: GET field (0x82) is complete.
        first_batch = decoder.decode_chunk(VECTOR_BLOCK[:2])
        assert first_batch == [(":method", "GET")]

        # A few more bytes still do not complete the Huffman name/value.
        assert decoder.decode_chunk(VECTOR_BLOCK[2:6]) == []
        # The final fragment completes the literal field.
        rest = decoder.decode_chunk(VECTOR_BLOCK[6:], final=True)
        assert rest == [("x-test", "long-value")]

    def test_empty_fragments_are_noops(self):
        decoder = Decoder()
        assert decoder.decode_chunk(b"") == []
        assert decoder.decode_incremental(b"") == []
        assert decoder.decode_chunks([b"", b"", VECTOR_BLOCK[:5], b"",
                                     VECTOR_BLOCK[5:]]) == EXPECTED_TEXT

    def test_final_flag_closes_block(self):
        decoder = Decoder()
        batch = decoder.decode_chunk(VECTOR_BLOCK[:-1])
        assert len(batch) == 1  # only :method could have completed... actually
        # The last byte completes the Huffman value; feed it with final=True.
        last = decoder.decode_chunk(VECTOR_BLOCK[-1:], final=True)
        assert last == [("x-test", "long-value")]
        assert decoder._incremental_block is None

    def test_finish_without_open_block_is_valid(self):
        decoder = Decoder()
        assert decoder.finish_block() == []
        assert decoder.end_block() == []


class TestErrorDeterminismAndIsolation:
    """Truncation / bad index / bad size / oversize raise and roll back."""

    def test_truncated_literal_at_finish(self):
        decoder = Decoder()
        # Incremental literal claiming a 5-byte value but supplying 2.
        decoder.decode_chunk(b"\x40\x01a\x05ab")
        with pytest.raises(HPACKDecodingError, match="Truncated"):
            decoder.finish_block()
        assert decoder._incremental_block is None
        assert len(decoder.header_table.dynamic_entries) == 0
        # Decoder is immediately reusable.
        assert decoder.decode(b"\x84") == [(":path", "/")]

    def test_truncated_varint_spanning_chunks(self):
        decoder = Decoder()
        for fragment in (b"\xff", b"\x80", b"\x80"):
            decoder.decode_chunk(fragment)
        with pytest.raises(HPACKDecodingError):
            decoder.finish_block()
        assert decoder.decode(b"\x82") == [(":method", "GET")]

    def test_truncated_huffman_string_mid_bytes(self):
        decoder = Decoder()
        # Name length declares 5 Huffman bytes; only 3 arrive before end.
        with pytest.raises(HPACKDecodingError):
            decoder.decode_chunks([b"\x00\x85\xf2\xb2J"])
        assert len(decoder.header_table.dynamic_entries) == 0

    def test_invalid_huffman_payload_through_fragments_rolls_back(self):
        decoder = Decoder()
        decoder.decode(LITERAL_AB)  # prime a:b
        snapshot = list(decoder.header_table.dynamic_entries)
        # Never-indexed literal with a one-byte invalid Huffman value 0xff.
        blob = b"\x10\x01a\x81\xff"
        with pytest.raises(HPACKDecodingError):
            for byte in blob:
                decoder.decode_chunk(bytes([byte]))
            decoder.finish_block()
        assert list(decoder.header_table.dynamic_entries) == snapshot
        assert decoder.decode(b"\x82") == [(":method", "GET")]

    def test_index_zero_is_invalid_incremental(self):
        decoder = Decoder()
        with pytest.raises(InvalidTableIndex):
            decoder.decode_incremental(b"\x80", final=True)
        assert len(decoder.header_table.dynamic_entries) == 0
        assert decoder.decode(b"\x82") == [(":method", "GET")]

    def test_far_index_in_second_field_rolls_back_first(self):
        decoder = Decoder()
        decoder.decode(LITERAL_AB)  # primes dynamic index 62 = a:b
        snapshot = list(decoder.header_table.dynamic_entries)
        with pytest.raises(InvalidTableIndex):
            decoder.decode_chunks([b"\x40\x01c\x01d", UNREACHABLE_INDEX])
        # The valid c:d literal from the rejected block is rolled back too.
        assert list(decoder.header_table.dynamic_entries) == snapshot
        assert decoder.header_table._current_size == table_entry_size(
            b"a", b"b",
        )
        # The primed context still works: index 62 is a:b.
        assert decoder.decode(b"\xbe") == [("a", "b")]

    def test_invalid_indexed_name_in_literal_across_chunks(self):
        decoder = Decoder()
        blob = b"\x0f\x80\x01\x01x"  # 4-bit name index resolves to 143
        with pytest.raises(InvalidTableIndex):
            for i, byte in enumerate(blob):
                decoder.decode_chunk(bytes([byte]))
            decoder.finish_block()
        assert len(decoder.header_table.dynamic_entries) == 0

    def test_table_size_update_above_max(self):
        decoder = Decoder()
        decoder.max_allowed_table_size = 100
        # 5-bit saturated prefix + continuation: 31 + 102 = 133 > 100.
        with pytest.raises(InvalidTableSizeError):
            decoder.decode_chunks([b"\x3f", b"\x66"])
        assert decoder.header_table.maxsize == HeaderTable.DEFAULT_SIZE
        assert len(decoder.header_table.dynamic_entries) == 0
        decoder.max_allowed_table_size = HeaderTable.DEFAULT_SIZE
        assert decoder.decode(VECTOR_BLOCK) == EXPECTED_TEXT
        assert decoder.decode(FOLLOWUP_BLOCK) == EXPECTED_FOLLOWUP_TEXT

    def test_table_size_update_after_header_rejected(self):
        decoder = Decoder()
        with pytest.raises(HPACKDecodingError, match="start of the block"):
            decoder.decode_chunks([b"\x82", b"\x20"])
        assert len(decoder.header_table.dynamic_entries) == 0
        assert decoder.decode(b"\x84") == [(":path", "/")]

    def test_oversized_header_list_chunked(self):
        decoder = Decoder(max_header_list_size=40)
        with pytest.raises(OversizedHeaderListError):
            decoder.decode_chunks([LITERAL_AB, LITERAL_AB])
        assert len(decoder.header_table.dynamic_entries) == 0
        assert decoder.header_table._current_size == 0
        assert decoder.decode(b"\x84") == [(":path", "/")]

    def test_oversized_header_list_bytewise(self):
        decoder = Decoder(max_header_list_size=40)
        blob = LITERAL_AB * 2
        with pytest.raises(OversizedHeaderListError):
            for byte in blob:
                decoder.decode_chunk(bytes([byte]))
            decoder.finish_block()
        assert len(decoder.header_table.dynamic_entries) == 0

    def test_failed_block_does_not_pollute_next_block(self):
        decoder = Decoder()
        # Block 1 succeeds through the incremental entry.
        decoder.decode_chunks([VECTOR_BLOCK[:5], VECTOR_BLOCK[5:12],
                               VECTOR_BLOCK[12:]])
        assert list(decoder.header_table.dynamic_entries) == [
            (b"x-test", b"long-value"),
        ]
        # Block 2 fails on an invalid index.
        with pytest.raises(InvalidTableIndex):
            decoder.decode_incremental(UNREACHABLE_INDEX, final=True)
        # Block 3 (the follow-up vector) still resolves block 1's entry.
        assert decoder.decode(FOLLOWUP_BLOCK) == EXPECTED_FOLLOWUP_TEXT
        assert list(decoder.header_table.dynamic_entries) == [
            (b"x-test", b"long-value"),
        ]

    def test_error_in_middle_of_fragment_stream_resets_session(self):
        decoder = Decoder()
        decoder.decode_chunk(b"\x82")  # complete field, delivered
        with pytest.raises(HPACKDecodingError):
            decoder.decode_chunk(b"\xff\x80")  # over-long-ish / dangling
            decoder.finish_block()
        # Session state must be gone; a fresh fragmented block works.
        assert decoder._incremental_block is None
        assert decoder.decode_chunks([VECTOR_BLOCK[:10], VECTOR_BLOCK[10:]]) == (
            EXPECTED_TEXT
        )


class TestBoundedBuffering:
    """The unfinished-field buffer must not grow with the stream length."""

    def test_completed_fields_are_drained_byte_by_byte(self):
        decoder = Decoder(max_header_list_size=10**8)
        for _ in range(5000):
            batch = decoder.decode_chunk(b"\x82")
            assert batch == [(":method", "GET")]
            # Every 0x82 is a complete field, so nothing remains buffered.
            assert decoder._incremental_block.buffer == bytearray()
        decoder.finish_block()

    def test_buffer_holds_only_current_large_field(self):
        big_value = b"v" * 300_000
        encoder = Encoder()
        block = encoder.encode(
            [("a", "b")] * 200 + [("x-big", big_value.decode())],
            huffman=False,
        )
        decoder = Decoder(max_header_list_size=10**8)
        collected: list = []
        for i in range(0, len(block), 4096):
            collected.extend(decoder.decode_chunk(block[i:i + 4096]))
        decoder.finish_block()
        assert collected[-1] == ("x-big", big_value.decode())

        # Feed all but the final byte one at a time: the retained buffer is
        # exactly the tail of the single last field (whose first byte is the
        # incremental-literal marker), not the preceding 200 fields.
        decoder2 = Decoder(max_header_list_size=10**8)
        for i in range(len(block) - 1):
            decoder2.decode_chunk(block[i:i + 1])
        pending = decoder2._incremental_block.buffer
        assert pending[0] == 0x40
        assert len(pending) < len(big_value) + 64
        with pytest.raises(HPACKDecodingError):
            decoder2.finish_block()

    def test_declared_huge_length_does_not_preallocate_buffer(self):
        decoder = Decoder()
        huge_length = 10_000_000
        length_bytes = bytes(encode_integer(huge_length, 7))
        # 0x40 = incremental literal with a literal name; name len 1 "a";
        # then the value length declares 10 MB but only 100 payload bytes
        # are sent.
        fragment = b"\x40\x01a" + length_bytes + b"x" * 100
        decoder.decode_chunk(fragment)
        pending = decoder._incremental_block.buffer
        assert len(pending) < 512
        with pytest.raises(HPACKDecodingError):
            decoder.finish_block()
        # The unfinished field was never indexed.
        assert len(decoder.header_table.dynamic_entries) == 0


class TestApiSurfaceAndTypes:
    """The new entry points are exported and preserve tuple subclasses."""

    def test_classes_exported_and_aliases(self):
        assert IncrementalDecoder is StreamingDecoder
        assert ChunkedDecoder is IncrementalDecoder

    def test_incremental_decoder_collect_at_end(self):
        decoder = IncrementalDecoder()
        for i in range(0, len(VECTOR_BLOCK), 3):
            decoder.feed(VECTOR_BLOCK[i:i + 3])
        assert decoder.finish() == EXPECTED_TEXT
        assert decoder.headers == []  # cleared after finish
        assert decoder.decoder.decode(FOLLOWUP_BLOCK) == EXPECTED_FOLLOWUP_TEXT

    def test_incremental_decoder_stream_batches(self):
        decoder = IncrementalDecoder(raw=True)
        collected: list = []
        for byte in VECTOR_BLOCK:
            collected.extend(decoder.feed(bytes([byte])))
        assert decoder.finish() == EXPECTED_RAW
        assert collected == EXPECTED_RAW

    def test_incremental_decoder_can_wrap_existing_decoder(self):
        core = Decoder()
        core.decode(VECTOR_BLOCK)
        stream = IncrementalDecoder(decoder=core)
        assert stream.header_table is core.header_table
        assert stream.decode_chunks([FOLLOWUP_BLOCK[:1], FOLLOWUP_BLOCK[1:]]) == (
            EXPECTED_FOLLOWUP_TEXT
        )

    def test_never_indexed_tuple_type_preserved_through_chunks(self):
        # Never-indexed literal with literal name/value.
        block = b"\x10\x01a\x01b"
        decoder = Decoder()
        headers = decoder.decode_chunks([block[:2], block[2:]])
        assert len(headers) == 1
        assert isinstance(headers[0], NeverIndexedHeaderTuple)
        assert tuple(headers[0]) == ("a", "b")
        assert len(decoder.header_table.dynamic_entries) == 0

    def test_decoder_alias_methods_share_behavior(self):
        decoder = Decoder()
        via_feed = decoder.feed(VECTOR_BLOCK[:3])
        via_push = decoder.push(VECTOR_BLOCK[3:9])
        via_fragment = decoder.decode_fragment(VECTOR_BLOCK[9:])
        via_finish = decoder.finish()
        assert via_feed == [(":method", "GET")]
        assert via_push == []
        assert via_fragment == [("x-test", "long-value")]
        assert via_finish == []

    def test_decode_stream_accepts_chunk_iterable(self):
        decoder = Decoder()
        assert decoder.decode_stream(
            [VECTOR_BLOCK[:4], VECTOR_BLOCK[4:11], VECTOR_BLOCK[11:]],
        ) == EXPECTED_TEXT


class TestParityWithEncoderAndFixtures:
    """Cross-check the incremental path against one-shot decoding broadly."""

    def test_random_encoder_blocks_parity_and_context_reuse(self):
        rng = random.Random(20261209)
        names = [
            ":method", ":path", ":scheme", ":status", "x-test", "x-long",
            "custom-key", "accept", "x-aaaaaaaa", "x-bbb",
        ]
        values = [
            "GET", "/", "/index.html", "https", "200", "long-value",
            "a" * 50, "b" * 200, "", "gzip, deflate", "x" * 1000,
        ]
        for trial in range(40):
            headers = []
            for _ in range(rng.randint(1, 12)):
                name = rng.choice(names)
                value = rng.choice(values)
                if rng.random() < 0.1:
                    headers.append((name, value, True))
                else:
                    headers.append((name, value))
            huffman = rng.random() < 0.7
            encoder = Encoder()
            if rng.random() < 0.3:
                encoder.header_table_size = rng.choice(
                    [0, 64, 256, 1024, 4096],
                )
            block = encoder.encode(headers, huffman=huffman)

            ref_text = Decoder()
            expected_text = ref_text.decode(block)
            ref_entries = list(ref_text.header_table.dynamic_entries)
            ref_size = ref_text.header_table._current_size
            ref_max = ref_text.header_table.maxsize

            cut = rng.randint(1, max(1, len(block) - 1))
            parts = [block[:cut], block[cut:]]

            for raw, expected in ((False, expected_text),
                                  (True, Decoder().decode(block, raw=True))):
                incremental = Decoder()
                assert incremental.decode_chunks(parts, raw=raw) == expected
                assert list(incremental.header_table.dynamic_entries) == ref_entries
                assert incremental.header_table._current_size == ref_size
                assert incremental.header_table.maxsize == ref_max

            # Byte-at-a-time with final=True on the last byte.
            bytewise = Decoder()
            collected: list = []
            for index, byte in enumerate(block):
                collected.extend(
                    bytewise.decode_incremental(
                        bytes([byte]),
                        final=(index == len(block) - 1),
                    ),
                )
            assert collected == expected_text
            assert list(bytewise.header_table.dynamic_entries) == ref_entries

            # A second block produced by the same encoder must decode on the
            # same incremental decoder exactly as on a one-shot reference.
            second_headers = [
                (rng.choice(names), rng.choice(values))
                for _ in range(rng.randint(1, 6))
            ]
            second_block = encoder.encode(second_headers, huffman=huffman)
            reference = Decoder()
            reference.decode(block)
            expected_second = reference.decode(second_block)

            shared = Decoder()
            shared.decode_chunks(parts)
            cut2 = rng.randint(0, len(second_block))
            got_second = shared.decode_incremental(second_block[:cut2])
            got_second += shared.decode_incremental(
                second_block[cut2:], final=True,
            )
            assert got_second == expected_second
            assert list(shared.header_table.dynamic_entries) == list(
                reference.header_table.dynamic_entries,
            )

    def test_go_hpack_fixture_stories_random_cuts(self):
        story_dir = os.path.join(
            os.path.dirname(__file__), "test_fixtures", "go-hpack",
        )
        rng = random.Random(99)
        cases_checked = 0
        for filename in sorted(os.listdir(story_dir)):
            if not filename.endswith(".json"):
                continue
            with open(os.path.join(story_dir, filename), encoding="utf-8") as f:
                story = json.load(f)
            for case in story.get("cases", []):
                wire = bytes.fromhex(case["wire"])
                if not wire:
                    continue
                reference = Decoder()
                expected = reference.decode(wire)
                ref_entries = list(reference.header_table.dynamic_entries)

                if len(wire) <= 32:
                    chosen = list(_first_compositions(wire, 8))
                else:
                    cut = rng.randint(1, len(wire) - 1)
                    chosen = [[wire[:cut], wire[cut:]]]

                for parts in chosen:
                    decoder = Decoder()
                    assert decoder.decode_chunks(parts) == expected
                    assert list(decoder.header_table.dynamic_entries) == ref_entries
                cases_checked += 1
        assert cases_checked > 100


class TestInternalHelpersAndFacadeBranches:
    """Direct coverage of helper/alias/property branches."""

    def test_peek_integer_validation_and_partial(self):
        assert peek_integer(b"", 7) is None
        assert peek_integer(b"\x82", 7) == (2, 1)
        assert peek_integer(b"\xff\x01", 7) == (128, 2)
        # A saturated prefix with a dangling continuation needs more bytes.
        assert peek_integer(b"\xff\x80", 7) is None
        for bad_prefix in (0, 9):
            with pytest.raises(ValueError):
                peek_integer(b"\x00", bad_prefix)

    def test_peek_integer_overlong_raises_like_decode_integer(self):
        blob = b"\xff" + b"\x80" * 5 + b"\x01"
        with pytest.raises(HPACKDecodingError):
            peek_integer(blob, 7)

    def test_decode_chunks_accepts_a_single_bytes_block(self):
        decoder = Decoder()
        assert decoder.decode_chunks(VECTOR_BLOCK) == EXPECTED_TEXT
        assert decoder.decode_chunks(memoryview(VECTOR_BLOCK), raw=True) == (
            EXPECTED_RAW
        )

    def test_drain_rejects_impossible_consumed_value(self, monkeypatch):
        decoder = Decoder()
        block = _IncrementalBlock(decoder.header_table.snapshot())
        block.buffer = bytearray(b"\x82")

        def fake_parse(_view, _block):
            return None, 0

        monkeypatch.setattr(decoder, "_parse_incremental_field", fake_parse)
        with pytest.raises(HPACKDecodingError):
            decoder._drain_incremental_buffer(block, [], raw=False)

    def test_facade_properties_get_and_set(self):
        stream = IncrementalDecoder()
        assert stream.header_table is stream.decoder.header_table

        stream.max_header_list_size = 1234
        assert stream.max_header_list_size == 1234
        stream.max_allowed_table_size = 2048
        assert stream.max_allowed_table_size == 2048
        stream.header_table_size = 1024
        assert stream.header_table_size == 1024
        assert stream.decoder.header_table.maxsize == 1024

    def test_facade_headers_snapshot_and_explicit_raw(self):
        stream = IncrementalDecoder()
        batch = stream.feed(VECTOR_BLOCK[:2], raw=False)
        assert batch == [(":method", "GET")]
        current = stream.headers
        assert current == [(":method", "GET")]
        current.append(("tampered", "x"))  # the property returns a copy
        assert stream.headers == [(":method", "GET")]

        # Complete the vector block and collect via finish().
        assert stream.feed(VECTOR_BLOCK[2:]) == [("x-test", "long-value")]
        assert stream.finish() == EXPECTED_TEXT
        assert stream.headers == []

        # Explicit raw argument on the alias methods exercises the non-default
        # branch of raw resolution; end() returns the whole accumulated block.
        raw_stream = IncrementalDecoder()
        assert raw_stream.decode(b"\x82", raw=True) == [(b":method", b"GET")]
        assert raw_stream.decode_chunk(b"\x84", raw=True) == [
            (b":path", b"/"),
        ]
        assert raw_stream.end(raw=True) == [
            (b":method", b"GET"),
            (b":path", b"/"),
        ]

    def test_facade_finish_error_clears_accumulated_headers(self):
        stream = IncrementalDecoder()
        stream.feed(b"\x82")  # complete field in block 1
        assert stream.finish() == [(":method", "GET")]  # success clears it

        stream.feed(b"\x82")  # complete field accumulated in block 2
        stream.feed(b"\x40\x01a\x05ab")  # truncated literal tails the block
        with pytest.raises(HPACKDecodingError):
            stream.finish()
        assert stream.headers == []
        # The wrapped decoder rolled the failed block back and is reusable.
        assert stream.decoder.decode(b"\x84") == [(":path", "/")]

    def test_facade_decode_chunks_and_end_alias(self):
        stream = IncrementalDecoder()
        assert stream.decode_chunks([VECTOR_BLOCK[:8], VECTOR_BLOCK[8:]]) == (
            EXPECTED_TEXT
        )
        # feed + end() is the stream-style contract returning the full block.
        other = IncrementalDecoder()
        for byte in LITERAL_AB:
            other.feed(bytes([byte]))
        assert other.end() == [("a", "b")]
