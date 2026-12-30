#!/usr/bin/env python

from pytest import raises
from msgpack import packb, unpackb, Unpacker, ExtType, FormatError, StackError, OutOfData

import datetime
import sys


class DummyException(Exception):
    pass


def test_raise_on_find_unsupported_value():
    with raises(TypeError):
        packb(datetime.datetime.now())


def test_raise_from_object_hook():
    def hook(obj):
        raise DummyException

    raises(DummyException, unpackb, packb({}), object_hook=hook)
    raises(DummyException, unpackb, packb({"fizz": "buzz"}), object_hook=hook)
    raises(DummyException, unpackb, packb({"fizz": "buzz"}), object_pairs_hook=hook)
    raises(DummyException, unpackb, packb({"fizz": {"buzz": "spam"}}), object_hook=hook)
    raises(
        DummyException,
        unpackb,
        packb({"fizz": {"buzz": "spam"}}),
        object_pairs_hook=hook,
    )

    up = Unpacker(object_hook=hook)

    def up_unpack(x):
        up.feed(x)
        return up.unpack()

    raises(DummyException, up_unpack, packb({}))
    raises(DummyException, up_unpack, packb({"fizz": "buzz"}))
    raises(DummyException, up_unpack, packb({"fizz": "buzz"}))
    raises(DummyException, up_unpack, packb({"fizz": {"buzz": "spam"}}))
    raises(
        DummyException,
        up_unpack,
        packb({"fizz": {"buzz": "spam"}}),
    )


def test_invalidvalue():
    incomplete = b"\xd9\x97#DL_"  # raw8 - length=0x97
    with raises(ValueError):
        unpackb(incomplete)

    with raises(OutOfData):
        unpacker = Unpacker()
        unpacker.feed(incomplete)
        unpacker.unpack()

    with raises(FormatError):
        unpackb(b"\xc1")  # (undefined tag)

    with raises(FormatError):
        unpackb(b"\x91\xc1")  # fixarray(len=1) [ (undefined tag) ]

    with raises(StackError):
        unpackb(b"\x91" * 3000)  # nested fixarray(len=1)


def test_strict_map_key():
    valid = {"unicode": 1, b"bytes": 2}
    packed = packb(valid, use_bin_type=True)
    assert valid == unpackb(packed, raw=False, strict_map_key=True)

    invalid = {42: 1}
    packed = packb(invalid, use_bin_type=True)
    with raises(ValueError):
        unpackb(packed, raw=False, strict_map_key=True)


def test_unpacker_should_not_crash_after_exception():
    up = Unpacker()  # default: strict_map_key=True
    up.feed(b"\x83\x73\xc4\x00")  # fixmap(3): int key (rejected) + empty bin8
    try:
        up.unpack()  # ValueError: int is not allowed for map key ...
    except Exception:
        pass
    up.skip()  # SIGSEGV (resumes from a corrupt parser context)


def test_unpacker_map_key_refcnt_after_exception():
    # The map key is released by the _map_item callback, so the parser context
    # must not hold on to it: clearing a corrupt context would release it twice.
    key = object()

    def ext_hook(code, data):
        return key

    def object_hook(obj):
        raise DummyException

    up = Unpacker(strict_map_key=False, ext_hook=ext_hook, object_hook=object_hook)
    up.feed(packb({ExtType(42, b"k"): "value"}))
    basecnt = sys.getrefcount(key)
    raised = False
    try:
        up.unpack()  # object_hook raises once the last pair was stored
    except DummyException:
        raised = True
    assert raised
    # a stale map_key in the parser context releases the key a second time,
    # freeing it while the map still refers to it
    assert sys.getrefcount(key) == basecnt


def test_unpacker_state_cleared_after_format_error():
    up = Unpacker()
    # fixmap(1) with a valid key, then an undefined tag where the value belongs
    up.feed(b"\x81\xa1k\xc1\xc0\xc0")
    with raises(FormatError):
        up.unpack()
    up.read_bytes(1)  # drop the offending byte
    # the abandoned map must not be resumed by the next object
    assert up.unpack() is None
