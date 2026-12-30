#!/usr/bin/env python

from pytest import raises, mark
from msgpack import packb, unpackb, Unpacker, ExtType, FormatError, StackError, OutOfData
from msgpack import fallback

import datetime
import sys


class DummyException(Exception):
    pass


# Guards that only the C extension's resumable parser context needs.
c_extension_only = mark.skipif(
    Unpacker is fallback.Unpacker, reason="C extension Unpacker parser-state guard"
)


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


def test_strict_map_key_rejection_releases_key_and_value():
    # A key rejected by strict_map_key must not leak the decoded value (nor
    # the key) on every failed parse, for unpackb() and the streaming Unpacker.
    key = object()
    value = object()

    def ext_hook(code, data):
        return key if code == 1 else value

    packed = packb({ExtType(1, b"k"): ExtType(2, b"v")})
    keycnt = sys.getrefcount(key)
    valuecnt = sys.getrefcount(value)
    for _ in range(3):
        raised = 0
        try:
            unpackb(packed, ext_hook=ext_hook)  # default: strict_map_key=True
        except ValueError:
            raised += 1
        up = Unpacker(ext_hook=ext_hook)
        up.feed(packed)
        try:
            up.unpack()
        except ValueError:
            raised += 1
        assert raised == 2
    del up
    assert sys.getrefcount(key) == keycnt
    assert sys.getrefcount(value) == valuecnt


def test_unhashable_map_key_releases_key_and_value():
    class Unhashable:
        __hash__ = None

    key = Unhashable()
    value = object()

    def ext_hook(code, data):
        return key if code == 1 else value

    packed = packb({ExtType(1, b"k"): ExtType(2, b"v")})
    keycnt = sys.getrefcount(key)
    valuecnt = sys.getrefcount(value)
    for _ in range(3):
        raised = 0
        try:
            unpackb(packed, ext_hook=ext_hook, strict_map_key=False)
        except TypeError:
            raised += 1
        up = Unpacker(ext_hook=ext_hook, strict_map_key=False)
        up.feed(packed)
        try:
            up.unpack()
        except TypeError:
            raised += 1
        assert raised == 2
    del up
    assert sys.getrefcount(key) == keycnt
    assert sys.getrefcount(value) == valuecnt


def test_hook_failure_releases_empty_container():
    seen = []

    def hook(obj):
        seen.append(obj)
        raise DummyException

    for packed, kwargs in (
        (b"\x90", {"list_hook": hook}),  # []
        (b"\x80", {"object_hook": hook}),  # {}
        (b"\x80", {"object_pairs_hook": hook}),  # {}
    ):
        raised = 0
        try:
            unpackb(packed, **kwargs)
        except DummyException:
            raised += 1
        up = Unpacker(**kwargs)
        up.feed(packed)
        try:
            up.unpack()
        except DummyException:
            raised += 1
        assert raised == 2
    del up

    control = [[]]
    assert len(seen) == 6
    for i in range(len(seen)):
        # only `seen` may still refer to the container handed to the hook
        assert sys.getrefcount(seen[i]) == sys.getrefcount(control[0])


def test_unpacker_skip_does_not_release_stale_stack_objects():
    up = Unpacker()
    up.feed(packb([[1]]))
    res = up.unpack()
    inner = res[0]
    basecnt = sys.getrefcount(inner)
    # skip() reuses the stack slots the nested arrays above were built in;
    # failing there must not release objects that now belong to the caller.
    up.feed(b"\x91\x91\xc1")
    with raises(FormatError):
        up.skip()
    assert sys.getrefcount(inner) == basecnt
    assert res == [[1]]


@c_extension_only
def test_unpacker_cannot_switch_methods_while_incomplete():
    up = Unpacker()
    up.feed(b"\x91\x91")  # [[ ...
    with raises(OutOfData):
        up.unpack()
    up.feed(b"\x01")
    with raises(ValueError):
        up.skip()
    with raises(ValueError):
        up.read_array_header()
    with raises(ValueError):
        up.read_bytes(1)
    # resuming with the same method still works
    assert up.unpack() == [[1]]

    up = Unpacker()
    up.feed(b"\x91\x91")
    with raises(OutOfData):
        up.skip()
    up.feed(b"\x01")
    with raises(ValueError):
        up.unpack()
    with raises(ValueError):
        next(up)
    assert up.skip() is None

    # Once an object is complete, any method may be used again.
    up.feed(b"\x92\x01\x02")
    assert up.read_array_header() == 2
    assert up.read_bytes(1) == b"\x01"
    assert up.unpack() == 2


@c_extension_only
def test_unpacker_rejects_reentrant_calls_from_hooks():
    def make(action):
        def hook(obj):
            action(up)
            return obj

        up = Unpacker(object_hook=hook)
        up.feed(packb([{}, 1]))
        return up

    for action, msg in (
        (lambda up: up.unpack(), "recursively"),
        (lambda up: up.skip(), "recursively"),
        (lambda up: next(up), "recursively"),
        (lambda up: up.read_bytes(1), "read_bytes"),
        (lambda up: up.__init__(), "__init__"),
    ):
        up = make(action)
        with raises(RuntimeError, match=msg):
            up.unpack()
        # the failed array was dropped; the Unpacker is usable again
        assert up.read_bytes(1) == b"\x80"  # the map whose hook failed
        assert up.unpack() == 1
