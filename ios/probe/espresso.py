"""Translate a compiled Core ML neural network to the legacy compiler input.

Private API signatures and mode values documented by Koan-Sin Tan:
https://github.com/freedomtan/coreml_to_ane_hwx
"""
import ctypes as c
import os
import sys

lib = c.CDLL("/System/Library/PrivateFrameworks/Espresso.framework/Espresso")
ptr = c.c_void_p
u64 = c.c_uint64


def call(name, types, *args, create=False):
    fn = getattr(lib, "espresso_" + name)
    fn.argtypes = types
    fn.restype = ptr if create else c.c_int
    result = fn(*args)
    if (create and not result) or (not create and result):
        raise RuntimeError(f"espresso_{name}: {result}")
    return result


ctx = call("create_context", [u64, u64], 0x2718, 0xffffffff, create=True)
try:
    plan = call("create_plan", [ptr, u64], ctx, 0, create=True)
    try:
        network = (u64 * 2)()
        call("plan_add_network", [ptr, c.c_char_p, u64, c.POINTER(u64)],
             plan, os.fsencode(sys.argv[1]), 0x10010, network)
        call("plan_build", [ptr], plan)
        folder = c.c_char_p(os.fsencode(sys.argv[2]) + b"/")
        call("dump_ir", [ptr, c.POINTER(c.c_char_p)], plan, c.byref(folder))
    finally:
        call("plan_destroy", [ptr], plan)
finally:
    call("context_destroy", [ptr], ctx)
