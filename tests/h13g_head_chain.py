"""Offline: check every register write and dependency in the three-tile head."""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from h13g_decode import decode

tasks = list(decode(subprocess.check_output([sys.argv[1], "chain"])))
assert len(tasks) == 69
query_base, output_base = "0x13808", "0x17804"
for i, task in enumerate(tasks):
    tile, local = divmod(i, 23)
    header = task["header"]
    identity = header[0]["fields"]
    assert identity["tid"] == i and identity["eon"] == (i == 68)
    assert task["offset"] % 256 == 0
    linked = i + 1 < len(tasks)
    assert header[7]["raw"] == (tasks[i + 1]["offset"] if linked else 0)
    bindings = header[8]["fields"]
    assert bindings["te"] == linked and bindings["temp"] == 0, i
    if len(header) == 11:
        assert header[10]["raw"] == tile * 23 + (3 if local == 22 else 2)
    expected = {k: v["raw"] for k, v in tasks[local]["registers"].items()}
    if local == 4:
        expected[query_base] = tile * 65536
    if local == 22:
        expected[output_base] = tile * 65536
    assert {k: v["raw"] for k, v in task["registers"].items()} == expected
