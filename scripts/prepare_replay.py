"""Create an upstream Whisper dispatch directory from a validated native PR3905 plan."""
import argparse
from pathlib import Path
import json
import hashlib
import os


def prepare(directory):
    plan = json.loads((directory / "plan.json").read_text())
    if plan["format"] != "whisper-pr3905-drm-replay/v1" or plan["target"] != "apple,t8103":
        raise ValueError("expected M1 PR3905 replay plan")
    state = plan["dimensions"]["state"]
    if state not in (384, 512, 768) or not (directory / "native-layout.txt").is_file():
        raise ValueError("missing or unsupported native plan")
    for name, info in plan["payloads"].items():
        if name not in ("commands", "bootstrap", "constants", "coefficients-1", "coefficients-8", "positions"):
            raise ValueError("invalid payload name")
        payload = (directory / (name + ".bin")).read_bytes()
        if len(payload) != info["bytes"] or hashlib.sha256(payload).hexdigest() != info["sha256"]:
            raise ValueError(f"invalid {name} payload")
    n = 1500 * state
    if (directory / "positions.bin").stat().st_size != n * 2:
        raise ValueError("invalid position size")
    ports = f"mel 240000\npos {n}\noutput {n}\n"
    path = directory / "ports.txt"
    if path.exists() and path.read_text() != ports:
        raise ValueError("refusing to replace existing ports")
    link = directory / "pos.f16"
    if os.path.lexists(link):
        if not link.samefile(directory / "positions.bin"):
            raise ValueError("conflicting position file")
    else:
        link.symlink_to("positions.bin")
    if not path.exists():
        with path.open("x") as f:
            f.write(ports)
    print(plan["model"], plan["td_count"], "tasks, dispatch directory:", directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    prepare(parser.parse_args().directory)
