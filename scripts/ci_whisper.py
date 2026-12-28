"""Run stock whisper.cpp with and without the tested llama.cpp FreeANE plugin."""
import hashlib
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile

SOURCE = Path(".ci/whisper.cpp").resolve()
RESULTS = Path(".ci/results").resolve()
PLUGIN = Path(".ci/dl/bin/libggml-freeane.so").resolve()
REV = "5359861c739e955e79d9a303bcbc70fb988958b1"
SHA256 = "a03779c86df3323075f5e796cb2ce5029f00ec8869eee3fdfb897afe36c6d002"
WORDS = ("and so my fellow americans ask not what your country can do for you "
         "ask what you can do for your country")


def model():
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    hub = Path(os.environ.get("HF_HUB_CACHE", home / "hub"))
    path = hub / "models--ggerganov--whisper.cpp" / "snapshots" / REV / "ggml-base.en.bin"
    if not path.is_file():
        hub.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(hub).free < 512 * 1024**2:
            raise RuntimeError("Insufficient space for Whisper base.en")
        subprocess.run(["hf", "download", "ggerganov/whisper.cpp", path.name,
                        "--revision", REV], check=True, timeout=300)
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != SHA256:
        raise RuntimeError("Whisper base.en checksum mismatch")
    return path


def validate(mode, text, log):
    if " ".join(re.findall(r"\w+", text.lower())) != WORDS:
        raise RuntimeError(f"Unexpected {mode} transcript: {text}")
    if mode == "cpu":
        if "FreeANE" in log:
            raise RuntimeError("CPU control loaded FreeANE")
    else:
        if f"loaded FreeANE backend from {PLUGIN}" not in log:
            raise RuntimeError("Expected FreeANE plugin was not loaded")
        if not re.search(r"FreeANE: [1-9]\d* device submissions", log):
            raise RuntimeError("Whisper did not submit work to the ANE")
    times = []
    for stage in ("encode", "total"):
        found = re.findall(rf"whisper_print_timings:\s+{stage} time =\s+(\d+\.\d+) ms", log)
        if len(found) != 1 or float(found[0]) <= 0:
            raise RuntimeError(f"Invalid {mode} {stage} timing")
        times.append(float(found[0]))
    batch = re.search(r"whisper_print_timings:\s+batchd time =\s+(\d+\.\d+) ms", log)
    return (*times, batch[1] if batch else "—")


def benchmark(work, weights):
    build = work / "build"
    with (RESULTS / "whisper-build.log").open("w") as out:
        for cmd in (["cmake", "-S", SOURCE, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
                     "-DGGML_BACKEND_DL=ON", "-DBUILD_SHARED_LIBS=ON", "-DGGML_NATIVE=ON",
                     "-DGGML_METAL=OFF", "-DGGML_BLAS=OFF", "-DWHISPER_BUILD_SERVER=OFF"],
                    ["cmake", "--build", build, "--target", "whisper-cli", "ggml-cpu", "-j4"]):
            subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, check=True, timeout=600)
    env = os.environ.copy()
    for key in ("GGML_BACKEND_PATH", "LD_PRELOAD", "DYLD_INSERT_LIBRARIES", "FREEANE_FORCE_MATMUL"):
        env.pop(key, None)
    pin = ["taskset", "-c", "4-7"] if platform.system() == "Linux" else []
    rows = {}
    for mode in ("cpu", "ane"):
        if mode == "ane":
            env["GGML_BACKEND_PATH"] = str(PLUGIN)
        log = RESULTS / f"whisper-{mode}.log"
        with log.open("w") as out:
            subprocess.run([*pin, build / "bin/whisper-cli", "-t", "4", "-m", weights,
                            "-f", SOURCE / "samples/jfk.wav", "-otxt", "-of", work / mode],
                           cwd=build / "bin", env=env, stdout=out, stderr=subprocess.STDOUT,
                           check=True, timeout=120)
        text = (work / f"{mode}.txt").read_text()
        (RESULTS / f"whisper-{mode}-text.log").write_text(text)
        rows[mode] = validate(mode, text, log.read_text())
    return rows


def main():
    head = subprocess.check_output(["git", "-C", SOURCE, "rev-parse", "HEAD"], text=True).strip()
    adapter = (RESULTS / "llama-revision.log").read_text().splitlines()[0]
    if os.getenv("GITHUB_ACTIONS") == "true":
        if head != os.environ["WHISPER_COMMIT"] or adapter != os.environ["LLAMA_COMMIT"]:
            raise RuntimeError("Unapproved Whisper or llama.cpp revision")
    if not PLUGIN.is_file():
        raise RuntimeError(f"Missing llama.cpp plugin: {PLUGIN}")
    print(f"Testing whisper.cpp {head} with llama.cpp plugin {adapter}", flush=True)
    with tempfile.TemporaryDirectory(dir=RESULTS.parent) as work:
        rows = benchmark(Path(work), model())
    lines = ["", "### Whisper base.en · jfk.wav (11 s)", "",
             f"whisper.cpp `{head}` · llama.cpp plugin `{adapter}`", "",
             "| Backend | Encode (ms) | Batched decode (ms) | Total (ms) | Speed vs CPU |",
             "|:---|---:|---:|---:|---:|"]
    for mode, (encode, total, batch) in sorted(rows.items(), key=lambda item: item[1][1]):
        label = "CPU" if mode == "cpu" else "CPU + FreeANE"
        lines.append(f"| {label} | {encode:.2f} | {batch} | {total:.2f} | {rows['cpu'][1]/total:.2f}× |")
    lines += ["", "Both transcripts match the reference words. ANE submissions verified.",
              "One run each with four threads. Timings are informational.", ""]
    report = "\n".join(lines)
    print(report)
    with open(os.getenv("GITHUB_STEP_SUMMARY", os.devnull), "a") as summary:
        print(report, file=summary)


if __name__ == "__main__":
    main()
