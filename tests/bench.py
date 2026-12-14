#!/usr/bin/env python3
"""Linux CPU measurements. No phone or NPU throughput is inferred from these."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def parse_kib(path):
    data = {}
    try:
        for s in path.read_text().splitlines():
            if s.endswith(" kB"):
                name, value, unit = s.split()
                data[name[:-1]] = int(value)
    except (FileNotFoundError, ProcessLookupError):
        pass
    return data


def bench(args):
    env = dict(os.environ)
    env.setdefault("FOLDLIGHT_LLAMA_LIBS", str(Path("build/test/llama-b13267").resolve()))
    env.update(FOLDLIGHT_CAP=str(args.tokens),
               FOLDLIGHT_PROFILE=str(["full", "less", "fast"].index(args.profile)))
    folder = Path("build/bench")
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / (args.label+".log")
    output = folder / (args.label+".txt")
    samples = folder / (args.label+".tsv")
    start = time.monotonic()
    peaks = {}
    with output.open("wb") as answer, log.open("wb") as err, samples.open("w") as data:
        proc = subprocess.Popen([args.exe, args.model, "cpu", "large", args.prompt],
                                env=env, stdout=answer, stderr=err)
        data.write("elapsed_s\tVmRSS_KiB\tRssAnon_KiB\tRssFile_KiB\tRssShmem_KiB\tanswer_bytes\n")
        while proc.poll() is None:
            info = parse_kib(Path("/proc") / str(proc.pid) / "status")
            for k in ("VmHWM","VmRSS","RssAnon","RssFile","RssShmem"):
                peaks[k] = max(peaks.get(k,0), info.get(k,0))
            print(round(time.monotonic()-start, 2), *(info.get(k, 0)
                  for k in ("VmRSS","RssAnon","RssFile","RssShmem")), output.stat().st_size,
                  sep="\t", file=data, flush=True)
            try:
                proc.wait(timeout=0.1)
            except subprocess.TimeoutExpired:
                pass
    lines = [line for line in log.read_text(errors="replace").splitlines() if line.startswith("EVENT ")]
    text = output.read_bytes()
    result = dict(label=args.label, profile=args.profile, returncode=proc.returncode,
                  elapsed_s=round(time.monotonic()-start,2), peak_MiB={k:round(v/1024,1) for k,v in peaks.items()},
                  completion=lines[-1] if lines else None, output_sha256=hashlib.sha256(text).hexdigest())
    print(json.dumps(result,indent=2))
    print(text.decode(errors="replace"))
    (folder/(args.label+".json")).write_text(json.dumps(result, indent=2)+"\n")
    if proc.returncode or not lines or not lines[-1].startswith("EVENT 4 ") or not text:
        raise SystemExit("Generation failed. Check " + str(log))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--exe",default="build/test/engine")
    parser.add_argument("--model",default=os.environ.get("FOLDLIGHT_QWEN4"))
    parser.add_argument("--profile", choices=["full","less","fast"], default="full")
    parser.add_argument("--tokens",default=128,type=int)
    parser.add_argument("--prompt",default="Explain how a rainbow forms after rain. Use at least one hundred words and no headings.")
    options = parser.parse_args()
    if Path(options.label).name != options.label or options.label in ("", ".", ".."):
        parser.error("Choose a short file name as the label")
    if not options.model or not Path(options.model).is_file():
        parser.error("Pass --model with the path to the first verified Qwen4 shard")
    bench(options)
