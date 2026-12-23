#!/usr/bin/env python3
"""Browser UI for SoftAccelNPU.

Runs the differential tests, the verified benchmark (npu_lab) and the
multiplication-free trainer (mf_train) on this machine and shows the results
in a browser. Python standard library only, no installs, no downloads.
Listens on 127.0.0.1, so only this computer can reach it.

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build -j --config Release
    python tools/npu_ui/server.py          # then open http://127.0.0.1:8765
"""

import argparse
import json
import platform
import re
import subprocess
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RESULTS = ROOT / "docs" / "results"
GROUPS = {"all", "fp32", "int8", "int4", "strassen", "sparse", "tune", "decode", "combo", "young", "ternary", "lut"}
# Training data sets: files written by tools/multfree/export_dataset.py, hidden layer sizes,
# extra mf_train arguments (the MNIST settings were chosen on a validation split, round 6).
DATASETS = {
    "digits": ("build/data/digits", "128,128", []),
    "digits32": ("build/data/digits32", "512,512", []),
    "mnist": ("build/data/mnist", "256,256", ["--halve-every", "3", "--set", "mean_shift=4", "--set", "ubits=9"]),
}
MAKE_DATA = {
    "digits": "python tools/multfree/export_dataset.py --out build/data  (needs numpy and scikit-learn)",
    "digits32": "python tools/multfree/export_dataset.py --out build/data --upscale 4  (needs numpy and scikit-learn)",
    "mnist": "python tools/multfree/export_dataset.py --out build/data --mnist path/to/mnist.npz"
             "  (the 11 MB MNIST file is not downloaded for you)",
}
RUN_LOCK = threading.Lock()  # one benchmark at a time, or runs disturb each other's timings


def find_binary(name):
    exe = name + (".exe" if platform.system() == "Windows" else "")
    for sub in ("build/bin", "build/bin/Release", "build/Release/bin", "build-release/bin"):
        p = ROOT / sub / exe
        if p.is_file():
            return p
    return None


def run_tests():
    binary = find_binary("test_kernels")
    if not binary:
        return {"error": "test_kernels not found. Build first: cmake --build build -j --config Release"}
    proc = subprocess.run([str(binary), "-v"], capture_output=True, text=True, timeout=600)
    checks = []
    for line in proc.stdout.splitlines():
        m = re.match(r"(PASS|FAIL): (.*)", line)
        if m:
            checks.append({"ok": m.group(1) == "PASS", "name": m.group(2).strip()})
    summary = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
    return {"exit_code": proc.returncode, "summary": summary, "checks": checks, "binary": str(binary)}


def run_lab(group, size, runs):
    binary = find_binary("npu_lab")
    if not binary:
        return {"error": "npu_lab not found. Build first: cmake --build build -j --config Release"}
    args = [str(binary), "--json", "--group", group, "--size", str(size), "--runs", str(runs)]
    proc = subprocess.run(args, capture_output=True, text=True, timeout=1800)
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"error": "npu_lab output was not JSON", "stdout": proc.stdout[-2000:], "stderr": proc.stderr[-2000:]}
    data["exit_code"] = proc.returncode
    data["command"] = " ".join(Path(a).name if i == 0 else a for i, a in enumerate(args))
    return data


def run_train(dataset, epochs, seeds):
    binary = find_binary("mf_train")
    if not binary:
        return {"error": "mf_train not found. Build first: cmake --build build -j --config Release"}
    prefix, hidden, extra = DATASETS[dataset]
    train, test = ROOT / (prefix + "_train.bin"), ROOT / (prefix + "_test.bin")
    if not train.is_file() or not test.is_file():
        return {"error": f"{dataset} data not found. Create it with: {MAKE_DATA[dataset]}"}
    args = [str(binary), "--json", "--train", str(train), "--test", str(test), "--hidden", hidden,
            "--epochs", str(epochs), "--seeds", str(seeds)] + extra
    proc = subprocess.run(args, capture_output=True, text=True, timeout=4 * 3600)
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"error": "mf_train output was not JSON", "stdout": proc.stdout[-2000:], "stderr": proc.stderr[-2000:]}
    data["exit_code"] = proc.returncode
    data["dataset"] = dataset
    data["command"] = " ".join(Path(a).name if i == 0 or a.endswith(".bin") else a for i, a in enumerate(args))
    return data


def saved_results():
    out = []
    for p in sorted(RESULTS.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            d["file"] = p.name
            out.append(d)
        except (OSError, json.JSONDecodeError):
            continue
    return out


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):
        sys.stderr.write("[npu_ui] " + fmt % args + "\n")

    def do_GET(self):
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif url.path == "/api/info":
            self._send(200, {
                "platform": platform.platform(),
                "processor": platform.processor(),
                "python": platform.python_version(),
                "test_kernels": str(find_binary("test_kernels") or ""),
                "npu_lab": str(find_binary("npu_lab") or ""),
                "mf_train": str(find_binary("mf_train") or ""),
                "datasets": {k: (ROOT / (v[0] + "_train.bin")).is_file() for k, v in DATASETS.items()},
            })
        elif url.path == "/api/saved":
            self._send(200, saved_results())
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        url = urlparse(self.path)
        q = parse_qs(url.query)
        if url.path == "/api/tests":
            with RUN_LOCK:
                self._send(200, run_tests())
        elif url.path == "/api/lab":
            group = q.get("group", ["all"])[0]
            if group not in GROUPS:
                self._send(400, {"error": "unknown group"})
                return
            try:
                size = min(4096, max(64, int(q.get("size", ["1024"])[0])))
                runs = min(50, max(1, int(q.get("runs", ["5"])[0])))
            except ValueError:
                self._send(400, {"error": "size and runs must be integers"})
                return
            with RUN_LOCK:
                result = run_lab(group, size, runs)
            if q.get("save", ["0"])[0] == "1" and "results" in result:
                RESULTS.mkdir(parents=True, exist_ok=True)
                name = re.sub(r"[^A-Za-z0-9]+", "-", result.get("cpu", "cpu")).strip("-")[:40]
                stamp = result.get("date", "").replace(":", "").replace("-", "")
                (RESULTS / f"{name}-{stamp}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
                result["saved_as"] = f"{name}-{stamp}.json"
            self._send(200, result)
        elif url.path == "/api/train":
            dataset = q.get("dataset", ["digits"])[0]
            if dataset not in DATASETS:
                self._send(400, {"error": "unknown dataset"})
                return
            try:
                epochs = min(100, max(1, int(q.get("epochs", ["20"])[0])))
                seeds = min(5, max(1, int(q.get("seeds", ["1"])[0])))
            except ValueError:
                self._send(400, {"error": "epochs and seeds must be integers"})
                return
            with RUN_LOCK:
                self._send(200, run_train(dataset, epochs, seeds))
        else:
            self._send(404, {"error": "not found"})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"SoftAccelNPU UI at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
