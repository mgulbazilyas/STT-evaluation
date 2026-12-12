# STT evaluation

Compares Whisper **large-v3-turbo** and **small** for short engineering notes in English and German:

- in a Python **backend** on the CPU (faster-whisper, int8), with 1, 2, 4 and 8 threads
- in the **browser**, with a GPU (WebGPU) and without one (WASM)
- as **live text** while someone is speaking
- with and without a **glossary** (`samples/glossary_words.txt`)

It reports word errors, technical terms found, time, CPU, GPU and RAM.

## Run it on Windows

Open PowerShell and run:

```powershell
[Net.ServicePointManager]::SecurityProtocol = 'Tls12'; iwr https://raw.githubusercontent.com/mgulbazilyas/STT-evaluation/main/run-windows.ps1 -UseBasicParsing -OutFile run-windows.ps1; powershell -ExecutionPolicy Bypass -File .\run-windows.ps1
```

The script installs Git, Node.js and Python into `C:\stt-benchmark`, clones this repository there and runs everything.
Add `-Quick` at the end for a short test run. It can be run again at any time; finished downloads are reused.

Outside that folder it only adds the Visual C++ runtime, if it is missing (this needs admin rights), and uv's small settings file.

Docker is not used on purpose: it would run the test inside a virtual machine, which changes the CPU and RAM figures and hides the GPU from the browser. Many rented Windows servers cannot run it at all.

## Run it on macOS or Linux

Needs Node.js 22+ and [uv](https://docs.astral.sh/uv/).

```bash
cd web && npm ci && node scripts/prepare-assets.mjs && npx vite build && cd .. && uv run bench.py
```

## Your own recordings

Without extra files, the test uses the synthetic voices in `samples/`. To use your own, fill `private/`, which Git ignores:

```
private/audio/DE-1.wav          16 kHz, mono, 16-bit; the name starts with DE or EN
private/notes/DE-1.txt          what is said
private/ground_truth.json       {"DE-1": [{"label": "KUKA", "kind": "name", "any": ["\\bkuka\\b"]}]}
private/glossary_words.txt      optional
```

On Windows, put these files in `C:\stt-benchmark\private-samples.zip` and the script unpacks them. All processing stays on the machine.

## Results

- `results/REPORT.md`: numbers only, safe to share
- `results/raw.json`: includes transcripts, keep it private
