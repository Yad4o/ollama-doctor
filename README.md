# ollama-doctor

A single-command diagnostic tool for [Ollama](https://ollama.com) installations. It checks your server, disk, models, GPU, and Modelfiles, then tells you what's broken and how to fix it.

```
$ ollama-doctor
ollama-doctor v1.0.0 — checking your Ollama setup

  ✓ Server        ollama 0.17.1 responding on http://localhost:11434 (3 ms)
  ✓ Models        21 models, 14.2 GB on disk
  ✗ Disk          /var 94% full — models may fail to pull
                  → run: ollama rm <old-model> to free space
  ✓ GPU           NVIDIA RTX 3060 (12 GB VRAM), driver 580.98
  ✗ Modelfiles    qwen3.5-0.8b.Modelfile references missing file
                  → /home/om/Documents/Ollama-Models/qwen3.5-0.8b-Q4_K_M.gguf not found

3 checks failed, 3 passed — 0 warnings
```

## Why

Ollama setups break in boring, repetitive ways: the server isn't running, a Modelfile points at a deleted GGUF, the disk fills up mid-pull, a model's quantization doesn't match the RAM. `ollama-doctor` runs every one of those checks in one pass and prints actionable fixes.

## Install

```bash
pipx install ollama-doctor
# or
pip install ollama-doctor
```

No dependencies outside the Python standard library — it works on a bare install.

## Usage

```bash
ollama-doctor                 # full check
ollama-doctor --json          # machine-readable output
ollama-doctor --check gpu     # run a single check
ollama-doctor --check disk,modelfiles
ollama-doctor --quiet         # exit code only (for CI / scripts)
```

Exit codes: `0` all good, `1` failures found, `2` bad arguments.

## Checks

| Check | What it verifies |
|---|---|
| `server` | Ollama is running and responding; reports version and latency |
| `disk` | Free space on the partition holding model blobs; warns under 5 GB, fails under 1 GB |
| `models` | Enumerates installed models, sizes, and total footprint |
| `gpu` | Detects NVIDIA (via `nvidia-smi`), AMD, or Apple Silicon; reports VRAM |
| `modelfiles` | Scans a directory (default `~/Documents/Ollama-Models`, override with `--models-dir`) for `FROM` lines pointing at missing files |
| `memory` | Estimates whether the largest installed model fits in available RAM + VRAM |

## Development

```bash
git clone https://github.com/Yad4o/ollama-doctor
cd ollama-doctor
python -m pytest          # tests run fully offline with a fake server
```

## License

MIT