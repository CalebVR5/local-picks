# LocalPicks

Recommends songs only from the music files you already own, using pretrained
audio models and a locally hosted LLM. CSC 565 final project.

Audio files stay on the local drive and are never committed.

## Setup

Requires macOS, [uv](https://docs.astral.sh/uv/), `ffmpeg` and
[Ollama](https://ollama.com).

```bash
uv sync
cp config.example.toml config.toml   # then set paths.library
ollama pull qwen2.5:7b
uv run localpicks init-db
uv run localpicks smoke-llm
```

## Tests

```bash
uv run pytest
```
