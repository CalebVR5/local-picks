"""Command-line entry point."""

from __future__ import annotations

import argparse
import sys

import ollama

from localpicks.config import Config, ConfigError, load_config
from localpicks.db import SchemaVersionError, connect, init_db
from localpicks.llm import LLMOutputError, ollama_chat, run_smoke_test


def _cmd_init_db(config: Config) -> int:
    conn = connect(config.db_path)
    try:
        init_db(conn)
    finally:
        conn.close()
    print(f"Database ready: {config.db_path}")
    return 0


def _cmd_smoke_llm(config: Config) -> int:
    print(f"Asking {config.llm_model} for JSON. The first load can take a minute.")
    try:
        report = run_smoke_test(ollama_chat(config.llm_model, config.llm_host))
    except (ollama.ResponseError, ConnectionError, LLMOutputError) as exc:
        print(f"LLM smoke test failed: {exc}", file=sys.stderr)
        return 1
    print(report.result.model_dump_json(indent=2))
    print(f"Valid JSON on attempt {report.attempts} in {report.seconds:.1f} s")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="localpicks")
    parser.add_argument("--config", help="path to a config TOML file")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init-db", help="create the SQLite database")
    commands.add_parser("smoke-llm", help="check Ollama returns valid JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    handlers = {"init-db": _cmd_init_db, "smoke-llm": _cmd_smoke_llm}
    try:
        return handlers[args.command](load_config(args.config))
    except (ConfigError, SchemaVersionError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
