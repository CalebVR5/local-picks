"""Command-line entry point."""

from __future__ import annotations

import argparse
import sys
import time

import ollama

from localpicks.config import Config, ConfigError, load_config
from localpicks.db import SchemaVersionError, connect, init_db
from localpicks.llm import LLMOutputError, ollama_chat, run_smoke_test
from localpicks.scanner import (
    REASON_TOO_SHORT,
    REASON_UNREADABLE,
    ScanError,
    scan_library,
    write_removal_log,
)
from localpicks.groups import GroupFileError
from localpicks.store import SearchError


def _cmd_init_db(config: Config) -> int:
    conn = connect(config.db_path)
    try:
        init_db(conn)
    finally:
        conn.close()
    print(f"Database ready: {config.db_path}")
    return 0


def _print_progress(done: int, total: int) -> None:
    if done % 100 == 0 or done == total:
        print(f"  checked {done}/{total} files", file=sys.stderr)


def _cmd_scan(config: Config) -> int:
    if config.library_path is None:
        raise ScanError("Set paths.library in config.toml first.")
    conn = connect(config.db_path)
    try:
        init_db(conn)
        report = scan_library(conn, config.library_path, progress=_print_progress)
        tracks = conn.execute("SELECT COUNT(*) FROM tracks").fetchone()[0]
    finally:
        conn.close()

    log_path = config.exports_dir / "removed_tracks.csv"
    write_removal_log(report.removals, log_path)
    print(f"Audio files found: {report.files_found}")
    print(
        f"Added {report.added}, changed {report.changed}, moved {report.moved}, "
        f"unchanged {report.unchanged}, deleted {report.deleted}"
    )
    print(
        f"Left out: {report.count_removed(REASON_TOO_SHORT)} under 60 s, "
        f"{report.count_removed(REASON_UNREADABLE)} unreadable ({log_path})"
    )
    print(f"Tracks in the working library: {tracks}")
    return 0


def _cmd_features(config: Config, subset_size: int | None, device: str) -> int:
    if config.library_path is None:
        raise ScanError("Set paths.library in config.toml first.")

    # Imported here because torch and librosa make every other command slow.
    from localpicks.embeddings import ClapEmbedder
    from localpicks.indexing import index_tracks, load_tracks_with_status
    from localpicks.subset import select_subset, write_subset_csv

    conn = connect(config.db_path)
    try:
        init_db(conn)
        tracks = load_tracks_with_status(conn)
        if not tracks:
            raise ScanError("No tracks in the database. Run `localpicks scan` first.")
        if subset_size is not None:
            tracks = select_subset(tracks, subset_size)
            write_subset_csv(tracks, config.exports_dir / f"subset_{subset_size}.csv")

        print(f"Loading CLAP for {len(tracks)} tracks...", file=sys.stderr)
        embedder = ClapEmbedder(device)
        print(f"Running on {embedder.device}", file=sys.stderr)
        started = time.perf_counter()

        def show_progress(done: int, total: int) -> None:
            if done % 10 == 0 or done == total:
                elapsed = time.perf_counter() - started
                left = elapsed / done * (total - done)
                print(
                    f"  {done}/{total} tracks, {elapsed:.0f} s elapsed, ~{left:.0f} s left",
                    file=sys.stderr,
                )

        report = index_tracks(
            conn,
            config.library_path,
            tracks,
            embedder,
            config.cache_dir,
            show_progress,
        )
    finally:
        conn.close()

    seconds = time.perf_counter() - started
    print(
        f"Processed {report.processed}, already done {report.skipped}, "
        f"failed {len(report.failures)} in {seconds:.0f} s"
    )
    for path, reason in report.failures:
        print(f"  failed: {path}: {reason}", file=sys.stderr)
    return 1 if report.failures else 0


def _cmd_build_index(config: Config) -> int:
    from localpicks.search import build_index
    from localpicks.store import CLAP_MODEL_ID

    conn = connect(config.db_path)
    try:
        init_db(conn)
        size = build_index(conn, config.cache_dir, CLAP_MODEL_ID, config.clap_index_path)
    finally:
        conn.close()
    print(f"Indexed {size} tracks: {config.clap_index_path}")
    return 0


def _describe_track(row) -> str:
    label = row["source_label"] or row["soundtrack"] or "unknown source"
    return f"{row['title']} [{label}]"


def _cmd_recommend(
    config: Config, seed_text: str | None, track_id: int | None, count: int
) -> int:
    from localpicks.search import (
        find_seeds,
        get_seed_by_id,
        load_index,
        nearest_tracks,
    )

    conn = connect(config.db_path)
    try:
        init_db(conn)
        index = load_index(config.clap_index_path)
        if track_id is not None:
            seed = get_seed_by_id(conn, track_id)
        else:
            matches = find_seeds(conn, seed_text)
            if not matches:
                print(f'No indexed track matches "{seed_text}".', file=sys.stderr)
                return 1
            if len(matches) > 1:
                print(
                    f'"{seed_text}" matches {len(matches)} tracks. '
                    "Pick one with --track-id:",
                    file=sys.stderr,
                )
                for row in matches[:25]:
                    print(f"  {row['track_id']:>5}  {_describe_track(row)}", file=sys.stderr)
                return 1
            seed = matches[0]

        started = time.perf_counter()
        results = nearest_tracks(conn, index, seed, count)
        milliseconds = (time.perf_counter() - started) * 1000
    finally:
        conn.close()

    print(f"Seed: {_describe_track(seed)} (track {seed['track_id']})")
    for rank, item in enumerate(results, start=1):
        label = item.source_label or item.soundtrack or "unknown source"
        bpm = f"{item.bpm:.0f} BPM" if item.bpm is not None else "BPM n/a"
        print(f"{rank:>3}. {item.similarity:.3f}  {item.title} [{label}]  {bpm}")
    print(f"Searched in {milliseconds:.1f} ms")
    return 0


def _groups_file(config: Config):
    return config.labels_dir / "title_groups.csv"


def _cmd_groups_suggest(config: Config, force: bool) -> int:
    from localpicks.groups import write_review_file

    conn = connect(config.db_path)
    try:
        init_db(conn)
        repeated = write_review_file(conn, _groups_file(config), force)
    finally:
        conn.close()
    print(f"Suggested {repeated} repeated-title groups: {_groups_file(config)}")
    print("Edit the `group` column, then run `localpicks groups-apply`.")
    return 0


def _cmd_groups_apply(config: Config) -> int:
    from localpicks.groups import apply_groups

    conn = connect(config.db_path)
    try:
        init_db(conn)
        groups, tracks = apply_groups(conn, _groups_file(config))
    finally:
        conn.close()
    print(f"Loaded {groups} title groups covering {tracks} tracks.")
    return 0


def _cmd_eval(config: Config) -> int:
    from localpicks import evaluate
    from localpicks.store import CLAP_MODEL_ID

    conn = connect(config.db_path)
    try:
        init_db(conn)
        groups = evaluate.load_groups(conn)
        if not groups:
            raise SearchError("No title groups loaded. Run `localpicks groups-apply`.")
        representations = [
            evaluate.load_clap(conn, config.cache_dir, CLAP_MODEL_ID),
            evaluate.load_mfcc(conn),
        ]
        results = {rep.name: evaluate.same_song_queries(rep, groups) for rep in representations}
        summaries = [evaluate.summarize(name, items) for name, items in results.items()]
        random_score = evaluate.random_recall(
            results["CLAP"], len(representations[0].track_ids)
        )
        difference = evaluate.paired_difference(results["CLAP"], results["MFCC"])
        exports = config.exports_dir
        evaluate.write_summary_csv(summaries, random_score, exports / "same_song_recall.csv")
        evaluate.write_per_track_csv(conn, results, exports / "same_song_recall_per_track.csv")
        evaluate.plot_recall(summaries, random_score, exports / "same_song_recall.png")
    finally:
        conn.close()

    first = summaries[0]
    print(
        f"Same-song recall@10 over {first.queries} tracks in {first.groups} groups, "
        f"searching {len(representations[0].track_ids)} tracks:"
    )
    for row in summaries:
        print(
            f"  {row.name:<6} {row.recall:.3f}  (95% CI {row.recall_low:.3f}-"
            f"{row.recall_high:.3f})  at least one version found: {row.hit_rate:.1%}"
        )
    print(f"  Random {random_score:.3f}")
    mean, low, high = difference
    print(f"CLAP minus MFCC: {mean:+.3f} (95% CI {low:+.3f} to {high:+.3f})")
    print(f"Results in {exports}")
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
    commands.add_parser("scan", help="scan the music library into the database")
    features = commands.add_parser("features", help="compute embeddings and features")
    features.add_argument("--subset", type=int, help="only this many tracks")
    features.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    commands.add_parser("build-index", help="build the vector search index")
    recommend = commands.add_parser("recommend", help="find the nearest tracks")
    target = recommend.add_mutually_exclusive_group(required=True)
    target.add_argument("--seed", help="title of the seed track")
    target.add_argument("--track-id", type=int, help="ID of the seed track")
    recommend.add_argument("--count", type=int, default=10, help="results to return")
    suggest = commands.add_parser("groups-suggest", help="write title groups for review")
    suggest.add_argument("--force", action="store_true", help="overwrite the review file")
    commands.add_parser("groups-apply", help="load reviewed title groups")
    commands.add_parser("eval", help="run the same-song recall evaluation")
    commands.add_parser("smoke-llm", help="check Ollama returns valid JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
        if args.command == "init-db":
            return _cmd_init_db(config)
        if args.command == "scan":
            return _cmd_scan(config)
        if args.command == "features":
            return _cmd_features(config, args.subset, args.device)
        if args.command == "build-index":
            return _cmd_build_index(config)
        if args.command == "recommend":
            return _cmd_recommend(config, args.seed, args.track_id, args.count)
        if args.command == "groups-suggest":
            return _cmd_groups_suggest(config, args.force)
        if args.command == "groups-apply":
            return _cmd_groups_apply(config)
        if args.command == "eval":
            return _cmd_eval(config)
        return _cmd_smoke_llm(config)
    except (ConfigError, SchemaVersionError, ScanError, SearchError, GroupFileError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
