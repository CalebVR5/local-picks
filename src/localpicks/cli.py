"""Command-line entry point."""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter

import numpy as np

import ollama

from localpicks.config import Config, ConfigError, load_config
from localpicks.db import SchemaVersionError, connect, init_db
from localpicks.llm import LLMOutputError, ollama_chat, run_smoke_test
from localpicks.scanner import (
    REASON_REVIEWED,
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
        from localpicks.duplicate_review import removed_paths

        excluded = removed_paths(config.labels_dir / "duplicate_review.csv")
        report = scan_library(conn, config.library_path, progress=_print_progress,
                              excluded=excluded)  # fmt: skip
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
        f"{report.count_removed(REASON_UNREADABLE)} unreadable, "
        f"{report.count_removed(REASON_REVIEWED)} removed in review ({log_path})"
    )
    print(f"Tracks in the working library: {tracks}")
    return 0


def _cmd_features(
    config: Config, subset_size: int | None, device: str, model: str
) -> int:
    if config.library_path is None:
        raise ScanError("Set paths.library in config.toml first.")

    # Imported here because torch and librosa make every other command slow.
    from localpicks.embeddings import ClapEmbedder, MertEmbedder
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

        print(f"Loading {model.upper()} for {len(tracks)} tracks...", file=sys.stderr)
        embedder = (ClapEmbedder if model == "clap" else MertEmbedder)(device)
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
    config: Config, seed_text: str | None, track_id: int | None, count: int,
    audio_only: bool = False, log: bool = True,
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

        if not audio_only:
            return _hybrid_recommend(config, conn, seed, count, log)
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


def _hybrid_recommend(config: Config, conn, seed, count: int, log: bool) -> int:
    from localpicks.feedback import load_ratings, log_request
    from localpicks.hybrid import HybridIndex
    from localpicks.library import load_library
    from localpicks.preference import fit_preferences

    started = time.perf_counter()
    library = load_library(conn, config.cache_dir)
    index = HybridIndex(library)
    model = fit_preferences(index, load_ratings(conn))
    load_ms = (time.perf_counter() - started) * 1000
    rec = index.recommend(seed["track_id"], count=count, preferences=model)
    request_id = log_request(conn, rec) if log else None

    learned = f", weights refit on {rec.ratings_used} ratings" if rec.ratings_used else ""
    print(f"Seed: {_describe_track(seed)} (track {seed['track_id']}){learned}")
    for rank, pick in enumerate(rec.picks, start=1):
        track = library.track(pick.track_id)
        label = track.source_label or track.soundtrack or "unknown source"
        print(f"{rank:>3}. {pick.match:.2f}  {track.title} [{label}]")
        for reason in pick.reasons:
            print(f"        {reason['label']}: {reason['detail']}")
    logged = f"; logged as request {request_id}" if request_id else ""
    print(f"Ranked in {rec.latency_ms:.1f} ms after {load_ms:.0f} ms loading{logged}")
    return 0


def _cmd_export_logs(config: Config) -> int:
    from localpicks.feedback import export_logs

    conn = connect(config.db_path)
    try:
        init_db(conn)
        counts = export_logs(conn, config.exports_dir)
    finally:
        conn.close()
    for name, rows in counts.items():
        print(f"{config.exports_dir / name}: {rows} rows")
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
    from localpicks.store import CLAP_MODEL_ID, MERT_MODEL_ID

    conn = connect(config.db_path)
    try:
        init_db(conn)
        groups = evaluate.load_groups(conn)
        if not groups:
            raise SearchError("No title groups loaded. Run `localpicks groups-apply`.")
        representations = [evaluate.load_model(conn, config.cache_dir, CLAP_MODEL_ID, "CLAP")]
        try:
            representations.append(
                evaluate.load_model(conn, config.cache_dir, MERT_MODEL_ID, "MERT")
            )
        except SearchError as exc:
            print(f"Skipping MERT: {exc}", file=sys.stderr)
        representations.append(evaluate.load_mfcc(conn))

        results = {rep.name: evaluate.same_song_queries(rep, groups) for rep in representations}
        summaries = [evaluate.summarize(name, items) for name, items in results.items()]
        library_size = len(representations[0].track_ids)
        random_score = evaluate.random_recall(results["CLAP"], library_size)
        pairs = [(name, "MFCC") for name in results if name != "MFCC"]
        if "MERT" in results:
            pairs.append(("MERT", "CLAP"))
        differences = {
            pair: evaluate.paired_difference(results[pair[0]], results[pair[1]]) for pair in pairs
        }

        rows = conn.execute("SELECT track_id, soundtrack, source_label FROM tracks").fetchall()
        soundtrack = {r["track_id"]: r["soundtrack"] for r in rows if r["soundtrack"]}
        franchise = {r["track_id"]: r["source_label"] for r in rows if r["source_label"]}
        agreements = []
        for rep in representations:
            agreements.append(evaluate.neighbour_agreement(rep, soundtrack, "soundtrack", groups))
            agreements.append(
                evaluate.neighbour_agreement(
                    rep, franchise, "source within soundtrack", groups, within=soundtrack
                )
            )

        layers = []
        if "MERT" in results:
            for layer in range(evaluate.layer_count(config.cache_dir, MERT_MODEL_ID, conn)):
                rep = evaluate.load_model(conn, config.cache_dir, MERT_MODEL_ID, str(layer), layer)
                layers.append(evaluate.summarize(str(layer), evaluate.same_song_queries(rep, groups)))

        exports = config.exports_dir
        evaluate.write_summary_csv(summaries, random_score, exports / "same_song_recall.csv")
        evaluate.write_per_track_csv(conn, results, exports / "same_song_recall_per_track.csv")
        evaluate.plot_recall(summaries, random_score, exports / "same_song_recall.png")
        evaluate.write_agreement_csv(agreements, exports / "neighbour_labels.csv")
        if layers:
            evaluate.write_layer_csv(layers, exports / "mert_layer_recall.csv")
    finally:
        conn.close()

    first = summaries[0]
    print(
        f"Same-song recall@10 over {first.queries} tracks in {first.groups} groups, "
        f"searching {library_size} tracks:"
    )
    for row in summaries:
        print(
            f"  {row.name:<6} {row.recall:.3f}  (95% CI {row.recall_low:.3f}-"
            f"{row.recall_high:.3f})  at least one version found: {row.hit_rate:.1%}"
        )
    print(f"  Random {random_score:.3f}")
    for (a, b), (mean, low, high) in differences.items():
        print(f"{a} minus {b}: {mean:+.3f} (95% CI {low:+.3f} to {high:+.3f})")
    print("Nearest neighbour shares the label (other versions of the song excluded):")
    for row in agreements:
        print(
            f"  {row.name:<6} {row.label:<25} {row.accuracy:.3f}  "
            f"(chance {row.chance:.3f}, {row.queries} tracks)"
        )
    if layers:
        best = max(layers, key=lambda row: row.recall)
        print(
            f"MERT per-layer recall (diagnostic, not used to choose): "
            f"{', '.join(f'{row.name}:{row.recall:.2f}' for row in layers)}; best layer {best.name}"
        )
    print(f"Results in {exports}")
    return 0


def _cmd_cluster(config: Config, model: str) -> int:
    from localpicks import cluster, cluster_report as report, evaluate
    from localpicks.store import CLAP_MODEL_ID, MERT_MODEL_ID

    models = {"mert": (MERT_MODEL_ID, "MERT"), "clap": (CLAP_MODEL_ID, "CLAP")}
    conn = connect(config.db_path)
    try:
        init_db(conn)
        print("Reducing with UMAP and clustering each model...", file=sys.stderr)
        runs = {
            key: report.run(evaluate.load_model(conn, config.cache_dir, model_id, name))
            for key, (model_id, name) in models.items()
        }
        primary = runs[model]
        soundtracks, sources = report.load_labels(conn, primary.rep.track_ids)
        scores = [report.score_run(item, soundtracks, sources) for item in runs.values()]

        # Baseline: k-means straight on MFCC, with as many clusters as the chosen model.
        mfcc = evaluate.load_mfcc(conn)
        k = primary.result.clusters
        baseline = cluster.kmeans(mfcc.vectors, k)
        scores.append(
            report.score("MFCC", "kmeans", k, baseline, mfcc.vectors, None, soundtracks, sources)
        )

        from localpicks.zero_shot import load_scores

        tag_scores = load_scores(_zero_shot_path(config))
        if tag_scores is None:
            print("No zero-shot tags yet (run `localpicks tag`); naming from audio only.",
                  file=sys.stderr)
        names = report.name_run(conn, primary, tag_scores)
        map_points = cluster.reduce(primary.rep.vectors, 2, min_dist=0.1)
        report.store(conn, primary, names, map_points)

        exports = config.exports_dir
        report.write_scores(scores, exports / "cluster_eval.csv")
        report.write_candidates(list(runs.values()), exports / "cluster_candidates.csv")
        report.write_tracks(conn, primary, names, map_points, exports / "clusters.csv")
        report.write_summary(conn, primary, names, exports / "cluster_summary.csv")
        report.plot_map(primary, names, soundtracks, map_points, exports / "cluster_map.png")
        sheet = config.labels_dir / "cluster_listening.csv"
        new_sheet = report.write_listening_sheet(conn, primary, sheet)
    finally:
        conn.close()

    for item in runs.values():
        hdbscan = [c for c in item.result.candidates if c.method.startswith("hdbscan")]
        print(
            f"{item.rep.name}: no HDBSCAN setting gave {cluster.MIN_CLUSTERS}-"
            f"{cluster.MAX_CLUSTERS} clusters with at most {cluster.MAX_NOISE:.0%} noise "
            f"(lowest noise at 10+ clusters: "
            f"{min((c.noise_share for c in hdbscan if c.clusters >= 10), default=float('nan')):.0%})."
            if item.result.method == "kmeans"
            else f"{item.rep.name}: HDBSCAN qualified."
        )
    print(f"\n{'':<6} {'method':<13} {'k':>3} {'noise':>6} {'sil(umap)':>9} {'sil(orig)':>9} "
          f"{'soundtrk':>8} {'(1 clus)':>8} {'source':>7} {'NMI':>6}")
    for row in scores:
        sil_r = "" if row.silhouette_reduced is None else f"{row.silhouette_reduced:.3f}"
        sil_o = "" if row.silhouette_original is None else f"{row.silhouette_original:.3f}"
        print(f"{row.representation:<6} {row.method:<13} {row.clusters:>3} {row.noise_share:>6.1%} "
              f"{sil_r:>9} {sil_o:>9} {row.soundtrack_purity:>8.3f} {row.soundtrack_majority:>8.3f} "
              f"{row.source_purity:>7.3f} {row.source_nmi:>6.3f}")
    print(f"\n{primary.rep.name} clusters stored in the database:")
    for cid, name in sorted(names.items()):
        size = int((primary.result.labels == cid).sum())
        if size:
            print(f"  {cid:>3}  {size:>4}  {name}")
    print(f"Results in {config.exports_dir}")
    if new_sheet:
        print(f"Listening sheet for the naming test: {sheet}")
    return 0


def _zero_shot_path(config: Config):
    return config.data_dir / "zero_shot_scores.npz"


def _cmd_tag(config: Config, device: str) -> int:
    from localpicks import evaluate, zero_shot
    from localpicks.embeddings import ClapEmbedder
    from localpicks.store import CLAP_MODEL_ID

    prompts = zero_shot.load_prompts()
    conn = connect(config.db_path)
    try:
        init_db(conn)
        rep = evaluate.load_model(conn, config.cache_dir, CLAP_MODEL_ID, "CLAP")
        text = ClapEmbedder(device).embed_text(prompts.prompts)
        scores = zero_shot.Scores(
            prompts.version, rep.track_ids, prompts.categories, prompts.labels,
            (rep.vectors @ text.T).astype(np.float32),
        )  # fmt: skip
        zero_shot.save_scores(scores, _zero_shot_path(config))
        tags = zero_shot.select_tags(scores)
        stored = zero_shot.store_tags(conn, scores, tags)
        zero_shot.write_tags_csv(conn, scores, tags, config.exports_dir / "zero_shot_tags.csv")
    finally:
        conn.close()

    total = len(tags)
    print(f"Prompts {prompts.version}: {len(prompts.prompts)} prompts, {stored} tags on {total} tracks")
    for category in zero_shot.CATEGORIES:
        tagged = sum(any(t.category == category for t in track) for track in tags)
        print(f"  {category:<10} at least one tag on {tagged / total:.0%} of tracks")
    counts = zero_shot.tag_counts(tags)
    print("Most used:", ", ".join(f"{v} {n}" for v, n in counts.most_common(8)))
    print("Least used:", ", ".join(f"{v} {n}" for v, n in counts.most_common()[-5:]))
    print(f"Scores: {_zero_shot_path(config)}; tags: {config.exports_dir / 'zero_shot_tags.csv'}")
    return 0


def _cmd_fma_check(config: Config, limit: int | None, device: str) -> int:
    from localpicks import fma
    from localpicks.embeddings import ClapEmbedder, MertEmbedder
    from localpicks.store import CLAP_MODEL_ID, MERT_MODEL_ID

    if config.fma_path is None:
        raise ScanError("Set paths.fma in config.toml to the folder holding FMA-small.")
    clips = fma.read_clips(config.fma_path)
    if limit is not None:
        clips = clips[:limit]
    print(f"Embedding {len(clips)} FMA-small clips (cached, resumable)...", file=sys.stderr)
    embedders = [ClapEmbedder(device), MertEmbedder(device)]
    started = time.perf_counter()

    def show_progress(done: int, total: int) -> None:
        if done % 100 == 0 or done == total:
            elapsed = time.perf_counter() - started
            print(f"  {done}/{total} clips, {elapsed:.0f} s elapsed, "
                  f"~{elapsed / done * (total - done):.0f} s left", file=sys.stderr)

    failures = fma.embed_clips(config.fma_path, clips, embedders, show_progress)
    models = {"CLAP": CLAP_MODEL_ID, "MERT": MERT_MODEL_ID, "MFCC": fma.MFCC}
    # Compare every representation on exactly the same clips.
    usable = [c for c in clips
              if all(fma.cache_path(config.fma_path, m, c.track_id).exists() for m in models.values())]
    scores = []
    for name, model in models.items():
        found, vectors = fma.load_vectors(config.fma_path, usable, model)
        scores.append(fma.genre_accuracy(name, found, vectors))
    path = config.exports_dir / "fma_genre_accuracy.csv"
    fma.write_scores(scores, path)

    print(f"{len(failures)} clips could not be decoded; {len(usable)} used.")
    for track_id, reason in failures[:10]:
        print(f"  failed: {track_id:06d}: {reason}", file=sys.stderr)
    print(f"Genre accuracy on the FMA-small test split (8 genres, chance 0.125), "
          f"trained on {scores[0].train} clips, tested on {scores[0].test}:")
    for row in scores:
        print(f"  {row.representation:<5} logistic {row.logistic_accuracy:.3f}   "
              f"10-NN {row.knn_accuracy:.3f}")
    print(f"Results in {path}")
    return 0


def _cmd_evidence(config: Config, show: int | None) -> int:
    from localpicks import evaluate, evidence
    from localpicks.store import MERT_MODEL_ID

    conn = connect(config.db_path)
    try:
        init_db(conn)
        if show is None:
            rep = evaluate.load_model(conn, config.cache_dir, MERT_MODEL_ID, "MERT")
            report = evidence.build(conn, rep.track_ids, rep.vectors)
        records = evidence.load_records(conn)
        if show is None:
            evidence.write_csv(records, config.exports_dir / "evidence.csv")
        if show is not None and show not in records:
            raise SearchError(f"No evidence for track {show}.")
    finally:
        conn.close()

    if show is not None:
        record = records[show]
        print(f"Evidence for track {show}: {record.title} ({len(record.items)} rows)")
        print("\n".join(record.lines()))
        return 0
    sizes = sorted(len(r.items) for r in records.values())
    print(f"Evidence for {report.tracks} tracks: "
          + ", ".join(f"{kind} {report.counts[kind]}" for kind in evidence.TYPE_ORDER))
    print(f"Rows per track: median {sizes[len(sizes) // 2]}, range {sizes[0]}-{sizes[-1]}")
    if report.without_zero_shot:
        print(f"  {report.without_zero_shot} tracks have no zero-shot tags")
    if report.without_cluster:
        print(f"  {report.without_cluster} tracks have no cluster (run `localpicks cluster`)")
    print(f"All rows: {config.exports_dir / 'evidence.csv'}")
    return 0


def _enrich_inputs(conn, title_only: bool, track_ids: list[int] | None, limit: int | None):
    from localpicks import enrich, evidence

    records = evidence.load_records(conn)
    if not records:
        raise SearchError("No evidence yet. Run `localpicks evidence` first.")
    wanted = track_ids if track_ids else enrich.batch_order(list(records))
    missing = [t for t in wanted if t not in records]
    if missing:
        raise SearchError(f"No evidence for tracks {missing}.")
    chosen = [records[t] for t in wanted][:limit]
    if title_only:
        chosen = [evidence.title_only(r) for r in chosen]
    return chosen


def _cmd_enrich(
    config: Config,
    model: str | None,
    title_only: bool,
    track_ids: list[int] | None,
    limit: int | None,
    dry_run: bool,
    retry_invalid: bool,
    skip_answered_by: str | None = None,
    seed: int | None = None,
    temperature: float | None = None,
) -> int:
    from localpicks import enrich
    from localpicks.llm import installed_models

    model = model or config.llm_model
    version = enrich.BASELINE_VERSION if title_only else enrich.PROMPT_VERSION
    vocab = enrich.vocabulary()
    conn = connect(config.db_path)
    try:
        init_db(conn)
        records = _enrich_inputs(conn, title_only, track_ids, limit)
        if skip_answered_by:
            answered = {o.track_id for o in enrich.load_outcomes(
                config.data_dir, skip_answered_by, version) if o.valid}  # fmt: skip
            records = [r for r in records if r.track_id not in answered]
            print(f"Skipping {len(answered)} tracks {skip_answered_by} already answered.",
                  file=sys.stderr)  # fmt: skip
            if not records:
                print("Nothing left to ask.", file=sys.stderr)
                return 0
        if dry_run:
            return _enrich_dry_run(config, records, vocab, model, version, title_only)

        try:
            available = installed_models(config.llm_host)
        except (ConnectionError, ollama.ResponseError) as exc:
            print(f"Cannot reach Ollama at {config.llm_host}: {exc}", file=sys.stderr)
            return 1
        if model not in available and f"{model}:latest" not in available:
            print(f"{model} is not pulled. Run `ollama pull {model}`.", file=sys.stderr)
            return 1

        options = dict(enrich.OLLAMA_OPTIONS)
        if seed is not None:
            options["seed"] = seed
        if temperature is not None:
            options["temperature"] = temperature
        if options != enrich.OLLAMA_OPTIONS:
            print(f"Sampling changed for this run: {options}", file=sys.stderr)
        chat = ollama_chat(model, config.llm_host, options, enrich.KEEP_ALIVE)
        print(f"Enriching {len(records)} tracks with {model} ({version}); "
              "cached answers are reused.", file=sys.stderr)
        started = time.perf_counter()

        def show_progress(done: int, total: int, outcome) -> None:
            if outcome is not None and not outcome.valid:
                print(f"  track {outcome.track_id}: invalid after {len(outcome.attempts)} "
                      f"attempts: {outcome.attempts[-1]['error']}", file=sys.stderr)
            if done % 25 == 0 or done == total:
                elapsed = time.perf_counter() - started
                print(f"  {done}/{total} tracks, {elapsed / 60:.0f} min elapsed", file=sys.stderr)

        try:
            report = enrich.run_batch(conn, chat, records, vocab, model, config.data_dir,
                                      title_only, retry_invalid, show_progress)  # fmt: skip
        except (ConnectionError, ollama.ResponseError) as exc:
            print(f"Ollama stopped answering: {exc}. Rerun to resume.", file=sys.stderr)
            return 1
    finally:
        conn.close()

    print(f"Asked the LLM about {report.done} tracks ({report.invalid} invalid), "
          f"reused {report.cached} cached answers.")
    return _cmd_enrich_report(config, model)


def _enrich_dry_run(config, records, vocab, model, version, title_only) -> int:
    """Everything up to the LLM call: the exact messages and schema."""
    import json

    from localpicks import enrich

    first = records[0]
    request = {
        "model": model,
        "options": enrich.OLLAMA_OPTIONS,
        "keep_alive": enrich.KEEP_ALIVE,
        "messages": enrich.messages(first, vocab, title_only),
        "format": enrich.response_schema(vocab, [i.local_id for i in first.items]),
    }
    path = config.exports_dir / f"enrich_request_{version}_{first.track_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(request, ensure_ascii=False, indent=2), "utf-8")
    for message in request["messages"]:
        print(f"--- {message['role']} ---\n{message['content']}\n")

    cached = sum(
        (o := enrich.load_outcome(enrich.cache_file(config.data_dir, model, version, r.track_id)))
        is not None and o.fingerprint == r.fingerprint()
        for r in records
    )
    characters = [sum(len(m["content"]) for m in enrich.messages(r, vocab, title_only))
                  for r in records]  # fmt: skip
    print(f"Dry run, nothing sent. {len(records)} tracks would be asked "
          f"({cached} already cached) with {model}, prompt {version}.")
    print(f"Prompt size: about {sum(characters) / len(characters) / 4:.0f} tokens per track "
          f"on average, at most {max(characters) / 4:.0f}.")
    print(f"Full request for track {first.track_id}: {path}")
    return 0


def _cmd_enrich_report(config: Config, model: str | None) -> int:
    from localpicks import enrich

    model = model or config.llm_model
    summaries, outcomes = [], []
    for version in (enrich.PROMPT_VERSION, enrich.BASELINE_VERSION):
        found = enrich.load_outcomes(config.data_dir, model, version)
        if found:
            outcomes += found
            summaries.append(enrich.summarize(found, model, version))
    if not summaries:
        print(f"No enrichment cached for {model} yet.", file=sys.stderr)
        return 1
    conn = connect(config.db_path)
    try:
        exports = config.exports_dir
        enrich.write_summary(summaries, exports / "enrichment_summary.csv")
        enrich.write_details(conn, outcomes, exports / "enrichment_claims.csv",
                             exports / "enrichment_failures.csv")  # fmt: skip
    finally:
        conn.close()
    for s in summaries:
        print(f"{s.model} {s.prompt_version}: {s.tracks} tracks, schema-valid "
              f"{s.valid_rate:.1%} ({s.first_try} first try), unsupported claims "
              f"{s.unsupported_rate:.1%} of {s.claims}, {s.seconds_mean:.1f} s per track")
        print("  unknown: " + ", ".join(f"{f} {s.unknown[f]:.0%}" for f in enrich.FIELDS))
    print(f"Results in {config.exports_dir}")
    return 0


def _cmd_listening_score(config: Config) -> int:
    from localpicks import cluster_report

    sheet = config.labels_dir / "cluster_listening.csv"
    if not sheet.exists():
        raise SearchError("No listening sheet yet. Run `localpicks cluster` first.")
    results = cluster_report.score_listening_sheet(sheet)
    if not results:
        print("No clusters marked yet: fill in the nameable column.", file=sys.stderr)
        return 1
    conn = connect(config.db_path)
    try:
        auto = dict(conn.execute("SELECT DISTINCT cluster_id, cluster_name FROM clusters"))
    finally:
        conn.close()
    out = config.exports_dir / "cluster_listening_score.csv"
    cluster_report.write_listening_score(results, auto, out)
    for r in results:
        print(f"  {r.cluster_id}: {'yes' if r.nameable else 'no ':<3}  {r.listener_name:<48} "
              f"(auto: {auto.get(r.cluster_id, '')})")
    named = sum(r.nameable for r in results)
    print(f"{named} of {len(results)} clusters nameable (target 7 of 10). Results in {out}")
    return 0


def _cmd_review_sheet(config: Config) -> int:
    from localpicks import duplicate_review, evaluate
    from localpicks.store import CLAP_MODEL_ID, MERT_MODEL_ID

    sheet = config.labels_dir / "duplicate_review.csv"
    conn = connect(config.db_path)
    try:
        init_db(conn)
        models = {}
        for name, model_id in (("MERT", MERT_MODEL_ID), ("CLAP", CLAP_MODEL_ID)):
            rep = evaluate.load_model(conn, config.cache_dir, model_id, name)
            models[name] = (rep.track_ids, rep.vectors)
        durations = dict(conn.execute("SELECT track_id, duration_seconds FROM tracks"))
        flags = duplicate_review.find_flags(durations, models)
        new = duplicate_review.write_sheet(conn, flags, sheet)
    finally:
        conn.close()
    if not new:
        print(f"{sheet} already exists; left it alone.")
        return 0
    kinds = Counter(f.kind for f in flags)
    print(f"Wrote {len(flags)} flags to {sheet}: "
          + ", ".join(f"{n} {k}" for k, n in kinds.items()))
    return 0


def _cmd_review_check(config: Config) -> int:
    from localpicks import duplicate_review

    sheet = config.labels_dir / "duplicate_review.csv"
    if not sheet.exists():
        raise SearchError("No review sheet yet. Run `localpicks review-sheet` first.")
    review = duplicate_review.read_sheet(sheet)
    for message in review.problems + review.warnings:
        print(message)
    counts = review.counts()
    print(f"{review.rows - review.undecided} of {review.rows} rows decided: "
          f"{counts['keep']} keep, {counts['remove']} remove; {len(review.problems)} problems.")
    return 1 if review.problems else 0


def _cmd_review_apply(config: Config) -> int:
    import csv

    from localpicks import duplicate_review
    from localpicks.search import build_index
    from localpicks.store import CLAP_MODEL_ID

    sheet = config.labels_dir / "duplicate_review.csv"
    if not sheet.exists():
        raise SearchError("No review sheet yet. Run `localpicks review-sheet` first.")
    review = duplicate_review.read_sheet(sheet)
    if review.problems:
        for problem in review.problems:
            print(problem, file=sys.stderr)
        print("Fix these first (see `localpicks review-check`).", file=sys.stderr)
        return 1
    conn = connect(config.db_path)
    try:
        init_db(conn)
        removed = duplicate_review.apply(conn, duplicate_review.removed_paths(sheet))
        size = build_index(conn, config.cache_dir, CLAP_MODEL_ID, config.clap_index_path)
    finally:
        conn.close()
    log = config.exports_dir / "review_removed.csv"
    log.parent.mkdir(parents=True, exist_ok=True)
    new_log = not log.exists()
    with log.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if new_log:
            writer.writerow(["track_id", "file_path", "title", "soundtrack", "duration_seconds"])
        for r in removed:
            writer.writerow([r["track_id"], r["file_path"], r["title"], r["soundtrack"] or "",
                             f"{r['duration_seconds']:.0f}"])  # fmt: skip
    print(f"Removed {len(removed)} tracks (logged in {log}); index rebuilt with {size} tracks.")
    print("Later scans leave these files out. Clusters and evidence keep their old ids;")
    print("rerun `cluster` and `evidence` only if you want them refitted without these tracks.")
    return 0


def _cmd_label_eval(config: Config) -> int:
    from localpicks import enrich, hand_labels, label_eval
    from localpicks.zero_shot import load_scores

    sheet = config.labels_dir / "hand_labels.csv"
    if not sheet.exists():
        raise SearchError("No label sheet yet. Run `localpicks label-sheet` first.")
    labels, problems = hand_labels.read_sheet(sheet, enrich.vocabulary())
    if problems:
        print(f"{len(problems)} rows have problems and are left out; "
              "see `localpicks label-check`.", file=sys.stderr)  # fmt: skip
    if not labels:
        print("No hand labels yet.", file=sys.stderr)
        return 1
    scores = load_scores(_zero_shot_path(config))
    if scores is None:
        raise SearchError("No zero-shot scores. Run `localpicks tag` first.")
    zs = label_eval.zero_shot(labels, scores)
    runs = [("qwen2.5:7b evidence", "qwen2.5:7b", enrich.PROMPT_VERSION),
            ("qwen2.5:7b title only", "qwen2.5:7b", enrich.BASELINE_VERSION),
            ("qwen2.5:3b evidence", "qwen2.5:3b", enrich.PROMPT_VERSION)]  # fmt: skip
    fields = []
    for name, model, version in runs:
        outcomes = enrich.load_outcomes(config.data_dir, model, version)
        if all(t in {o.track_id for o in outcomes} for t in labels):
            fields += label_eval.enrichment(name, labels, outcomes)
        else:
            print(f"Skipping {name}: not every labelled track has an answer.", file=sys.stderr)
    out = config.exports_dir / "label_eval.csv"
    label_eval.write_csv(zs, fields, out)
    graph = config.exports_dir / "enrichment_accuracy_by_field.png"
    if fields:
        label_eval.plot(fields, graph)

    print(f"{len(labels)} hand-labelled tracks.")
    print("Zero-shot precision@3 (hit@3), CLAP vs most-common-3 baseline:")
    for r in zs:
        print(f"  {label_eval.ZERO_SHOT_FIELDS[r.category]:<16} {r.precision:.3f} ({r.hit:.2f})"
              f"   vs {r.baseline_precision:.3f} ({r.baseline_hit:.2f})   n={r.tracks}")
    print("LLM enrichment against hand labels:")
    for r in fields:
        score = (f"precision {r.precision:.3f} recall {r.recall:.3f}" if r.accuracy is None
                 else f"accuracy {r.accuracy:.3f}")  # fmt: skip
        print(f"  {r.run:<22} {r.field:<16} {score}  coverage {r.coverage:.0%}  n={r.tracks}")
    print(f"Results in {out}" + (f" and {graph}" if fields else ""))
    return 0


def _cmd_label_sheet(config: Config) -> int:
    from localpicks import enrich, evidence, hand_labels

    conn = connect(config.db_path)
    try:
        init_db(conn)
        records = evidence.load_records(conn)
        if not records:
            raise SearchError("No evidence yet. Run `localpicks evidence` first.")
        chosen = hand_labels.choose(list(records))
        sheet = config.labels_dir / "hand_labels.csv"
        new = hand_labels.write_sheet(conn, chosen, sheet)
    finally:
        conn.close()
    guide = config.labels_dir / "hand_labels_guide.txt"
    hand_labels.write_guide(enrich.vocabulary(), guide)
    if not new:
        print(f"{sheet} already exists; left it alone. Guide refreshed: {guide}")
        return 0
    print(f"Wrote {len(chosen)} tracks to {sheet}")
    print(f"Allowed labels and instructions: {guide}")
    return 0


def _cmd_label_check(config: Config) -> int:
    from localpicks import enrich, hand_labels

    sheet = config.labels_dir / "hand_labels.csv"
    if not sheet.exists():
        raise SearchError("No label sheet yet. Run `localpicks label-sheet` first.")
    labels, problems = hand_labels.read_sheet(sheet, enrich.vocabulary())
    for problem in problems:
        print(problem)
    print(f"{len(labels)} of {hand_labels.SIZE} tracks labelled and valid, "
          f"{len(problems)} problems.")
    return 1 if problems else 0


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
    features.add_argument("--model", choices=["clap", "mert"], default="clap")
    commands.add_parser("build-index", help="build the vector search index")
    recommend = commands.add_parser("recommend", help="recommend tracks for a seed (hybrid ranker)")
    target = recommend.add_mutually_exclusive_group(required=True)
    target.add_argument("--seed", help="title of the seed track")
    target.add_argument("--track-id", type=int, help="ID of the seed track")
    recommend.add_argument("--count", type=int, default=10, help="results to return")
    recommend.add_argument("--audio-only", action="store_true",
                           help="plain CLAP nearest neighbours, the Update 1 baseline")
    recommend.add_argument("--no-log", action="store_true",
                           help="do not record this request in rec_log")
    commands.add_parser("export-logs", help="write rec_log.csv, ratings.csv and listens.csv")
    suggest = commands.add_parser("groups-suggest", help="write title groups for review")
    suggest.add_argument("--force", action="store_true", help="overwrite the review file")
    commands.add_parser("groups-apply", help="load reviewed title groups")
    commands.add_parser("eval", help="run the same-song recall evaluation")
    clusters = commands.add_parser("cluster", help="cluster tracks and draw the map")
    clusters.add_argument("--model", choices=["mert", "clap"], default="mert",
                          help="which model's clusters to store and map")
    tag = commands.add_parser("tag", help="zero-shot mood, style and instrument tags")
    tag.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    fma_check = commands.add_parser("fma-check", help="genre sanity check on FMA-small")
    fma_check.add_argument("--limit", type=int, help="only the first N clips (for a quick try)")
    fma_check.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    built = commands.add_parser("evidence", help="build per-track evidence records")
    built.add_argument("--show", type=int, metavar="TRACK_ID",
                       help="print one track's evidence as the LLM sees it")
    enrich = commands.add_parser("enrich", help="LLM enrichment over evidence (resumable)")
    enrich.add_argument("--model", help="Ollama model (default: llm.model in config)")
    enrich.add_argument("--title-only", action="store_true",
                        help="the baseline: the same model given only the title")
    enrich.add_argument("--track-id", type=int, action="append", dest="track_ids",
                        help="only this track (repeatable)")
    enrich.add_argument("--limit", type=int, help="only the first N tracks of the batch order")
    enrich.add_argument("--dry-run", action="store_true",
                        help="build and save the request without calling the LLM")
    enrich.add_argument("--retry-invalid", action="store_true",
                        help="ask again for tracks whose cached answer was invalid")
    enrich.add_argument("--skip-answered-by", metavar="MODEL",
                        help="leave out tracks this other model already answered validly")
    enrich.add_argument("--seed", type=int, help="sampling seed (default: the fixed one)")
    enrich.add_argument("--temperature", type=float, help="sampling temperature (default: 0)")
    report = commands.add_parser("enrich-report", help="summarize cached enrichment")
    report.add_argument("--model", help="Ollama model (default: llm.model in config)")
    commands.add_parser("review-sheet", help="write the duplicate and fragment review sheet")
    commands.add_parser("review-check", help="check the duplicate review decisions")
    commands.add_parser("review-apply", help="remove the tracks marked remove in review")
    commands.add_parser("listening-score", help="score the cluster listening test")
    commands.add_parser("label-sheet", help="write the 100-track hand-label sheet")
    commands.add_parser("label-check", help="check the filled-in hand labels")
    commands.add_parser("label-eval", help="score zero-shot tags and enrichment on hand labels")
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
            return _cmd_features(config, args.subset, args.device, args.model)
        if args.command == "build-index":
            return _cmd_build_index(config)
        if args.command == "recommend":
            return _cmd_recommend(config, args.seed, args.track_id, args.count,
                                  args.audio_only, not args.no_log)
        if args.command == "export-logs":
            return _cmd_export_logs(config)
        if args.command == "groups-suggest":
            return _cmd_groups_suggest(config, args.force)
        if args.command == "groups-apply":
            return _cmd_groups_apply(config)
        if args.command == "eval":
            return _cmd_eval(config)
        if args.command == "tag":
            return _cmd_tag(config, args.device)
        if args.command == "fma-check":
            return _cmd_fma_check(config, args.limit, args.device)
        if args.command == "cluster":
            return _cmd_cluster(config, args.model)
        if args.command == "evidence":
            return _cmd_evidence(config, args.show)
        if args.command == "enrich":
            return _cmd_enrich(config, args.model, args.title_only, args.track_ids,
                               args.limit, args.dry_run, args.retry_invalid,
                               args.skip_answered_by, args.seed, args.temperature)  # fmt: skip
        if args.command == "enrich-report":
            return _cmd_enrich_report(config, args.model)
        if args.command == "review-sheet":
            return _cmd_review_sheet(config)
        if args.command == "review-check":
            return _cmd_review_check(config)
        if args.command == "review-apply":
            return _cmd_review_apply(config)
        if args.command == "listening-score":
            return _cmd_listening_score(config)
        if args.command == "label-sheet":
            return _cmd_label_sheet(config)
        if args.command == "label-check":
            return _cmd_label_check(config)
        if args.command == "label-eval":
            return _cmd_label_eval(config)
        return _cmd_smoke_llm(config)
    except (ConfigError, SchemaVersionError, ScanError, SearchError, GroupFileError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
