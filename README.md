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

## LLM enrichment

`localpicks evidence` builds each track's evidence record: file tags, audio
features with library percentiles, CLAP zero-shot tags, its cluster, and the
tags its MERT nearest neighbours share. It needs `tag` and `cluster` first.

`localpicks enrich` sends each record to Ollama with a strict JSON schema
(moods, energy, style, instrumentation, description; each with cited
evidence ids and a confidence). Labels come from the zero-shot vocabulary;
unsupported fields come back as `unknown`. Invalid output is retried once
with the error, then logged. A post-check flags claims the cited evidence
does not contain. Answers are cached in `data/enrichment/`, so a run can stop
and resume. `--title-only` runs the baseline: the same model given only the
title.

```bash
uv run localpicks evidence --show 446      # one record, as the LLM sees it
uv run localpicks enrich --dry-run         # the exact request, nothing sent
scripts/overnight_enrich.sh                # the full batch, resumable
uv run localpicks enrich-report            # rates and CSVs from the cache
```

On an 8 GB Mac the 7B model can freeze the machine on long runs. The rest of
the library was done with `qwen2.5:3b`, skipping tracks the 7B already
answered, with a guard that stops the run if memory gets tight:

```bash
uv run localpicks enrich --model qwen2.5:3b --skip-answered-by qwen2.5:7b
scripts/memory_guard.sh                    # in a second terminal
```

## Listening test and duplicate review

`localpicks listening-score` scores `labels/cluster_listening.csv` (a cluster
counts as nameable when every listened track is marked yes) and writes
`exports/cluster_listening_score.csv` beside the auto-names.

`localpicks review-sheet` writes `labels/duplicate_review.csv`: pairs whose
MERT or CLAP embeddings are identical or nearly so, then tracks under 90 s.
Write `keep` or `remove` in `decision` (blank means not reviewed yet) and
check with `localpicks review-check`. `localpicks review-apply` then deletes
the tracks marked remove (with their features, clusters, evidence and
enrichment), rebuilds the search index and logs them in
`exports/review_removed.csv`; later scans leave those files out.

## Hand labels

`localpicks label-sheet` writes `labels/hand_labels.csv`: 100 tracks from the
200 evaluation tracks, with no model output shown. Fill in moods, energy,
style and instrumentation using the words in `labels/hand_labels_guide.txt`,
then check the sheet:

```bash
uv run localpicks label-sheet
uv run localpicks label-check
uv run localpicks label-eval    # precision, recall and the by-field graph
```

## Recommending and ratings

`localpicks recommend` ranks tracks for a seed with the hybrid recommender.
Each track gets seven scores against the seed: CLAP and MERT similarity
(as library percentiles), tag overlap, texture, tempo, key and same cluster. The
weighted mean, led by the two audio models, is the match score. Versions
of the seed's song are left out, each song appears at most once, and MMR
re-ranks the top 100 so the list is not ten copies of one sound. Every pick
carries up to three reasons.

Ratings (1 to 5 stars, given in the app) go to the `ratings` table. Every
10 ratings a ridge-regression preference model refits. It re-weights the seven
scores and adds a small taste bonus for the kind of music you rate highly.
Every list shown, in the app or from the CLI, is logged in `rec_log` with its
component scores, weights and latency.

```bash
uv run localpicks recommend --seed "Gravity Man"       # hybrid, logged
uv run localpicks recommend --track-id 446 --no-log    # not logged
uv run localpicks recommend --track-id 446 --audio-only  # CLAP-only baseline
uv run localpicks export-logs                           # exports/rec_log.csv, ratings.csv
uv run streamlit run src/localpicks/ui/app.py           # the app
```

## Listening

The Listen page plays 30-second clips from the middle of each track through a
queue. Send tracks there with Play in the Library or Map, or Play all on the
Recommend page; each pick on Recommend also plays its clip in place. When the
queue runs out, radio adds ten hybrid picks seeded from the last track you did
not skip, and logs them in `rec_log` as `radio`.

Clips are cut with ffmpeg the first time they are played and cached in
`data/cache/clips/` (git-ignored), so the music drive is only needed once
per track. Audio never leaves this computer.

Every clip played goes to the `listens` table with the seconds heard and
whether it was skipped. Skipping within 10 seconds is a weak "no", hearing a
whole clip a weak "yes". The preference model adds these at a quarter of a
star rating's weight. They never count toward the 10-rating refit, and only
listens from before the latest refit are used, so the model still changes
only every 10 ratings. `fit_preferences(index, ratings)` without listens gives
the ratings-only model, so results can be reported both ways.
`localpicks export-logs` also writes `listens.csv`.

When recording a demo, mute system audio so no game music ends up in the video.

## Tests

```bash
uv run pytest
```
