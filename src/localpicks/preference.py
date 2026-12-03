"""Preference model: learn from 1-5 star ratings, refit every 10 ratings.

One ridge regression predicts the stars a (seed, pick) pair gets from two
blocks of inputs:

    pair     the seven hybrid component scores of the pick against its seed
    content  what the pick is, regardless of seed: cluster, energy, common
             tags, audio features, tempo and a few CLAP principal components

The fitted model is read two ways. Its pair coefficients say which kinds of
similarity this listener rewards, so they re-weight the hybrid score. Its
content coefficients say what music this listener likes, so they add a small
taste bonus to every track. Both are blended in gradually: with few ratings
the prior weights dominate.

Only whole blocks of REFIT_EVERY ratings are used, so the ranker changes at
10, 20, 30 ratings and stays put in between.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge

from localpicks.hybrid import COMPONENTS, PRIOR_WEIGHTS, HybridIndex

REFIT_EVERY = 10
RIDGE_ALPHA = 10.0
WEIGHT_HALF_LIFE = 100    # ratings at which learned and prior weights count equally
TASTE_MAX = 0.2           # largest share of the score the taste bonus can reach
LIKED_STARS = 4
SKIP_SECONDS = 10.0       # stopping a clip sooner than this is a weak "no"
END_SLACK_SECONDS = 1.0   # hearing all but this much of a clip is a weak "yes"
LISTEN_WEIGHT = 0.25      # a listen counts this much of one star rating
LISTEN_STARS = {1: 4.0, -1: 2.0}  # the stars a weak yes or no stands in for


@dataclass(frozen=True)
class Rating:
    track_id: int
    seed_track_id: int | None
    stars: int
    request_id: int | None = None
    rated_at: str | None = None


@dataclass(frozen=True)
class Listen:
    """One clip played. Its signal is weak feedback: -1 skipped early, +1 heard to the end."""

    track_id: int
    seed_track_id: int | None
    seconds_heard: float
    clip_seconds: float
    skipped: bool
    listened_at: str | None = None

    @property
    def signal(self) -> int:
        if self.skipped and self.seconds_heard < SKIP_SECONDS:
            return -1
        if self.seconds_heard >= self.clip_seconds - END_SLACK_SECONDS:
            return 1
        return 0


@dataclass
class PreferenceModel:
    ratings_used: int
    listens_used: int
    weights: dict[str, float]
    taste: np.ndarray                 # per library row, added to the hybrid score
    learned_weights: dict[str, float]  # from ratings alone, before blending with the prior
    liked: list[tuple[int, int]]       # (track_id, stars) rated LIKED_STARS or more
    _ridge: Ridge
    _mean: np.ndarray
    _scale: np.ndarray

    def predict_stars(self, index: HybridIndex, seed_id: int, track_ids: list[int]) -> np.ndarray:
        """Predicted stars, 1 to 5, for each track given the seed."""
        X = _design(index, [(seed_id, t) for t in track_ids])
        return np.clip(self._ridge.predict((X - self._mean) / self._scale), 1, 5)

    def closest_liked(self, index: HybridIndex, track_id: int) -> tuple[str, int] | None:
        """The highly rated track that sounds most like `track_id` (by CLAP)."""
        lib = index.library
        others = [(t, s) for t, s in self.liked if t != track_id and t in lib]
        if not others:
            return None
        rows = [lib.row(t) for t, _ in others]
        sims = lib.clap[rows] @ lib.clap[lib.row(track_id)]
        best = int(np.argmax(sims))
        return lib.track(others[best][0]).title, others[best][1]


def ratings_for_refit(ratings: list[Rating]) -> list[Rating]:
    """The ratings the current refit uses: whole blocks of REFIT_EVERY, oldest first."""
    return ratings[: len(ratings) // REFIT_EVERY * REFIT_EVERY]


def fit_preferences(
    index: HybridIndex, ratings: list[Rating], listens: list[Listen] | None = None
) -> PreferenceModel | None:
    """Fit on the ratings of the last completed block, or None before the first block.

    `listens` adds weak feedback at LISTEN_WEIGHT each. Only listens made before
    the block's last rating are used, so the model still changes only when a
    block of ratings completes. A listen of a pair that was also rated counts
    once, as the rating. Ratings and listens without a seed (a track played
    from the Library, say) still teach taste; their seed comparison is filled
    with the average.
    """
    lib = index.library
    block = ratings_for_refit(ratings)
    n = len(block)
    if not n:
        return None

    rated: dict[tuple[int | None, int], Rating] = {}
    for r in block:  # a pair rated twice counts once, at its latest stars
        if r.track_id in lib:
            rated[(_seed(lib, r.seed_track_id), r.track_id)] = r
    examples = [(seed, r.track_id, float(r.stars), 1.0) for (seed, _), r in rated.items()]

    cutoff = block[-1].rated_at
    listens_used = 0
    for item in listens or []:
        if item.signal == 0 or item.track_id not in lib:
            continue
        if cutoff and item.listened_at and item.listened_at > cutoff:
            continue
        seed = _seed(lib, item.seed_track_id)
        if (seed, item.track_id) in rated:
            continue
        examples.append((seed, item.track_id, LISTEN_STARS[item.signal], LISTEN_WEIGHT))
        listens_used += 1
    if not examples:
        return None

    X = _design(index, [(seed, track) for seed, track, _, _ in examples])
    y = np.array([stars for _, _, stars, _ in examples])
    weight = np.array([w for _, _, _, w in examples])
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale[scale == 0] = 1.0
    ridge = Ridge(alpha=RIDGE_ALPHA).fit((X - mean) / scale, y, sample_weight=weight)

    k = len(COMPONENTS)
    pair_coef = ridge.coef_[:k] / scale[:k]       # stars per unit of each component
    learned = _normalise({c: max(float(b), 0.0) for c, b in zip(COMPONENTS, pair_coef)})
    alpha = n / (n + WEIGHT_HALF_LIFE)
    weights = (
        {c: (1 - alpha) * PRIOR_WEIGHTS[c] + alpha * learned[c] for c in COMPONENTS}
        if learned else dict(PRIOR_WEIGHTS)
    )

    content_coef = ridge.coef_[k:] / scale[k:]
    stars_delta = (index.content - mean[k:]) @ content_coef   # stars above the average track
    gamma = TASTE_MAX * n / (n + WEIGHT_HALF_LIFE)
    taste = gamma * np.clip(stars_delta / 2, -1, 1)

    latest: dict[int, int] = {}
    for r in rated.values():
        latest[r.track_id] = r.stars
    liked = [(t, s) for t, s in latest.items() if s >= LIKED_STARS]
    return PreferenceModel(
        ratings_used=n,
        listens_used=listens_used,
        weights=_normalise(weights) or dict(PRIOR_WEIGHTS),
        taste=taste,
        learned_weights=learned or {c: 0.0 for c in COMPONENTS},
        liked=liked,
        _ridge=ridge,
        _mean=mean,
        _scale=scale,
    )


def _seed(lib, seed_id: int | None) -> int | None:
    return seed_id if seed_id is not None and seed_id in lib else None


def _design(index: HybridIndex, pairs: list[tuple[int | None, int]]) -> np.ndarray:
    """One row per (seed, track): seven component scores, then the track's content.

    Without a seed the component scores are unknown; they are filled with the
    average of the rows that have one (or 0.5 when none do).
    """
    lib = index.library
    k = len(COMPONENTS)
    by_seed: dict[int, dict[str, np.ndarray]] = {}
    rows = []
    for seed_id, track_id in pairs:
        row = lib.row(track_id)
        if seed_id is None:
            pair = np.full(k, np.nan)
        else:
            if seed_id not in by_seed:
                by_seed[seed_id] = index.components(lib.row(seed_id))
            pair = np.array([by_seed[seed_id][c][row] for c in COMPONENTS])
        rows.append(np.concatenate([pair, index.content[row]]))
    X = np.array(rows, dtype=np.float64)
    missing = np.isnan(X[:, :k])
    if missing.any():
        known = X[~missing.any(axis=1), :k]
        fill = known.mean(axis=0) if len(known) else np.full(k, 0.5)
        X[:, :k] = np.where(missing, fill, X[:, :k])
    return X


def _normalise(weights: dict[str, float]) -> dict[str, float]:
    total = sum(weights.values())
    return {c: w / total for c, w in weights.items()} if total > 0 else {}
