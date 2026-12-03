"""Audio-led hybrid recommender: component scores, guards, MMR and reasons.

For a seed track every other track gets seven component scores, each from 0
to 1:

    clap     CLAP similarity, as the share of the library it is closer than
    mert     MERT similarity, the same way
    tags     overlap of LLM and zero-shot tags (Jaccard)
    texture  closeness of loudness, brightness, note density and
             melodic/percussive balance
    tempo    tempo closeness, counting half and double time as close
    key      key compatibility (same, relative, a fifth apart, parallel)
    cluster  1 when both tracks are in the same sound cluster

The hybrid score is a weighted mean of these, led by the two audio models. A
fitted preference model (localpicks.preference) can re-weight the components
and add a taste bonus learned from ratings. Ranking then drops the seed's own
title group, keeps at most one track per title group, and re-ranks the top
candidates with maximal marginal relevance (MMR) so the list is not ten
near-copies of one sound.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from localpicks.library import ENERGY_LEVELS, Library, Track

if TYPE_CHECKING:
    from localpicks.preference import PreferenceModel

COMPONENTS = ("clap", "mert", "tags", "texture", "tempo", "key", "cluster")
# Fixed in advance, not tuned on evaluation results. Audio models carry 55%.
PRIOR_WEIGHTS = {
    "clap": 0.30, "mert": 0.25, "tags": 0.15, "texture": 0.10,
    "tempo": 0.08, "key": 0.04, "cluster": 0.08,
}
DEFAULT_COUNT = 10
CANDIDATE_POOL = 100      # top tracks by score that MMR chooses from
MMR_LAMBDA = 0.75         # 1.0 is pure score order; lower favours variety
PER_GROUP_CAP = 1         # versions of one song allowed in a list
TAG_MIN_TRACKS = 15       # tags on fewer tracks are left out of the taste features
CLAP_PCA_DIMS = 8
TASTE_REASON = 0.03       # taste bonus needed before "Fits your ratings" is given
AUDIO_REASON = 0.8        # percentile needed before an audio model counts as a reason

_PITCH = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5, "F#": 6,
          "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11}


@dataclass
class Pick:
    track_id: int
    score: float                  # what the list is sorted by, before MMR
    match: float                  # weighted component mean, 0 to 1, shown as a percentage
    components: dict[str, float]
    taste: float = 0.0            # bonus from the preference model, in score units
    reasons: list[dict] = field(default_factory=list)


@dataclass
class Recommendation:
    seed_id: int
    picks: list[Pick]
    weights: dict[str, float]
    ratings_used: int
    latency_ms: float


class HybridIndex:
    """Precomputed matrices for scoring one library."""

    def __init__(self, library: Library) -> None:
        self.library = library
        tracks = library.tracks
        self.title_groups = np.array([t.title_group for t in tracks])
        self.clusters = np.array([t.cluster_id for t in tracks])
        self.bpm = np.array([t.bpm if t.bpm else np.nan for t in tracks], dtype=np.float64)
        self.pitch = np.array([_PITCH.get(t.musical_key or "", -1) for t in tracks])
        self.minor = np.array([t.mode == "minor" for t in tracks])

        tag_sets = [t.tags() for t in tracks]
        self.tag_vocab = sorted({tag for tags in tag_sets for tag in tags})
        column = {tag: i for i, tag in enumerate(self.tag_vocab)}
        self.tags = np.zeros((len(tracks), len(self.tag_vocab)), dtype=np.float32)
        for i, tags in enumerate(tag_sets):
            self.tags[i, [column[t] for t in tags]] = 1.0
        self.tag_counts = self.tags.sum(axis=1)

        self.content, self.content_names = self._content_features()

    def components(self, seed_row: int) -> dict[str, np.ndarray]:
        """Every component score of every track against the seed."""
        lib = self.library
        inter = self.tags @ self.tags[seed_row]
        union = self.tag_counts + self.tag_counts[seed_row] - inter
        texture_d2 = ((lib.features - lib.features[seed_row]) ** 2).sum(axis=1)
        return {
            "clap": _percentile(lib.clap @ lib.clap[seed_row], seed_row),
            "mert": _percentile(lib.mert @ lib.mert[seed_row], seed_row),
            "tags": np.divide(inter, union, out=np.zeros_like(inter), where=union > 0),
            "texture": np.exp(-texture_d2 / (2 * lib.features.shape[1])),
            "tempo": _tempo_score(self.bpm, self.bpm[seed_row]),
            "key": _key_score(self.pitch, self.minor, self.pitch[seed_row], self.minor[seed_row]),
            "cluster": (self.clusters == self.clusters[seed_row]).astype(np.float64),
        }

    def recommend(
        self,
        seed_id: int,
        count: int = DEFAULT_COUNT,
        preferences: PreferenceModel | None = None,
        mmr_lambda: float = MMR_LAMBDA,
        exclude: set[int] | frozenset[int] = frozenset(),
    ) -> Recommendation:
        """Rank picks for `seed_id`, leaving out the track ids in `exclude`."""
        started = time.perf_counter()
        lib = self.library
        seed_row = lib.row(seed_id)
        comps = self.components(seed_row)
        weights = preferences.weights if preferences else PRIOR_WEIGHTS
        match = sum(weights[c] * comps[c] for c in COMPONENTS) / sum(weights.values())
        taste = preferences.taste if preferences else np.zeros(len(lib))
        score = match + taste

        eligible = self.title_groups != self.title_groups[seed_row]
        eligible[seed_row] = False
        for track_id in exclude:
            if track_id in lib:
                eligible[lib.row(track_id)] = False
        order = [int(i) for i in np.argsort(-np.where(eligible, score, -np.inf))]
        pool = [i for i in order[:CANDIDATE_POOL] if eligible[i]]
        chosen = _mmr(pool, score, lib.clap, self.title_groups, count, mmr_lambda)

        seed = lib.tracks[seed_row]
        picks = []
        for row in chosen:
            parts = {c: float(comps[c][row]) for c in COMPONENTS}
            pick = Pick(
                track_id=lib.tracks[row].track_id,
                score=float(score[row]),
                match=float(np.clip(match[row], 0, 1)),
                components=parts,
                taste=float(taste[row]),
            )
            pick.reasons = self.reasons(seed, lib.tracks[row], parts, weights, pick.taste,
                                        preferences)
            picks.append(pick)
        return Recommendation(
            seed_id=seed_id,
            picks=picks,
            weights=dict(weights),
            ratings_used=preferences.ratings_used if preferences else 0,
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    def reasons(
        self,
        seed: Track,
        pick: Track,
        parts: dict[str, float],
        weights: dict[str, float],
        taste: float = 0.0,
        preferences: PreferenceModel | None = None,
        limit: int = 3,
    ) -> list[dict]:
        """Short, checkable reasons, strongest contribution first."""
        out: list[dict] = []
        if preferences and taste >= TASTE_REASON:
            liked = preferences.closest_liked(self, pick.track_id)
            if liked:
                title, stars = liked
                out.append({"kind": "taste", "label": "Fits your ratings",
                            "detail": f"Sounds like {title}, which you rated {stars} stars"})
        ranked = sorted(COMPONENTS, key=lambda c: -weights[c] * parts[c])
        for comp in ranked:
            if len(out) >= limit:
                break
            if comp in ("clap", "mert") and any(r["kind"] == "audio" for r in out):
                continue  # one reason covers both audio models
            reason = self._reason(comp, seed, pick, parts)
            if reason:
                out.append(reason)
        if not out:
            out.append({"kind": "audio", "label": "Close in sound",
                        "detail": f"closer than {parts['clap']:.0%} of your library"})
        return out

    def _reason(self, comp: str, seed: Track, pick: Track, parts: dict[str, float]) -> dict | None:
        value = parts[comp]
        if comp in ("clap", "mert") and value >= AUDIO_REASON:
            models = [f"{parts[c]:.0%} ({name})" for c, name in (("clap", "CLAP"), ("mert", "MERT"))
                      if parts[c] >= AUDIO_REASON]
            return {"kind": "audio", "label": "Close in sound",
                    "detail": f"closer than {' and '.join(models)} of your library"}
        if comp == "tags" and value > 0:
            shared = seed.tags() & pick.tags()
            for kind, label in (("mood", "Shared mood"), ("style", "Same style"),
                                ("instrument", "Shared instruments"), ("energy", "Same energy")):
                words = sorted(t.split(":", 1)[1] for t in shared if t.startswith(kind + ":"))
                if words:
                    return {"kind": "mood" if kind == "mood" else "tag", "label": label,
                            "detail": " and ".join(words[:2]) if len(words) <= 2
                            else f"{', '.join(words[:2])} and {words[2]}"}
            return None
        if comp == "tempo" and value >= 0.5 and seed.bpm and pick.bpm:
            ratio = pick.bpm / seed.bpm
            note = " (half time)" if ratio < 0.75 else " (double time)" if ratio > 1.33 else ""
            return {"kind": "tempo", "label": "Similar tempo",
                    "detail": f"{pick.bpm:.0f} vs {seed.bpm:.0f} BPM{note}",
                    "a": seed.bpm, "b": pick.bpm, "max": max(200.0, seed.bpm, pick.bpm)}
        if comp == "cluster" and value == 1:
            return {"kind": "cluster", "label": "Same cluster",
                    "detail": self.library.cluster_names.get(pick.cluster_id, "")}
        if comp == "key" and value >= 0.6 and pick.musical_key:
            same = pick.musical_key == seed.musical_key and pick.mode == seed.mode
            return {"kind": "key", "label": "Same key" if same else "Compatible key",
                    "detail": f"{pick.musical_key} {pick.mode}" if same
                    else f"{pick.musical_key} {pick.mode} with {seed.musical_key} {seed.mode}"}
        if comp == "texture" and value >= 0.7:
            return {"kind": "texture", "label": "Similar texture",
                    "detail": "loudness, brightness and note density"}
        return None

    def _content_features(self) -> tuple[np.ndarray, list[str]]:
        """Seed-independent description of each track, for the taste model."""
        lib = self.library
        n = len(lib)
        blocks, names = [], []

        cluster_ids = sorted(set(self.clusters.tolist()))
        blocks.append((self.clusters[:, None] == np.array(cluster_ids)[None, :]).astype(float))
        names += [f"cluster:{c}" for c in cluster_ids]

        energy = np.array([[t.energy == e for e in ENERGY_LEVELS] for t in lib.tracks], float)
        blocks.append(energy)
        names += [f"energy:{e}" for e in ENERGY_LEVELS]

        common = [i for i, tag in enumerate(self.tag_vocab)
                  if self.tags[:, i].sum() >= TAG_MIN_TRACKS and not tag.startswith("energy:")]
        blocks.append(self.tags[:, common].astype(float))
        names += [self.tag_vocab[i] for i in common]

        blocks.append(lib.features.astype(float))
        names += ["loudness", "brightness", "note_density", "harmonic_ratio"]
        log_bpm = np.log2(np.where(np.isnan(self.bpm), np.nanmedian(self.bpm), self.bpm))
        blocks.append(((log_bpm - log_bpm.mean()) / (log_bpm.std() or 1.0))[:, None])
        names.append("tempo")

        centred = lib.clap - lib.clap.mean(axis=0)
        dims = min(CLAP_PCA_DIMS, n - 1, centred.shape[1])
        _, _, vt = np.linalg.svd(centred, full_matrices=False)
        blocks.append(centred @ vt[:dims].T)
        names += [f"clap_pc{i + 1}" for i in range(dims)]
        return np.hstack(blocks).astype(np.float64), names


def _percentile(similarity: np.ndarray, seed_row: int) -> np.ndarray:
    """Share of the other tracks each track is at least as close as (seed gets 1)."""
    n = len(similarity)
    ranks = np.empty(n)
    ranks[np.argsort(similarity, kind="stable")] = np.arange(n)
    out = ranks / max(n - 2, 1)  # the seed holds the top rank, so others reach 1.0
    out[seed_row] = 1.0
    return np.clip(out, 0.0, 1.0)


def _tempo_score(bpm: np.ndarray, seed_bpm: float) -> np.ndarray:
    """1 at the same tempo, 0 a quarter octave (about 19%) away; half and double time count."""
    if not np.isfinite(seed_bpm) or seed_bpm <= 0:
        return np.full(len(bpm), 0.5)
    octaves = np.abs(np.log2(np.where(bpm > 0, bpm, np.nan) / seed_bpm))
    octaves = np.minimum(octaves, np.abs(octaves - 1))
    score = np.clip(1 - octaves / 0.25, 0, 1)
    return np.nan_to_num(score, nan=0.5)


def _key_score(pitch: np.ndarray, minor: np.ndarray, seed_pitch: int, seed_minor: bool) -> np.ndarray:
    if seed_pitch < 0:
        return np.zeros(len(pitch))
    interval = (pitch - seed_pitch) % 12
    same_mode = minor == seed_minor
    score = np.zeros(len(pitch))
    score[same_mode & np.isin(interval, (5, 7))] = 0.6           # a fifth apart
    score[~same_mode & (interval == 0)] = 0.5                     # parallel major/minor
    relative = np.where(seed_minor, interval == 3, interval == 9)
    score[~same_mode & relative] = 0.8                            # relative major/minor
    score[same_mode & (interval == 0)] = 1.0
    score[pitch < 0] = 0.0
    return score


def _mmr(pool: list[int], score: np.ndarray, vectors: np.ndarray, groups: np.ndarray,
         count: int, lam: float) -> list[int]:
    """Greedy maximal marginal relevance with a per-title-group cap."""
    chosen: list[int] = []
    used: dict[str, int] = {}
    remaining = list(pool)
    sims = vectors[pool] @ vectors[pool].T if pool else np.zeros((0, 0))
    position = {row: i for i, row in enumerate(pool)}
    while remaining and len(chosen) < count:
        best, best_value = None, -np.inf
        for row in remaining:
            if used.get(groups[row], 0) >= PER_GROUP_CAP:
                continue
            redundancy = max((sims[position[row], position[c]] for c in chosen), default=0.0)
            value = lam * score[row] - (1 - lam) * redundancy
            if value > best_value:
                best, best_value = row, value
        if best is None:
            break
        chosen.append(best)
        used[groups[best]] = used.get(groups[best], 0) + 1
        remaining.remove(best)
    return chosen
