"""Name clusters from the audio features that set them apart.

For each feature, a cluster's median is placed within the whole library
(its percentile). The two features furthest from the library's middle become
the name, such as "Fast, bright". When zero-shot tags exist, the cluster's two
strongest tags lead and the top audio word follows: "Metal, rock · loud".
Franchise and soundtrack never appear in a name, since they are not sounds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# feature column -> (word when high, word when low)
WORDS = {
    "bpm": ("fast", "slow"),
    "spectral_centroid": ("bright", "dark"),
    "onset_density": ("busy", "sparse"),
    "harmonic_percussive_ratio": ("melodic", "percussive"),
    "loudness": ("loud", "soft"),
}
MODE_WORDS = ("minor-key", "major-key")
NAME_WORDS = 2
TAG_WORDS = 2


@dataclass(frozen=True)
class Descriptor:
    word: str
    strength: float  # 0 is typical of the library, 0.5 is as far as it goes


def describe(members: dict[str, np.ndarray], library: dict[str, np.ndarray]) -> list[Descriptor]:
    """Rank descriptors for one cluster, most distinctive first.

    `members` and `library` map each feature in WORDS to its values, plus
    "minor" to 1.0 for minor-key tracks and 0.0 for major.
    """
    found = []
    for feature, (high, low) in WORDS.items():
        rank = float(np.mean(library[feature] < np.median(members[feature])))
        found.append(Descriptor(high if rank >= 0.5 else low, abs(rank - 0.5)))
    # Minor share is a proportion, so half its difference from the library is
    # on the same 0 to 0.5 scale as a percentile's distance from the middle.
    difference = float(members["minor"].mean() - library["minor"].mean())
    found.append(Descriptor(MODE_WORDS[0] if difference >= 0 else MODE_WORDS[1], abs(difference) / 2))
    return sorted(found, key=lambda d: d.strength, reverse=True)


def name_clusters(
    descriptors: dict[int, list[Descriptor]],
    tags: dict[int, list[tuple[str, str]]] | None = None,
) -> dict[int, str]:
    """A short unique name per cluster.

    With tags (ranked (category, label) pairs), the name is the strongest tag,
    the strongest tag from another category, then the top audio word. Names
    must differ in their tags, ignoring order; more tags are added until they
    do. Without tags, audio words are used the same way.
    """
    names: dict[int, str] = {}
    taken: set[frozenset[str]] = set()
    for cluster in sorted(descriptors):
        audio = [d.word for d in descriptors[cluster]]
        ranked = _spread_categories((tags or {}).get(cluster, []))
        words, base = (ranked, TAG_WORDS) if ranked else (audio, NAME_WORDS)
        count = base
        while frozenset(words[:count]) in taken and count < len(words):
            count += 1
        lead = words[:count]
        name = _join(lead) + (f" · {audio[0]}" if ranked else "")
        if frozenset(lead) in taken:
            name = f"{name} ({cluster})"
        taken.add(frozenset(lead))
        names[cluster] = name
    return names


def _spread_categories(ranked: list[tuple[str, str]]) -> list[str]:
    """Move the best tag from a second category up to second place."""
    if not ranked:
        return []
    first = ranked[0]
    other = next((tag for tag in ranked[1:] if tag[0] != first[0]), None)
    ordered = [first] + ([other] if other else []) + [t for t in ranked[1:] if t != other]
    return [label for _, label in ordered]


def _join(words: list[str]) -> str:
    text = ", ".join(words)
    return text[:1].upper() + text[1:]
