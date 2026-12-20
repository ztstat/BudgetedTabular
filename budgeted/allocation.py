"""Select a batch from completed counts only. All positions follow GROUPS order."""

from dataclasses import dataclass
from math import isfinite

from .io import check

GROUPS = ("Dresses / No", "Dresses / Yes", "Tops / No", "Tops / Yes")
ARMS = ("DU", "DS", "DI", "DF", "HU", "HS", "HF", "BP")
ZERO = (0, 0, 0, 0)
BATCH = 32


def counts(values):
    values = tuple(values)
    check(
        len(values) == 4 and all(type(x) is int and x >= 0 for x in values),
        "Expected four nonnegative integer counts",
    )
    return values


@dataclass(frozen=True)
class History:
    attempted: tuple[int, ...] = ZERO
    passed: tuple[int, ...] = ZERO

    def __post_init__(self):
        object.__setattr__(self, "attempted", counts(self.attempted))
        object.__setattr__(self, "passed", counts(self.passed))
        check(sum(self.passed) <= sum(self.attempted), "More passes than requests")

    def advance(self, ask, good, *, broad=False):
        ask, good = counts(ask), counts(good)
        check(sum(ask) == BATCH, "Incomplete request batch")
        if broad:
            # Broad chooses a sign within a department at decode time.
            check(
                all(sum(good[i : i + 2]) <= sum(ask[i : i + 2]) for i in (0, 2)),
                "Broad department overfilled",
            )
        else:
            check(all(g <= a for g, a in zip(good, ask)), "Group overfilled")
        return History(
            tuple(x + y for x, y in zip(self.attempted, ask)),
            tuple(x + y for x, y in zip(self.passed, good)),
        )

    @property
    def balanced(self):
        return 4 * min(self.passed)


def plan(
    arm: str, history: History = History(), pilot: History | None = None, *, quota=(1, 1, 1, 1)
) -> tuple[int, ...]:
    """Fill one slot at a time. Quota changes only the next request, never a recorded score."""
    check(arm in ARMS, "Unknown review policy")
    check(
        len(quota) == 4 and all(isfinite(x) and x > 0 for x in quota),
        "Four positive target shares required",
    )
    kind = arm[1]
    if kind in ("U", "P"):
        return (8,) * 4
    check(pilot is not None, "Supply calibration counts for this policy")
    rate = []
    for j in range(4):
        y, n = pilot.passed[j], pilot.attempted[j]
        check(y <= n and history.passed[j] <= history.attempted[j], "Invalid conditioned history")
        if kind == "F":
            y += history.passed[j]
            n += history.attempted[j]
        rate.append((y + 1) / (n + 2))
    level = [n * p for n, p in zip(history.attempted, rate)] if kind == "S" else history.passed
    ask = [0] * 4

    def priority(j):
        return ((level[j] + ask[j] * rate[j]) / quota[j], -rate[j], j)

    for _ in range(BATCH):
        ask[min(range(4), key=priority)] += 1
    return tuple(ask)
