from __future__ import annotations

from typing import Iterable, List, Tuple

from fraud_env.models import Label


class DeterministicGrader:
    """Computes normalized deterministic score in [0, 1]."""

    def score(self, predictions: Iterable[int], labels: Iterable[int], borderline_flags: Iterable[bool]) -> float:
        total = 0.0
        max_total = 0.0
        for pred, label, borderline in zip(predictions, labels, borderline_flags):
            p = Label(int(pred))
            y = Label(int(label))
            max_total += 1.0
            if p == y:
                total += 1.0
            elif p == Label.SUSPICIOUS and borderline:
                total += 0.5
            elif p == Label.SUSPICIOUS and y == Label.SAFE:
                total += 0.2
            else:
                total += 0.0
        return round(total / max_total, 6) if max_total else 0.0


def score_episode(records: List[Tuple[int, int, bool]]) -> float:
    grader = DeterministicGrader()
    preds = [r[0] for r in records]
    labels = [r[1] for r in records]
    borderline = [r[2] for r in records]
    return grader.score(preds, labels, borderline)
