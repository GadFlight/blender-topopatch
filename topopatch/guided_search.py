"""Stream reflected candidate batches and retain validated improvements under one deadline."""
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from itertools import islice
from math import isnan
from time import monotonic
from typing import Literal, Protocol, runtime_checkable
from .adaptive_topology import Patch
from .geometry import CalculationLimit, check_deadline
from .quad_explore import RotationPlan, rotation_plan
from .development import event

type Rank = tuple[float, ...]


@runtime_checkable
class Composable(Protocol):
    """A neighborhood whose improving moves can be applied together."""
    def composed(self, improving: Sequence[tuple[int, Rank]]) -> Patch | None:
        """One candidate applying every compatible move among `improving`, or None when
        fewer than two are compatible. Integers identify yield order in this neighborhood."""
        ...


@dataclass(frozen=True)
class Improvement:
    patch: Patch
    rank: Rank
    initial_rank: Rank
    evaluated: int
    accepted: int
    passes: int
    limited: bool
    stalled: bool = False  # Ended by the stall rule rather than by exhaustion or the clock.


# Candidates evaluated without an acceptance before a pass gives up. Compound rotations
# arrive in completion order, not by promise; on the audit's captures every accepted move
# came within the first few hundred evaluations and the remaining budget bought nothing
# while the result was reported as search-limited.
STALL = 512


def improve(source: Patch, expand: Callable[[Patch], Iterable[Patch]],
            rank_many: Callable[[list[Patch]], list[Rank]], valid: Callable[[Patch], bool], *,
            passes: int | None = 16, batch_size: int = 8,
            deadline: float | None = None,
            rank_stream: Callable[[list[Patch]], Iterable[tuple[int, Rank]]] | None = None,
            stall: int | None = STALL) -> Improvement:
    """Scan a neighborhood in batches, then restart from its best valid improvement.

    A pass ends early after `stall` evaluations without an acceptance; the search then
    restarts from any improvement the pass found, or stops as complete rather than as
    limited by time. A `Composable` neighborhood is then asked for one candidate applying
    every compatible move that beat the pass's starting state; it replaces the best single
    move only when it ranks better and is valid, so many independent improvements cost one
    pass instead of one each. This monotone local search holds no worse-state frontier and cannot
    cross a score barrier. Exhausting its move family is not a global optimality
    certificate. The experimental best_first graph remains available when those
    intermediates matter.
    """
    if (passes is not None and passes < 0) or batch_size <= 0 or (
            stall is not None and stall <= 0):
        raise ValueError('Passes must be nonnegative and batch size and stall positive')
    def ranks(patches: list[Patch]) -> list[Rank]:
        scores = rank_many(patches)
        if len(scores) != len(patches) or any(
                not score or any(isnan(x) for x in score) for score in scores):
            raise ValueError('Every candidate needs a nonempty rank without NaN')
        return scores

    def scored(patches: list[Patch]) -> Iterator[tuple[int, Rank]]:
        if rank_stream is None:
            yield from enumerate(ranks(patches))
            return
        seen: set[int] = set()
        for index, score in rank_stream(patches):
            if index < 0 or index >= len(patches) or index in seen:
                raise ValueError('Rank stream must identify each candidate exactly once')
            if not score or any(isnan(x) for x in score):
                raise ValueError('Every candidate needs a nonempty rank without NaN')
            seen.add(index)
            yield index, score
        if len(seen) != len(patches):
            raise ValueError('Rank stream omitted candidates')
    initial = ranks([source])[0]
    if not valid(source):
        # More time cannot help an invalid seed, so this is not a limited search.
        return Improvement(source, initial, initial, 1, 0, 0, False)
    best, score = source, initial
    evaluated, accepted, completed = 1, 1, 0
    try:
        while passes is None or completed < passes:
            check_deadline(deadline, 'starting guided improvement')
            completed += 1
            moves = expand(best)
            incoming = iter(moves)
            improved = stalled = False
            since_accepted = 0
            start_score = score
            improving: list[tuple[int, Rank]] = []
            offset = 0
            with ExitStack() as cleanup:
                closable = incoming
                if isinstance(closable, Generator):
                    _ = cleanup.callback(closable.close)
                while not stalled and (patches := list(islice(incoming, batch_size))):
                    for index, candidate_score in scored(patches):
                        candidate = patches[index]
                        check_deadline(deadline, 'validating guided improvement')
                        evaluated += 1
                        since_accepted += 1
                        if candidate_score < start_score:
                            improving.append((offset+index, candidate_score))
                        if candidate_score < score and valid(candidate):
                            best, score = candidate, candidate_score
                            accepted += 1
                            improved = True
                            since_accepted = 0
                    offset += len(patches)
                    stalled = stall is not None and since_accepted >= stall
            if isinstance(moves, Composable) and len(improving) >= 2:
                check_deadline(deadline, 'composing guided improvements')
                combined = moves.composed(improving)
                if combined is not None:
                    combined_score = ranks([combined])[0]
                    evaluated += 1
                    if combined_score < score and valid(combined):
                        best, score = combined, combined_score
                        accepted += 1
                        improved = True
            if not improved:
                return Improvement(best, score, initial, evaluated, accepted, completed, False,
                                   stalled)
    except CalculationLimit:
        pass
    return Improvement(best, score, initial, evaluated, accepted, completed, True)


@dataclass
class CompoundMoves:
    """One state's fitted source and compound rotations, with their composition.

    Iterating indexes the moves and yields the refitted source, then each fitted move as
    it completes. `composed` then needs no further search: it reuses that index.
    """
    patch: Patch
    masks: tuple[int, ...] = ()
    steps: int = 3
    backend: Literal['auto', 'python', 'rust'] = 'auto'
    check: Callable[[], None] = lambda: None
    deadline: float | None = None
    capacity: int = 64
    plan: RotationPlan | None = None
    # Yield ordinals map to rotation indices without retaining rejected geometry.
    moves: list[int] = field(default_factory=list[int])

    def __iter__(self) -> Generator[Patch]:
        start = monotonic()
        plan = self.plan = rotation_plan(self.patch, self.masks, backend=self.backend,
                                         check=self.check, deadline=self.deadline)
        self.moves.clear()
        event('guided_compound_plan', candidates=len(plan), masks=list(self.masks),
              seconds_index=monotonic()-start)
        yield plan.fit_source(steps=self.steps, check=self.check, deadline=self.deadline)
        with plan.ready(steps=self.steps, capacity=self.capacity, check=self.check,
                        deadline=self.deadline) as completed:
            for index, candidate in completed:
                self.check()
                check_deadline(self.deadline, 'reading compound candidates')
                self.moves.append(index)
                yield candidate

    def composed(self, improving: Sequence[tuple[int, Rank]]) -> Patch | None:
        if self.plan is None:
            return None
        # Best first, then by move index: completion order must not choose the subset.
        ranked = sorted((rank, self.moves[ordinal-1]) for ordinal, rank in improving
                        if ordinal > 0)
        chosen = self.plan.select([index for _, index in ranked])
        if len(chosen) < 2:
            return None
        event('guided_composition', improving=len(ranked), composed=len(chosen))
        return self.plan.compose(chosen, steps=self.steps, check=self.check,
                                 deadline=self.deadline)


def compound_neighborhood(patch: Patch, *, masks: tuple[int, ...] = (), steps: int = 3,
                          backend: Literal['auto', 'python', 'rust'] = 'auto',
                          check: Callable[[], None] = lambda: None,
                          deadline: float | None = None, capacity: int = 64) -> CompoundMoves:
    return CompoundMoves(patch, masks, steps, backend, check, deadline, capacity)
