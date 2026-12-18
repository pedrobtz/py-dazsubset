"""`ds.search`: one call from a declaration and a frame to a ranked, refitted shortlist (design §12).

`search` binds the declaration (`ds.moments`), runs the engine under the rules,
refits the finalists (`ds.finalists`, design §10.1) and returns a `SearchResult`: a
sequence of `ds.Finalist` in rank order, with the full kept list, the tables a
reviewer reads (`table`, `by_size`, `attrition`, `compare`), `explain` for any
model, and the `dazmodel` file (`to_modelset`, `save`) with its sidecar (design
§10.2, §10.3). The decisions this module implements are D32 to D34.
"""

from __future__ import annotations

import datetime
import io
import math
import os
import platform
import secrets
import signal
import sys
import threading
import time
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from importlib import metadata
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, overload

import dazmodel as dm
import numpy as np
import pandas as pd

from dazsubset import _audit, _criteria, _engine, _refit, _rules
from dazsubset._candidates import Candidates
from dazsubset._engine import NumpyEngine, Ranking, describe
from dazsubset._errors import RefitError
from dazsubset._fit import ols
from dazsubset._moments import Moments, moments
from dazsubset._refit import Finalist, _maxlags
from dazsubset._space import Sample, Term
from dazsubset._steps import BIC, EBIC, Families

if TYPE_CHECKING:
    from dazsubset._rules import Rule

__all__ = ["MAX_MODELS", "Explanation", "SearchResult", "search"]

MAX_MODELS = 1000
"""The most models `save` writes: `dazmodel`'s limit per file (dazmodel §7.3)."""

METHODS = ("exhaustive",)
"""The search methods of 0.1: every subset the rules admit (D46)."""

_RANKS: dict[str, Callable[[], Any]] = {"ebic": EBIC, "bic": BIC}


# --- the arguments -------------------------------------------------------------------------


def _ranked(engine: NumpyEngine, rank: Any) -> NumpyEngine:
    """The engine with the score step `rank` names (design §8.1, §12), or as it is."""
    if rank is None:
        return engine
    if isinstance(rank, str):
        if rank not in _RANKS:
            raise ValueError(f"rank is 'ebic', 'bic', ds.ebic(gamma=...) or ds.bic(), not {rank!r}")
        step = _RANKS[rank]()
    elif type(rank) in (EBIC, BIC):
        step = rank
    else:
        raise TypeError(
            f"rank is 'ebic', 'bic', ds.ebic(gamma=...) or ds.bic(), not {rank!r}; a "
            "score of your own is the engine's: ds.engine.numpy(score_step=...)"
        )
    return engine.with_score(step)


class _Bar:
    """``progress=True``: the subsets searched so far, on one line of stderr."""

    def __init__(self, stream: Any):
        self.stream = stream
        self.shown = False

    def __call__(self, done: int, total: int | None) -> None:
        if total:
            text = f"\rdazsubset: {done:,} of {total:,} subsets ({100 * done // total}%)"
        else:
            text = f"\rdazsubset: {done:,} subsets"
        self.stream.write(text)
        self.stream.flush()
        self.shown = True

    def close(self) -> None:
        if self.shown:
            self.stream.write("\n")
            self.stream.flush()


def _progress(progress: Any) -> tuple[Any, _Bar | None]:
    if progress is None or progress is False:
        return None, None
    if progress is True:
        bar = _Bar(sys.stderr)
        return bar, bar
    if callable(progress):
        return progress, None
    raise TypeError(
        f"progress is True (a line on stderr), a callable progress(done, total) or None, "
        f"not {progress!r}"
    )


class _Interrupt:
    """Ctrl-C during the batches: the first stops the search at the next batch (design §12).

    In the main thread, SIGINT is caught while the batches run: the first sets
    `requested`, which the engine reads before each batch; a second raises
    `KeyboardInterrupt` with `forced` set, which ends the call. Elsewhere, and for a
    `KeyboardInterrupt` a step raises, the engine stops where it is caught. The
    previous handler is restored on exit, or `signal.default_int_handler` when it was
    not installed from Python (#53).
    """

    def __init__(self) -> None:
        self.requested = False
        self.forced = False
        self._previous: Any = None
        self._installed = False

    def _handle(self, signum: int, frame: Any) -> None:
        if self.requested:
            self.forced = True
            raise KeyboardInterrupt
        self.requested = True

    def __enter__(self) -> _Interrupt:
        if threading.current_thread() is threading.main_thread():
            try:
                self._previous = signal.signal(signal.SIGINT, self._handle)
            except (ValueError, OSError):  # pragma: no cover - no signals here
                return self
            self._installed = True
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._installed:
            self._installed = False
            # None: the previous handler was not installed from Python (an embedding
            # interpreter's), which signal.signal cannot restore; Python's default
            # handler is what a Ctrl-C then needs (#53).
            previous = signal.default_int_handler if self._previous is None else self._previous
            signal.signal(signal.SIGINT, previous)


def _versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in ("dazsubset", "dazmodel", "numpy", "pandas", "statsmodels", "pyarrow"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    out["python"] = platform.python_version()
    return out


# --- the search ----------------------------------------------------------------------------


def search(
    space: Candidates,
    df: pd.DataFrame,
    k: int | tuple[int, int],
    *,
    rules: Sequence[Rule] | None = None,
    rank: str | EBIC | BIC | None = None,
    top: int = 50,
    variants: int = 3,
    engine: str | NumpyEngine = "numpy",
    seed: int = 0,
    allow_large: bool = False,
    maxlags: int | None = None,
    progress: bool | Callable[[int, int | None], object] | None = None,
    method: str = "exhaustive",
) -> SearchResult:
    """Search every subset of the candidates under the rules, and refit the finalists.

    Binds `space` to `df` on one common sample (design §5.2), scores every subset
    of the sizes `k` from the moments with the engine (design §6), keeps the best
    `variants` models of each of the best `top` families (design §8.1), and refits
    the best member of each family with statsmodels (design §10.1). Design §12.

    Parameters
    ----------
    space : Candidates
        The declaration: target, chains, lags, tags, signs, fixed terms, holdout.
    df : pandas.DataFrame
        The frame indexed by period it is bound to, in levels.
    k : int or (int, int)
        The size, or the sizes lo to hi, both included: searched terms, the fixed
        and the required ones not counted.
    rules : list of Rule, optional
        The rules of design §7.2 (`ds.require`, `ds.one_per_base`, ...). The
        declaration's signs hold whether or not rules are given.
    rank : str or score step, optional
        ``"ebic"``, ``"bic"``, ``ds.ebic(gamma=...)`` or ``ds.bic()``: the score
        step of the ranking. By default the engine's own, EBIC with gamma 0.5 for
        ``engine="numpy"``; refused with an engine given its own score step.
    top : int, default 50
        The families kept, whose best members are refitted as the finalists.
    variants : int, default 3
        The members kept of each family.
    engine : str or NumpyEngine, default "numpy"
        How the method is computed (D46): ``"numpy"``, the NumPy engine;
        ``"compiled"`` (0.3's, refused in 0.1); or the NumPy engine with steps of your
        own, ``ds.engine.numpy(...)`` (design §6.3).
    seed : int, default 0
        Seeds ``ctx.rng``, the only randomness a step may use.
    allow_large : bool, default False
        Search more than 1e9 subsets (design §6.4).
    maxlags : int, optional
        The HAC lags of the refits; ``floor(4 (n/100)^(2/9))`` by default.
    progress : bool or callable, optional
        True for a line on stderr, or a callable ``progress(done, total)`` called
        after each batch with the subsets enumerated so far and the count made
        before the search (None when a step cannot count).
    method : str, default "exhaustive"
        What is searched: ``"exhaustive"``, every subset the rules admit (best-subset
        selection), the only method of 0.1. It is recorded in ``set.search`` and
        hashed into the search id (D46); `engine` says how it is computed.

    Returns
    -------
    SearchResult
        The finalists in rank order, with the full kept list. Ctrl-C during the
        search stops it at the next batch and gives a result marked incomplete,
        which cannot be saved; a second Ctrl-C ends the call with
        `KeyboardInterrupt`. Two that arrive while one batch is still in NumPy count
        as one, since Python runs a signal handler only between bytecodes (#56):
        press it again once the first has taken effect. A family leader whose refit fails (design §10.1:
        statsmodels' RSS is not the moments', or `dazmodel` cannot rebuild its
        fitted values) is not a finalist: its `RefitError` is in
        ``refit_errors``, with a `RuntimeWarning` (#42).

    Raises
    ------
    CandidatesError
        A frame the declaration cannot be bound to (design §5.2, §7.1).
    RuleError
        Rules the candidates cannot hold (design §7.2).
    ValueError
        ``engine="compiled"`` with a custom step or rule; without `allow_large`, a
        space above 1e9 subsets or a size the enumerate step cannot count; a size
        whose models leave no residual, or sizes of which the rules admit no subset
        (#52); `rank` given twice; a `method` other than ``"exhaustive"`` (D46); or a
        step's record that is not JSON data.
    NotImplementedError
        ``engine="compiled"``, which is 0.3's (design §6.2, D44).
    TypeError
        A `space` that is not `ds.Candidates`, a `df` that is not a DataFrame, a
        `k`, `top`, `variants`, `seed`, `allow_large`, `maxlags`, `rank`, `engine`
        or `progress` of the wrong type, or a step that returns the wrong type.
    """
    if not isinstance(method, str) or method not in METHODS:
        raise ValueError(
            f"method is {' or '.join(map(repr, METHODS))}, the only method of 0.1 (D46), "
            f"not {method!r}"
        )
    if not isinstance(space, Candidates):
        raise TypeError(f"search takes a ds.Candidates declaration, not {space!r}")
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"df is a pandas DataFrame indexed by period, not {type(df).__name__}")
    given = _rules._rules(rules)
    custom = [r for r in given if isinstance(r, _rules.Custom)]
    eng = _ranked(_engine.resolve(engine, custom=custom), rank)
    sizes = _engine._sizes(k)
    top = _engine._integer(top, "top is", 1)
    variants = _engine._integer(variants, "variants is", 1)
    seed = _engine._integer(seed, "seed is", 0)
    if not isinstance(allow_large, bool):
        raise TypeError(f"allow_large is True or False, not {allow_large!r}")
    report, bar = _progress(progress)

    mom = moments(space, df)
    lags = _maxlags(maxlags, mom.n)
    data = _audit.fingerprint(df, _audit.read_series(mom.bound))
    record = eng.to_dict()
    inputs = _audit.inputs(
        method=method,
        data=data,
        candidates=space.to_dict(),
        rules=[r.to_dict() for r in given],
        steps=record["steps"],
        sizes=sizes,
        top=top,
        variants=variants,
        sample=mom.sample.to_dict(),
        tol=mom.tol,
        seed=seed,
        maxlags=lags,
    )
    search_id = _audit.search_id(inputs)

    started = datetime.datetime.now(datetime.UTC)
    clock = time.perf_counter()
    try:
        with _Interrupt() as stop:
            run = eng._run(
                mom,
                (min(sizes), max(sizes)),
                rules=given,
                top=top,
                variants=variants,
                seed=seed,
                allow_large=allow_large,
                progress=report,
                stop=stop,
            )
    finally:
        if bar is not None:
            bar.close()
    seconds = time.perf_counter() - clock

    ranking = run.ranking
    if ranking.family is not None:
        chosen = ranking.leaders()
    else:  # a keep step without families: the first `top` of the ranked list
        chosen = ranking.take(range(min(top, len(ranking))))
    refits: tuple[Finalist, ...] = ()
    failed: tuple[RefitError, ...] = ()
    if len(chosen):
        refits, failed = _refit.refits(mom, df, chosen, rules=given, maxlags=lags)
    if failed:
        of = "family leaders" if ranking.family is not None else "models refitted"
        warnings.warn(
            f"the refits of {len(failed)} of the {len(chosen)} {of} failed, so their "
            f"families have no finalist: [{'], ['.join(', '.join(e.terms) for e in failed)}]; "
            "res.refit_errors says why (#42)",
            RuntimeWarning,
            stacklevel=2,
        )
    return SearchResult(
        id=search_id,
        fingerprint=data,
        inputs=inputs,
        moments=mom,
        engine=eng,
        rules=given,
        ruleset=run.rules,
        sizes=sizes,
        top=top,
        variants=variants,
        seed=seed,
        ranking=ranking,
        finalists=refits,
        refit_errors=failed,
        complete=run.complete,
        replayable=bool(record["replayable"]) and run.rules.replayable,
        run={
            "versions": _versions(),
            "engine": eng.name,
            "batch": eng.batch,
            "threads": 1,
            "started": started.isoformat(timespec="seconds"),
            "seconds": seconds,
            "evaluated": run.enumerated,
            "platform": platform.platform(),
        },
        progress=(run.enumerated, run.total),
    )


# --- explain -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Explanation:
    """Why a model is, or is not, in a search's list (design §10.3): `SearchResult.explain`.

    Attributes
    ----------
    terms : tuple of str
        The model's candidate terms, in column order, required ones included.
    k : int
        Its searched terms: those the rules do not require.
    status : str
        ``"finalist"`` (the best member of a kept family), ``"refit failed"`` (the
        best member of a kept family, whose refit failed, #42), ``"kept"`` (another
        member of a kept family), ``"not kept"`` (it passes every rule, but the
        keep step kept better ones), ``"rejected"`` (a rule, the filter step or the
        pivot test rejects it) or ``"not searched"`` (k outside the sizes searched).
    rejected_by : str or None
        For a rejected model, the first that rejects it: a structural rule by name
        (``"exclude"``, ``"require"``, ``"one_per_base"``, ``"at_least"``,
        ``"at_most"``, tried in that order), then, in the order the attrition
        counts them (design §7.2), ``"max_abs_corr"``, ``"custom:<module>:<qualname>"``,
        ``"collinear"``, ``"max_vif"``, ``"signs"`` and ``"filter"``. None otherwise.
    rule : Rule or None
        The rule that rejects it, where one rule does: a structural rule,
        ``max_abs_corr``, a custom rule, ``max_vif``, or the ``ds.sign`` rule that
        sets the sign it fails (None for a declared sign).
    reason : str
        One sentence saying which, with the numbers.
    score : float
        Its score from the engine's fit and score steps; NaN when rejected before
        the fit, collinear, or not searched. For a kept model, its score in the list.
    rss, aic, bic : float
        statsmodels' numbers of its OLS fit from the moments, the fit the file
        writes; NaN when collinear or with no residual.
    rank : int or None
        Its finalist rank, `SearchResult[rank - 1]`.
    entry : int or None
        Its 1-based position in the full kept list (`SearchResult.ranking`).
    family : int or None
        Its family, the rank of the family's best member, when kept.
    """

    terms: tuple[str, ...]
    k: int
    status: str
    rejected_by: str | None
    rule: Any
    reason: str
    score: float
    rss: float
    aic: float
    bic: float
    rank: int | None
    entry: int | None
    family: int | None


# --- the result ----------------------------------------------------------------------------


_NA = pd.NA


class SearchResult(Sequence[Finalist]):
    """The result of `ds.search` (design §12): the finalists in rank order, and the search.

    A read-only sequence of `ds.Finalist`: ``res[0]`` has rank 1, ``len(res)`` is
    the number of finalists, slices give tuples. Built by `ds.search`.

    Attributes
    ----------
    id : str
        The search id (design §10.3): ``sha256:`` and the hash of `inputs`.
    fingerprint : str
        The data fingerprint, ``dazsubset.frame/1:<sha256>`` (design §10.3).
    inputs : Mapping
        The inputs the search id hashes, as ``set.search.inputs`` holds them.
    complete : bool
        False when Ctrl-C stopped the search: the result is then what the batches
        searched before it kept, and it is not written.
    ranking : ds.engine.Ranking
        The full kept list, rescored and ranked, with the attrition, n, τ_k and the
        reference rows.
    finalists : tuple of Finalist
        The best member of each kept family, refitted (design §10.1).
    refit_errors : tuple of RefitError
        The best members whose refit failed, in rank order (#42): their families
        have no finalist, and each error names its terms.
    moments : Moments
        The moments the search ran on, with the binding (``moments.bound``).
    sample : Sample
        The common sample and the holdout.
    replayable : bool
        False with a custom step or a custom rule (design §6.3, §7.2).
    search : Mapping
        ``set.search`` as `to_modelset` writes it, the sidecar's hash included.
    run : Mapping
        ``set.run``: the versions, the engine, the batch size, the timing.

    Parameters
    ----------
    id, fingerprint, inputs, moments, ranking, finalists, refit_errors, complete, replayable, run
        As the attributes.
    engine : ds.engine.NumpyEngine
        The engine that ran, with its score step.
    rules : tuple of Rule
        The rules as given.
    ruleset : ds.rules.RuleSet
        The rules bound to the moments, as the engine read them.
    sizes : tuple of int
        The sizes searched.
    top, variants, seed : int
        The search's arguments, as checked.
    progress : (int, int or None)
        The subsets enumerated, and the count made before the search.
    """

    def __init__(
        self,
        *,
        id: str,
        fingerprint: str,
        inputs: dict[str, Any],
        moments: Moments,
        engine: NumpyEngine,
        rules: tuple[Any, ...],
        ruleset: Any,
        sizes: tuple[int, ...],
        top: int,
        variants: int,
        seed: int,
        ranking: Ranking,
        finalists: tuple[Finalist, ...],
        complete: bool,
        replayable: bool,
        run: dict[str, Any],
        progress: tuple[int, int | None],
        refit_errors: tuple[RefitError, ...] = (),
    ) -> None:
        put = object.__setattr__
        put(self, "_id", id)
        put(self, "_fingerprint", fingerprint)
        put(self, "_inputs", inputs)
        put(self, "_moments", moments)
        put(self, "_engine", engine)
        put(self, "_rules", rules)
        put(self, "_ruleset", ruleset)
        put(self, "_sizes", sizes)
        put(self, "_top", top)
        put(self, "_variants", variants)
        put(self, "_seed", seed)
        put(self, "_ranking", ranking)
        put(self, "_finalists", tuple(finalists))
        put(self, "_complete", complete)
        put(self, "_replayable", replayable)
        put(self, "_run", run)
        put(self, "_progress", progress)
        put(self, "_entry", {tuple(idx): i + 1 for i, idx in enumerate(ranking.idx)})
        put(self, "_rank", {f.idx: f.rank for f in finalists})
        put(self, "_refit_errors", tuple(refit_errors))
        where = {tuple(t): tuple(i) for t, i in zip(ranking.terms, ranking.idx, strict=True)}
        put(self, "_failed", {where[tuple(e.terms)]: e for e in refit_errors})
        put(self, "_contexts", {})

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"a SearchResult is read-only; {name!r} cannot be set")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"a SearchResult is read-only; {name!r} cannot be deleted")

    # --- the sequence ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._finalists)

    @overload
    def __getitem__(self, i: int) -> Finalist: ...
    @overload
    def __getitem__(self, i: slice) -> tuple[Finalist, ...]: ...
    def __getitem__(self, i: Any) -> Any:
        if isinstance(i, slice):
            return self._finalists[i]
        if isinstance(i, bool) or not isinstance(i, int | np.integer):
            raise TypeError(f"a finalist is indexed by its position, an integer, not {i!r}")
        return self._finalists[int(i)]

    def __iter__(self) -> Iterator[Finalist]:
        return iter(self._finalists)

    def __repr__(self) -> str:
        state = "" if self._complete else ", incomplete"
        lo, hi = min(self._sizes), max(self._sizes)
        sizes = f"k = {lo}" if lo == hi else f"k = {lo} to {hi}"
        return (
            f"<SearchResult {self._id[:15]}… of {self._moments.target.name}: "
            f"{len(self)} finalists, {len(self._ranking)} kept, {sizes}{state}>"
        )

    # --- what it holds -----------------------------------------------------------------

    @property
    def id(self) -> str:
        """The search id (design §10.3)."""
        return self._id

    @property
    def fingerprint(self) -> str:
        """The data fingerprint (design §10.3)."""
        return self._fingerprint

    @property
    def inputs(self) -> Mapping[str, Any]:
        """The inputs the search id hashes, as ``set.search.inputs`` holds them."""
        return MappingProxyType(_copy(self._inputs))

    @property
    def complete(self) -> bool:
        """False when Ctrl-C stopped the search before its last batch."""
        return self._complete

    @property
    def ranking(self) -> Ranking:
        """The full kept list (design §8.1), which the sidecar holds."""
        return self._ranking

    @property
    def finalists(self) -> tuple[Finalist, ...]:
        """The finalists, in rank order."""
        return self._finalists

    @property
    def refit_errors(self) -> tuple[RefitError, ...]:
        """The best members of kept families whose refit failed, in rank order (#42)."""
        return self._refit_errors

    @property
    def moments(self) -> Moments:
        """The moments the search ran on."""
        return self._moments

    @property
    def sample(self) -> Sample:
        """The common sample and the holdout (design §5.2)."""
        return self._moments.sample

    @property
    def replayable(self) -> bool:
        """False with a custom step or rule: a rerun needs its code (design §6.3)."""
        return self._replayable

    @property
    def run(self) -> Mapping[str, Any]:
        """``set.run``: what depends on the machine or the timing (design §10.2)."""
        return MappingProxyType(_copy(self._run))

    @property
    def search(self) -> Mapping[str, Any]:
        """``set.search`` as `to_modelset` and `save` write it (design §10.2)."""
        fmt, data, rows = self._sidecar()
        return MappingProxyType(self._search_block(fmt, data, rows))

    # --- the tables --------------------------------------------------------------------

    def _rows(self, positions: Sequence[int]) -> list[dict[str, Any]]:
        r = self._ranking
        out = []
        for i in positions:
            idx = tuple(r.idx[i])
            rank = self._rank.get(idx)
            out.append(
                {
                    "rank": rank if rank is not None else _NA,
                    "entry": i + 1,
                    "kind": "finalist"
                    if rank is not None
                    else "refit failed"
                    if idx in self._failed
                    else "variant",
                    "family": int(r.family[i]) if r.family is not None else _NA,
                    "k": int(r.k[i]),
                    "terms": tuple(r.terms[i]),
                    "score": float(r.score[i]),
                    "aic": float(r.aic[i]),
                    "bic": float(r.bic[i]),
                    "rss": float(r.rss[i]),
                }
            )
        return out

    @staticmethod
    def _frame(rows: list[dict[str, Any]], extra: Sequence[str] = ()) -> pd.DataFrame:
        columns = [
            "rank",
            "entry",
            "kind",
            "family",
            "k",
            "terms",
            "score",
            "aic",
            "bic",
            "rss",
            *extra,
        ]
        out = pd.DataFrame(rows, columns=columns)
        for name in ("rank", "entry", "family", "k"):
            out[name] = out[name].astype("Int64")
        for name in ("score", "aic", "bic", "rss"):
            out[name] = out[name].astype("float64")
        return out

    def table(self) -> pd.DataFrame:
        """The finalists in rank order, then the reference rows (design §8.1, §12).

        Returns
        -------
        pandas.DataFrame
            One row per finalist: ``rank``, ``entry`` (its position in the full
            list), ``kind`` (``"finalist"``), ``family``, ``k``, ``terms``, and its
            stage-1 ``score``, ``aic``, ``bic`` and ``rss`` (statsmodels' numbers,
            design §8.1); ``also``, the terms of the other kept members of its
            family, which also fit. Then, unranked, the best members whose refit
            failed (``kind`` ``"refit failed"``, #42), and the reference rows: ``kind``
            ``"fixed"`` (the constant and the fixed terms) and, when the rules
            require terms, ``"required"``; their score is their BIC when the score
            is BIC or EBIC (τ_0 = 1), NaN otherwise.
        """
        r = self._ranking
        family = None if r.family is None else r.family.tolist()
        rows = []
        failed = sorted(self._entry[idx] - 1 for idx in self._failed)
        for i in [self._entry[f.idx] - 1 for f in self._finalists] + failed:
            row = self._rows([i])[0]
            also: tuple[tuple[str, ...], ...] = ()
            if family is not None:
                also = tuple(
                    tuple(r.terms[j]) for j in range(len(r)) if family[j] == family[i] and j != i
                )
            rows.append({**row, "also": also})
        criterion = type(self._engine.steps["score"]) in (EBIC, BIC)
        for ref in r.reference:
            rows.append(
                {
                    "rank": _NA,
                    "entry": _NA,
                    "kind": ref.kind,
                    "family": _NA,
                    "k": 0,
                    "terms": tuple(ref.terms),
                    "score": ref.bic if criterion else math.nan,
                    "aic": ref.aic,
                    "bic": ref.bic,
                    "rss": ref.rss,
                    "also": (),
                }
            )
        return self._frame(rows, ["also"])

    def by_size(self, k: int) -> pd.DataFrame:
        """The full kept list for one size, in rank order (design §8.1).

        Parameters
        ----------
        k : int
            One of the sizes searched.

        Returns
        -------
        pandas.DataFrame
            The columns of `table` but ``also``; ``kind`` is ``"finalist"``,
            ``"refit failed"`` (#42) or ``"variant"``, and ``rank`` is the finalist
            rank or missing.

        Raises
        ------
        TypeError
            A `k` that is not an integer.
        ValueError
            A size that was not searched.
        """
        if isinstance(k, bool) or not isinstance(k, int | np.integer):
            raise TypeError(f"k is a size, an integer, not {k!r}")
        if int(k) not in self._sizes:
            raise ValueError(f"k = {k} was not searched; the sizes are {list(self._sizes)}")
        positions = np.flatnonzero(self._ranking.k == int(k)).tolist()
        return self._frame(self._rows(positions))

    def attrition(self) -> pd.DataFrame:
        """What became of the subsets of each size (design §10.3): ``set.search.counts``.

        Returns
        -------
        pandas.DataFrame
            Indexed by ``k``: ``admitted`` (by the structural rules), then each data
            rule's rejections in the order they reject (``max_abs_corr``, the
            custom rules, ``max_vif``, ``signs``, then ``filter`` for a custom filter
            step), ``collinear``, ``scored`` and ``kept``.
            ``admitted == rejected + collinear + scored`` for every size.
        """
        rows = {}
        labels: list[str] = []
        for k in self._sizes:
            a = self._ranking.attrition[k]
            labels = list(a.rejected)
            rows[k] = {
                "admitted": a.admitted,
                **dict(a.rejected),
                "collinear": a.collinear,
                "scored": a.scored,
                "kept": a.kept,
            }
        columns = ["admitted", *labels, "collinear", "scored", "kept"]
        out = pd.DataFrame.from_dict(rows, orient="index", columns=columns).astype("int64")
        out.index.name = "k"
        return out

    def compare(self, *models: Finalist) -> pd.DataFrame:
        """Finalists side by side: their refits' coefficients and fit (design §12).

        Parameters
        ----------
        *models : Finalist
            One or more finalists, such as ``res[0], res[1]``.

        Returns
        -------
        pandas.DataFrame
            Columns ``(name, "estimate")`` and ``(name, "se")`` for each model,
            named ``<target>-<rank>``; rows the coefficients (``const``, the fixed
            terms, then each term in the order the models first hold it), with
            HAC standard errors, then ``n``, ``rss``, ``r2``, ``aic`` and ``bic`` of
            the refit and the stage-1 ``score``, under ``estimate``.

        Raises
        ------
        TypeError
            An argument that is not a finalist.
        ValueError
            No finalist, or one given twice.
        """
        if not models:
            raise ValueError("compare takes one finalist or more, such as res[0], res[1]")
        for m in models:
            if not isinstance(m, Finalist):
                raise TypeError(f"compare takes finalists (res[0], res[1], ...), not {m!r}")
        names = [m.to_dazmodel().name for m in models]
        if len(set(names)) != len(names):
            raise ValueError(f"compare takes each finalist once, not {names}")
        fits = [m.to_statsmodels() for m in models]
        coefficients: list[str] = []
        for res in fits:
            coefficients += [c for c in res.params.index if c not in coefficients]
        stats = ["n", "rss", "r2", "aic", "bic", "score"]
        index = [*coefficients, *stats]
        data: dict[tuple[str, str], list[float]] = {}
        for name, m, res in zip(names, models, fits, strict=True):
            est = res.params.reindex(coefficients).tolist()
            se = res.bse.reindex(coefficients).tolist()
            fit = [float(res.nobs), res.ssr, res.rsquared, res.aic, res.bic, m.score]
            data[(name, "estimate")] = [float(x) for x in [*est, *fit]]
            data[(name, "se")] = [float(x) for x in se] + [math.nan] * len(stats)
        out = pd.DataFrame(data, index=index)
        out.columns = pd.MultiIndex.from_tuples(out.columns)
        return out

    # --- explain -----------------------------------------------------------------------

    def _context(self, k: int) -> Any:
        if k not in self._contexts:
            (ctx,) = _engine.make_contexts(
                self._moments,
                [k],
                self._ruleset,
                top=self._top,
                variants=self._variants,
                seed=self._seed,
                batch=self._engine.batch,
            )
            # The context of one size of this search: its sizes are all of them.
            self._contexts[k] = replace(ctx, sizes=self._sizes)
        return self._contexts[k]

    def explain(self, terms: Sequence[str | int | Term] | np.ndarray) -> Explanation:
        """Why a model is, or is not, in the list (design §10.3).

        Fits that one model from the moments and judges it as the search does:
        its size, the structural rules, then the data rules, the pivot test, the
        filter step and the fit, in the order the attrition counts them (design
        §7.2), then whether the keep step kept it.

        Parameters
        ----------
        terms : sequence
            The model's candidate terms, each a name (``"growth(hpi, lag=4)[t-2]"``),
            a position or a `ds.Term`, in any order. Required terms are the
            model's like any other: a model without one is rejected by its
            ``require``.

        Returns
        -------
        Explanation
            The model's status (``"finalist"``, ``"kept"``, ``"not kept"``,
            ``"rejected"``, ``"refit failed"``, ``"not searched"``), the rule or
            step that decided it and why, and its fit from the moments.

        Raises
        ------
        TypeError
            Terms that are not a list of names or positions.
        ValueError
            No term, a term that is not a candidate's, or a term given twice.
        """
        mom = self._moments
        if isinstance(terms, str) or not isinstance(terms, Sequence | np.ndarray):
            raise TypeError(
                f"explain takes a model's terms, a list of names or positions, not {terms!r}; "
                "one term is a list of one"
            )
        positions = [mom._position(t) for t in list(terms)]
        if not positions:
            raise ValueError(
                "explain takes a model of one term or more; the model of the constant and "
                "the fixed terms is table()'s reference row"
            )
        if len(set(positions)) != len(positions):
            twice = next(j for j in positions if positions.count(j) > 1)
            raise ValueError(f"a model holds each term once: {mom.terms[twice].name} twice")
        row = tuple(sorted(positions))
        names = tuple(mom.terms[j].name for j in row)
        rules = self._ruleset
        k = sum(1 for j in row if j not in set(rules.required))
        fit = mom.fit(list(row))
        rss = float(fit.rss) if fit.ok else math.nan
        K = len(row) + 1 + mom.f
        if fit.ok and mom.n > K:
            aic, bic = float(_criteria.aic(rss, mom.n, K)), float(_criteria.bic(rss, mom.n, K))
        else:
            aic = bic = math.nan

        def out(
            status: str,
            reason: str,
            *,
            by: str | None = None,
            rule: Any = None,
            score: float = math.nan,
        ) -> Explanation:
            entry = self._entry.get(row)
            family = None
            if entry is not None and self._ranking.family is not None:
                family = int(self._ranking.family[entry - 1])
            return Explanation(
                terms=names,
                k=k,
                status=status,
                rejected_by=by,
                rule=rule,
                reason=reason,
                score=score,
                rss=rss,
                aic=aic,
                bic=bic,
                rank=self._rank.get(row),
                entry=entry,
                family=family,
            )

        lo, hi = min(self._sizes), max(self._sizes)
        if k not in self._sizes:
            sizes = f"k = {lo}" if lo == hi else f"k = {lo} to {hi}"
            return out("not searched", f"it has {k} searched terms; the search covered {sizes}")
        structural = _rules.first_structural(rules, row)
        if structural is not None:
            rule, why = structural
            return out("rejected", why, by=rule.rule, rule=rule)
        ctx = self._context(k)
        label, batch = _engine.judge(self._engine.steps, row, ctx)
        if label is not None:
            rule, why = self._why(label, row, fit)
            return out("rejected", why, by=label, rule=rule)
        entry = self._entry.get(row)
        if entry is not None:
            score = float(self._ranking.score[entry - 1])
            rank = self._rank.get(row)
            family = None if self._ranking.family is None else int(self._ranking.family[entry - 1])
            if rank is not None:
                where = "" if family is None else f", family {family}'s best member"
                return out("finalist", f"finalist {rank}{where}, entry {entry}", score=score)
            if row in self._failed:
                where = "" if family is None else f"family {family}'s best member, "
                return out(
                    "refit failed",
                    f"{where}entry {entry}, but not a finalist: {self._failed[row]}",
                    score=score,
                )
            where = "" if family is None else f", a variant of family {family}"
            return out("kept", f"kept at entry {entry}{where}", score=score)
        score = float(batch.score[0])
        return out("not kept", self._not_kept(row, score), score=score)

    def _why(self, label: str, row: tuple[int, ...], fit: Any) -> tuple[Any, str]:
        """The rule behind a data rule's label, and a sentence with the numbers."""
        mom, rules = self._moments, self._ruleset
        names = [mom.terms[j].name for j in row]
        if label == "max_abs_corr":
            rule = next(r for r in rules.rules if isinstance(r, _rules.MaxAbsCorr))
            corr = rules._corr
            a, b = max(
                ((i, j) for i in range(len(row)) for j in range(i + 1, len(row))),
                key=lambda ij: corr[row[ij[0]], row[ij[1]]],
            )
            r = float(corr[row[a], row[b]])
            return rule, (
                f"{names[a]} and {names[b]} have a partial correlation of {r:.6g} in "
                f"absolute value, above max_abs_corr({rule.value:g})"
            )
        if label.startswith("custom:"):
            labels = [lb for lb in rules.labels if lb.startswith("custom:")]
            rule = rules.custom[labels.index(label)]
            return rule, f"the custom rule {rule.name} rejects it"
        if label == "collinear":
            if not fit.ok:
                pivot = np.asarray(fit.pivot, dtype=float)
                j = int(np.flatnonzero(~(pivot >= mom.tol))[0])
                return None, (
                    f"its terms are collinear: {names[j]}'s pivot, 1 - R² on the terms before "
                    f"it, is {pivot[j]:.3g}, below {mom.tol:g} (design §5.3)"
                )
            step = self._engine.steps["fit"]
            return None, f"the fit step {describe(step)} refuses it"
        if label == "max_vif":
            rule = next(r for r in rules.rules if isinstance(r, _rules.MaxVIF))
            idx = np.array([row], dtype=np.intp)
            std = ols(mom.G, mom.c, mom.s, mom.n, idx, mom.tol, ginv=True)
            vif = mom.n * np.diagonal(std.ginv[0])
            j = int(np.argmax(vif))
            return rule, f"{names[j]} has a VIF of {vif[j]:.6g}, above max_vif({rule.value:g})"
        if label == "signs":
            beta = np.asarray(fit.beta, dtype=float)
            for i, j in enumerate(row):
                s = int(rules.sign[j])
                if s and not beta[i] * s > 0:
                    term = mom.terms[j]
                    rule = _sign_rule(rules.rules, term)
                    source = "declared" if rule is None else "set by ds.sign"
                    return rule, (
                        f"{term.name} has a coefficient of {beta[i]:.6g}, against its "
                        f"expected sign {s:+d} ({source})"
                    )
        if label == "filter":
            step = self._engine.steps["filter"]
            return None, f"the filter step {describe(step)} rejects it"
        raise AssertionError(f"no reason for the label {label!r}")  # pragma: no cover

    def _not_kept(self, row: tuple[int, ...], score: float) -> str:
        head = f"it passes every rule, and scores {score:.6g}"
        tail = "" if self._complete else "; the search was interrupted, and may not have reached it"
        r = self._ranking
        keep = self._engine.steps["keep"]
        if r.family is not None:
            base = self._moments.terms
            key = frozenset(base[j].series for j in row)
            kept = {
                frozenset(base[j].series for j in idx): int(f)
                for idx, f in zip(r.idx, r.family.tolist(), strict=True)
            }
            top, variants = self._top, self._variants
            if isinstance(keep, Families):
                top = keep.top or top
                variants = keep.variants or variants
            if key in kept:
                return (
                    f"{head}, but family {kept[key]} keeps its best {variants} members, "
                    f"which score better{tail}"
                )
            return f"{head}, but its family is not among the best {top}{tail}"
        return f"{head}, but the keep step {describe(keep)} did not keep it{tail}"

    # --- the file ----------------------------------------------------------------------

    def _writable(self, what: str) -> None:
        if self._complete:
            return
        done, total = self._progress
        of = "" if total is None else f" of {total:,}"
        raise RuntimeError(
            f"the search was interrupted (Ctrl-C) after {done:,}{of} subsets: its result is "
            f"incomplete, and {what} (design §12); run the search again to the end"
        )

    def _sidecar(self) -> tuple[str, bytes, int]:
        rows = _audit.rows(self._ranking, self._rank)
        fmt, data = _audit.sidecar(rows)
        return fmt, data, len(rows)

    def _search_block(self, fmt: str, data: bytes, rows: int) -> dict[str, Any]:
        r = self._ranking
        return {
            "id": self._id,
            "method": self._inputs["method"],
            "inputs": _copy(self._inputs),
            "replayable": self._replayable,
            "n": int(r.n),
            "tau": {str(k): _audit.count(v) for k, v in r.tau.items()},
            "counts": {str(k): a.to_dict() for k, a in r.attrition.items()},
            "finalists": len(self._finalists),
            "results": {"format": fmt, "rows": rows, "sha256": _audit.sha256(data)},
        } | ({"refit_failed": [list(e.terms) for e in self._refit_errors]} if self._failed else {})

    def _modelset(
        self, n: Any, sidecar: tuple[str, bytes, int], full_results: str | None
    ) -> dm.ModelSet:
        count = _models(n)
        if not self._finalists:
            why = (
                "the refit of every family leader failed (res.refit_errors)"
                if self._failed
                else "no model passed the rules"
            )
            raise ValueError(f"the search has no finalist: {why}, so no file")
        chosen = self._finalists[:count]
        provenance = {"search": self._id, "data": self._fingerprint}
        models = [f.to_dazmodel(provenance=provenance) for f in chosen]
        the_set: dict[str, Any] = {
            "kind": "search",
            "entries": {
                m.id: {"rank": f.rank, "tie_group": f.rank}
                for m, f in zip(models, chosen, strict=True)
            },
            "search": self._search_block(*sidecar),
            "run": _copy(self._run),
        }
        if full_results is not None:
            the_set["full_results"] = full_results
        return dm.ModelSet(models, set=the_set)

    def to_modelset(self, n: int = 5) -> dm.ModelSet:
        """The `dazmodel` set `save` writes, without the sidecar's name (design §10.2).

        Parameters
        ----------
        n : int, default 5
            The finalists written, in rank order: at most `dazmodel`'s 1,000 a file,
            and all of them when there are fewer.

        Returns
        -------
        dazmodel.ModelSet
            The first `n` finalists named ``<target>-<rank>`` with ``provenance``
            ``producer``, ``search``, ``data`` and ``inference``, and a ``set``
            block: ``kind: "search"``, ``entries`` (``rank``, and ``tie_group``, a
            singleton per model in 0.1), ``search`` (the inputs and the id, n, τ_k,
            the counts and the sidecar's hash) and the unhashed ``run``.

        Raises
        ------
        RuntimeError
            An incomplete result (Ctrl-C).
        ValueError
            `n` below 1 or above 1,000, or no finalist.
        """
        self._writable("an incomplete search is not written")
        return self._modelset(n, self._sidecar(), None)

    def save(self, path: str | os.PathLike[str], n: int = 5) -> None:
        """Write the file and its sidecar (design §10.2, §10.3).

        The file is `to_modelset(n)` with ``set.full_results`` naming the sidecar,
        ``<name>.results.parquet`` when pyarrow is installed, else
        ``<name>.results.jsonl`` (``<name>`` the file's whole name, so
        ``x.json.results.jsonl``, #40), written beside it with the full kept list,
        whose SHA-256 ``set.search.results`` holds. Both are written to temporary
        files beside them and then moved into place, the sidecar first; a save that
        fails leaves the earlier file and sidecar as they were (#39). Nothing is
        written when the file would be refused (more than `dazmodel`'s 64 MiB).

        Parameters
        ----------
        path : str or os.PathLike
            The file's path, such as ``"default_rate_search.json"``.
        n : int, default 5
            The finalists written, in rank order, at most 1,000.

        Raises
        ------
        RuntimeError
            An incomplete result (Ctrl-C).
        ValueError
            `n` below 1 or above 1,000, or no finalist.
        dazmodel.ValidationError
            A file larger than `dazmodel` reads.
        IsADirectoryError
            `path` is a directory.
        OSError
            The file or the sidecar cannot be written; the earlier ones are kept.
        """
        self._writable("an incomplete search is not saved")
        if not isinstance(path, str | os.PathLike):
            raise TypeError(f"save takes a path, not {path!r}: the sidecar is written beside it")
        target = Path(path)
        if target.is_dir():
            raise IsADirectoryError(f"save writes a file, and {str(target)!r} is a directory")
        fmt, data, rows = self._sidecar()
        side = target.with_name(f"{target.name}.results.{fmt}")
        ms = self._modelset(n, (fmt, data, rows), side.name)
        buf = io.BytesIO()
        ms.save(buf)  # refuses a file dazmodel would not read, before anything is written
        _write_pair(side, data, target, buf.getvalue())


def _temporary(final: Path, data: bytes) -> Path:
    """`data` written and flushed to disk in a new file beside `final`, which it names."""
    for _ in range(100):
        tmp = final.with_name(f".{final.name}.{secrets.token_hex(6)}.tmp")
        try:
            handle = open(tmp, "xb")  # noqa: SIM115 - closed below, removed on failure
        except FileExistsError:  # pragma: no cover - 48 random bits taken
            continue
        try:
            with handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return tmp
    raise FileExistsError(f"no free temporary name beside {final}")  # pragma: no cover


def _write_pair(side: Path, side_data: bytes, target: Path, data: bytes) -> None:
    """Write the sidecar and the file together, or leave both as they were (#39).

    Both are written to temporaries in their directory first. Then the sidecar is
    moved into place (the earlier one kept aside) and the file after it; if the file
    cannot be moved, the earlier sidecar is put back. ``os.replace`` is atomic on one
    file system, so a reader sees the earlier file or the new one, whole.
    """
    tmp_side = _temporary(side, side_data)
    tmp_file: Path | None = None
    backup: Path | None = None
    try:
        tmp_file = _temporary(target, data)
        if side.exists():
            backup = _temporary(side, b"")
            os.replace(side, backup)
        try:
            os.replace(tmp_side, side)
            os.replace(tmp_file, target)
        except BaseException:
            if backup is not None:
                os.replace(backup, side)
                backup = None
            elif not tmp_side.exists():  # the new sidecar was moved into place
                side.unlink(missing_ok=True)
            raise
    finally:
        for leftover in (tmp_side, tmp_file, backup):
            if leftover is not None:
                leftover.unlink(missing_ok=True)


def _models(n: Any) -> int:
    if isinstance(n, bool) or not isinstance(n, int | np.integer):
        raise TypeError(f"n is the number of finalists written, an integer, not {n!r}")
    if not 1 <= n <= MAX_MODELS:
        raise ValueError(
            f"n is the number of finalists written, 1 to {MAX_MODELS:,} (dazmodel's limit "
            f"per file, design §10.2), not {n}"
        )
    return int(n)


def _sign_rule(rules: Sequence[Any], term: Any) -> Any:
    """The `ds.sign` rule that sets a term's sign: its form's, else its series'; or None."""
    signs = [r for r in rules if isinstance(r, _rules.Sign) and r.series == term.series]
    form = [r for r in signs if r.chain is not None and r.chain == term.chain]
    series = [r for r in signs if r.chain is None]
    return (form or series or [None])[0]


def _copy(x: Any) -> Any:
    if isinstance(x, Mapping):
        return {k: _copy(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_copy(v) for v in x]
    return x
