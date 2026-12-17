"""The finalists' refit and export (design §10.1, D31).

Stage 1 chooses subsets and never supplies numbers to the file. Each finalist is
refitted here by statsmodels OLS on the raw columns of the common sample, holdout
excluded (the bound `X`, `y` and `F`, built by `dazmodel`'s chains and the terms'
lags), with HAC errors and ``maxlags = floor(4 (n/100)^(2/9))`` or the caller's
value. Its RSS must equal the OLS fit of the same subset from the moments to a
relative `RSS_TOL`, or `RefitError` names both. Its covariance is symmetrised,
``(C + C')/2``, since statsmodels' HAC sandwich is symmetric only to rounding
(D35, #29). It is then exported by `dm.from_statsmodels` with the raw frame, whose
parity check rebuilds every column from the levels, and `dazsubset` adds
``inputs.<series>.expected_sign``, ``fit.score`` and ``provenance``.

The target is handed to statsmodels as the search binds it, not centred (D31):
the model written is the fit of that column, which `from_statsmodels` checks
against the frame through the target chain and `to_statsmodels` gives back.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import dazmodel as dm
import numpy as np
import pandas as pd

from dazsubset import _criteria, _rules
from dazsubset._engine import Ranking
from dazsubset._errors import RefitError
from dazsubset._moments import Moments

__all__ = ["INFERENCE", "RSS_TOL", "Finalist", "check_rss", "finalists", "newey_west"]

RSS_TOL = 1e-8
"""The refit's RSS equals the stage-1 RSS to this relative difference (design §10.1)."""

INFERENCE = "post_selection_naive"
"""``provenance.inference`` of every model written (design §8.3, dazmodel §5.5)."""

# provenance keys dazsubset writes and a caller may not change.
_OWN = ("producer", "inference")


def newey_west(n: int) -> int:
    """HAC lags by the Newey-West rule of thumb, ``floor(4 (n/100)^(2/9))``, `dazflow`'s."""
    return math.floor(4 * (n / 100) ** (2 / 9))


def check_rss(refit: float, stage1: float, terms: tuple[str, ...]) -> None:
    """Refuse a refit whose RSS is not the stage-1 RSS to a relative `RSS_TOL`.

    Passes at equality, ``|refit - stage1| == RSS_TOL * stage1``, as the rules'
    thresholds do (D29); NaN never passes.
    """
    refit, stage1 = float(refit), float(stage1)
    if abs(refit - stage1) <= RSS_TOL * abs(stage1):
        return
    raise RefitError(
        f"the refit of [{', '.join(terms)}] is not the model the search scored: statsmodels' "
        f"RSS is {refit!r} and the RSS from the moments {stage1!r}, which differ by more than "
        f"a relative {RSS_TOL:g} (design §10.1); please report it",
        refit=refit,
        stage1=stage1,
        terms=tuple(terms),
    )


def stage1_rss(moments: Moments, idx: tuple[int, ...]) -> float:
    """The RSS of the subset's OLS fit from the moments, on the caller's scale."""
    fit = moments.fit(list(idx))
    if not fit.ok:
        raise ValueError(
            f"[{', '.join(fit.terms)}] is collinear (design §5.3): the fit from the moments "
            "refuses it, so it has no refit"
        )
    return float(fit.rss)


def _maxlags(value: Any, n: int) -> int:
    if value is None:
        return newey_west(n)
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"maxlags is an integer of at least 0 or None, not {value!r}")
    if value < 0:
        raise ValueError(f"maxlags is an integer of at least 0 or None, not {value!r}")
    return int(value)


@dataclass(frozen=True, eq=False)
class Finalist:
    """One finalist: a ranked subset refitted by statsmodels and exported (design §10.1).

    Built by `finalists`.

    Attributes
    ----------
    rank : int
        Its 1-based rank among the finalists, the rank `dazmodel` writes.
    idx : tuple of int
        Its terms' positions in `Moments.terms`, ascending, required terms included.
    terms : tuple of str
        Their names.
    k : int
        Its size: searched terms, the required ones not counted.
    score : float
        Its stage-1 score, the ranking's criterion (EBIC by default).
    family : int or None
        Its family, the 1-based rank of the family's best member; None from a
        ranking without families.
    rss : float
        The RSS of its OLS fit from the moments, which the refit's equals to a
        relative 1e-8.
    maxlags : int
        The HAC lags of the refit.
    """

    rank: int
    idx: tuple[int, ...]
    terms: tuple[str, ...]
    k: int
    score: float
    family: int | None
    rss: float
    maxlags: int
    _result: Any = field(repr=False)
    _model: dm.Model = field(repr=False)

    def to_statsmodels(self) -> Any:
        """The refit: statsmodels' OLS results with HAC errors, on the common sample.

        The design matrix is ``const``, the fixed terms and the finalist's terms, named
        as the search names them and indexed by the sample's periods. Its
        ``cov_params()`` is statsmodels' made symmetric, ``(C + C')/2``, the matrix
        the file holds (design §10.1, D35). The same object is returned on each call.
        """
        return self._result

    def to_dazmodel(
        self, name: str | None = None, *, provenance: Mapping[str, Any] | None = None
    ) -> dm.Model:
        """The finalist as a `dazmodel` model (design §10.1).

        Parameters
        ----------
        name : str, optional
            The model's name; ``<target>-<rank>`` by default (``default_rate-1``,
            design §10.2). The name is not in the model's id.
        provenance : mapping, optional
            More ``provenance`` keys, such as ``search`` and ``data`` (design
            §10.2). ``producer`` and ``inference`` are `dazsubset`'s.

        Returns
        -------
        dazmodel.Model
            The export of `to_statsmodels` by `dm.from_statsmodels`, with
            ``inputs.<series>.expected_sign`` for each candidate series it holds,
            ``fit.score`` and ``provenance.producer`` and ``inference``
            (``"post_selection_naive"``).
        """
        if name is None and provenance is None:
            return self._model
        entry = self._model.to_dict()
        if name is not None:
            entry["name"] = name
        if provenance is not None:
            if not isinstance(provenance, Mapping):
                raise TypeError(f"provenance is a mapping of keys to values, not {provenance!r}")
            for key in _OWN:
                if key in provenance:
                    raise ValueError(
                        f"provenance.{key} is dazsubset's to write (design §10.2), not the caller's"
                    )
            entry["provenance"] = {**entry["provenance"], **provenance}
        return dm.Model.from_dict(entry)

    def __repr__(self) -> str:
        return (
            f"<Finalist {self.rank} [{', '.join(self.terms)}]: score={self.score:.6g}, "
            f"rss={self.rss:.6g}, HAC maxlags={self.maxlags}>"
        )


def finalists(
    moments: Moments,
    df: pd.DataFrame,
    ranking: Ranking,
    *,
    rules: Any = None,
    maxlags: int | None = None,
) -> tuple[Finalist, ...]:
    """Refit each entry of a ranking with statsmodels and export it (design §10.1).

    Parameters
    ----------
    moments : Moments
        The moments the ranking was searched on (`ds.moments(space, df)`).
    df : pandas.DataFrame
        The frame they were bound from, in levels: `dm.from_statsmodels` rebuilds
        every column from it and refuses the export unless it reproduces the fit.
    ranking : Ranking
        The entries to refit, in rank order; ``ranking.leaders()`` gives the
        finalists of design §8.2, the best member of each family.
    rules : list of Rule, optional
        The rules the search was given, for the expected signs they set over the
        declaration's (design §7.1).
    maxlags : int, optional
        The HAC lags; ``floor(4 (n/100)^(2/9))`` by default, `dazflow`'s rule.

    Returns
    -------
    tuple of Finalist
        One per entry, ranked 1, 2, ... in the ranking's order.

    Raises
    ------
    RefitError
        A refit whose RSS is not the stage-1 RSS to a relative 1e-8.
    ValueError
        A ranking of other moments, a model with no residual degree of freedom, a
        collinear subset, or `maxlags` below 0.
    dazmodel.ValidationError, dazmodel.InputError
        A frame that does not reproduce the bound columns, from
        `dm.from_statsmodels`.
    """
    if not isinstance(moments, Moments):
        raise TypeError(
            f"finalists refits from ds.Moments (ds.moments(space, df)), not {moments!r}"
        )
    if not isinstance(ranking, Ranking):
        raise TypeError(f"finalists refits the entries of a Ranking (an engine's), not {ranking!r}")
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"df is the pandas DataFrame the moments were bound from, not {type(df).__name__}"
        )
    bound = moments.bound
    lags = _maxlags(maxlags, moments.n)
    names = [t.name for t in moments.terms]
    for i, idx in enumerate(ranking.idx):
        if any(not 0 <= j < len(names) for j in idx) or tuple(names[j] for j in idx) != tuple(
            ranking.terms[i]
        ):
            raise ValueError(
                f"the ranking is not of these moments: its entry {i + 1}, "
                f"[{', '.join(ranking.terms[i])}], is not a subset of their terms"
            )
    sizes = sorted({int(k) for k in ranking.k})
    sign = _rules.ruleset(rules, moments, sizes).sign
    y, F, X = bound.y, bound.F, bound.X
    target = {"series": bound.target.series, "chain": [dict(o) for o in bound.target.chain]}
    out = []
    for i, idx in enumerate(ranking.idx):
        _criteria.parameters(len(idx), moments)
        terms = tuple(ranking.terms[i])
        stage1 = stage1_rss(moments, idx)
        result = _ols(y, F, X.iloc[:, list(idx)], lags)
        check_rss(result.ssr, stage1, terms)
        rank = i + 1
        model = _export(
            result,
            df,
            bound,
            idx,
            target,
            name=f"{bound.target.series}-{rank}",
            score=float(ranking.score[i]),
            sign=sign,
        )
        family = None if ranking.family is None else int(ranking.family[i])
        out.append(
            Finalist(
                rank=rank,
                idx=tuple(int(j) for j in idx),
                terms=terms,
                k=int(ranking.k[i]),
                score=float(ranking.score[i]),
                family=family,
                rss=stage1,
                maxlags=lags,
                _result=result,
                _model=model,
            )
        )
    return tuple(out)


def _ols(y: pd.Series, F: pd.DataFrame, X: pd.DataFrame, maxlags: int) -> Any:
    """statsmodels OLS of `y` on a constant, `F` and `X`, with HAC errors."""
    from statsmodels.regression.linear_model import OLS

    exog = pd.concat([F, X], axis=1)
    exog.insert(0, "const", 1.0)  # not sm.add_constant, which skips a constant column
    result = OLS(y, exog).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    _symmetrise(result)
    return result


def _symmetrise(result: Any) -> None:
    """Replace the refit's covariance by ``(C + C')/2``, in place (design §10.1, D35).

    statsmodels' HAC sandwich ``H^-1 S H^-1`` is symmetric only to rounding, which can
    exceed `dazmodel`'s 1e-10 of ``sqrt(|Cii Cjj|)`` (dazmodel §5.3) when a coefficient
    is nearly collinear with another (#29). The mean of the matrix and its transpose
    is exactly symmetric, keeps the diagonal, so the standard errors, and moves each
    entry by at most ``|Cij - Cji|/2``. statsmodels' ``cov_params()`` reads
    ``cov_params_default`` of the results the wrapper holds, which its robust
    covariances set; `dm.from_statsmodels` and `to_statsmodels` then see one matrix.
    """
    inner = result._results
    cov = np.asarray(inner.cov_params_default, dtype=np.float64)
    inner.cov_params_default = (cov + cov.T) / 2


def _export(
    result: Any,
    df: pd.DataFrame,
    bound: Any,
    idx: Sequence[int],
    target: dict[str, Any],
    *,
    name: str,
    score: float,
    sign: Any,
) -> dm.Model:
    """`dm.from_statsmodels` of the refit, with the annotations `dazsubset` writes."""
    from dazsubset import __version__

    chosen = [bound.terms[j] for j in idx]
    terms = {"const": {"type": "const"}}
    terms |= {t.name: t.to_dazmodel() for t in [*bound.fixed, *chosen]}
    model = dm.from_statsmodels(result, name=name, data=df, target=target, terms=terms)
    entry = model.to_dict()
    inputs = entry.setdefault("inputs", {})
    for j, term in zip(idx, chosen, strict=True):
        inputs.setdefault(term.series, {})["expected_sign"] = int(sign[j])
    entry["fit"]["score"] = score
    entry["provenance"] = {"producer": f"dazsubset {__version__}", "inference": INFERENCE}
    return dm.Model.from_dict(entry)
