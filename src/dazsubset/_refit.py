"""The finalists' refit and export (design §10.1, D31).

Stage 1 chooses subsets and never supplies numbers to the file. Each finalist is
refitted here by statsmodels OLS on the raw columns of the common sample, holdout
excluded (the bound `X`, `y` and `F`, built by `dazmodel`'s chains and the terms'
lags), with HAC errors and ``maxlags = floor(4 (n/100)^(2/9))`` or the caller's
value. Its RSS must equal the OLS fit of the same subset from the moments to a
relative `RSS_TOL`, or to the rounding that RSS carries on its own scale when that
is larger (`RSS_ROUNDING`, D36, #28), or `RefitError` names both. Its covariance is symmetrised,
``(C + C')/2``, since statsmodels' HAC sandwich is symmetric only to rounding
(D35, #29). It is then exported by `dm.from_statsmodels` with the raw frame, whose
parity check rebuilds every column from the levels, and `dazsubset` adds
``inputs.<series>.expected_sign``, ``fit.score`` and ``provenance``.

The target is handed to statsmodels as the search binds it, not centred (D31):
the model written is the fit of that column, which `from_statsmodels` checks
against the frame through the target chain and `to_statsmodels` gives back.
"""

from __future__ import annotations

import copy
import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import dazmodel as dm
import numpy as np
import pandas as pd

from dazsubset import _criteria, _rules
from dazsubset._engine import Ranking
from dazsubset._errors import RefitError
from dazsubset._moments import Moments

if TYPE_CHECKING:
    from statsmodels.regression.linear_model import RegressionResultsWrapper

    from dazsubset._rules import Rule

__all__ = [
    "INFERENCE",
    "RAW_CONDITION",
    "RSS_ROUNDING",
    "RSS_TOL",
    "Finalist",
    "check_rss",
    "finalists",
    "newey_west",
    "refits",
    "rounding_scale",
]

RSS_TOL = 1e-8
"""The refit's RSS equals the stage-1 RSS to this relative difference (design §10.1)."""

RSS_ROUNDING = 1e-13
"""The rounding of the stage-1 RSS the check allows, per unit of `rounding_scale` (D36).

The RSS from the moments is a quadratic form in moments whose entries are rounded on
the scale of ``n`` (the rows are standardised), so it carries an absolute error of
about ``eps TSS (1 + |b|_1)^2``, ``b`` the fit's standardised coefficients, whatever
its own size: a fixed share of the total sum of squares when R² is near 1 (#28), and
far more than a relative 1e-8 for a nearly collinear subset whose coefficients
offset. In 13,452 fits where a relative 1e-8 failed 1,057, the difference was at
most 1.7 eps of that scale; 1e-13 is 450 eps.
"""

INFERENCE = "post_selection_naive"
"""``provenance.inference`` of every model written (design §8.3, dazmodel §5.5)."""

# provenance keys dazsubset writes and a caller may not change.
_OWN = ("producer", "inference")


def newey_west(n: int) -> int:
    """HAC lags by the Newey-West rule of thumb, ``floor(4 (n/100)^(2/9))``, `dazflow`'s."""
    return math.floor(4 * (n / 100) ** (2 / 9))


RAW_CONDITION = RSS_TOL / float(np.finfo(np.float64).eps)
"""The raw design's condition number above which a failed refit is put down to its scale.

statsmodels fits the raw columns, accurate to about ``condition * eps``; above
``RSS_TOL / eps`` (about 4.5e7) that exceeds the RSS check's relative 1e-8, so a
failure there is the columns' scale, not a fault (#42).
"""

_RESCALE = (
    "statsmodels fits the raw columns, which are badly scaled for it (a column far "
    "from zero for its spread, or of a size far from the others'), though the search "
    "scored them right standardised; centre or rescale the series (#42)"
)


def check_rss(
    refit: float,
    stage1: float,
    terms: tuple[str, ...],
    *,
    rounding: float,
    condition: float = 1.0,
) -> None:
    """Refuse a refit whose RSS is not the stage-1 RSS (design §10.1, D36).

    The two may differ by ``max(RSS_TOL * stage1, RSS_ROUNDING * rounding)``,
    `rounding` being `rounding_scale` of the subset: a relative 1e-8 of the RSS,
    unless the rounding of the moments' RSS on its own scale is larger. Passes at
    equality, as the rules' thresholds do (D29); NaN never passes. The message says
    why: the raw columns' scale when their `condition` number is above
    `RAW_CONDITION`, otherwise a fault to report.
    """
    refit, stage1, rounding = float(refit), float(stage1), float(rounding)
    limit = max(RSS_TOL * abs(stage1), RSS_ROUNDING * abs(rounding))
    if abs(refit - stage1) <= limit:
        return
    if condition > RAW_CONDITION:
        why = f"its raw design's condition number is {condition:.3g}: {_RESCALE}"
    else:
        why = "please report it"
    raise RefitError(
        f"the refit of [{', '.join(terms)}] is not the model the search scored: statsmodels' "
        f"RSS is {refit!r} and the RSS from the moments {stage1!r}, which differ by more than "
        f"{limit!r}, the larger of a relative {RSS_TOL:g} and {RSS_ROUNDING:g} times "
        f"TSS (1 + |b|_1)^2 = {rounding!r}, the rounding of the moments (design §10.1, "
        f"D36); {why}",
        refit=refit,
        stage1=stage1,
        terms=tuple(terms),
    )


def rounding_scale(moments: Moments, fit: Any) -> float:
    """``TSS (1 + |b|_1)^2``: the scale of the rounding of a fit's RSS from the moments.

    TSS is the target's total sum of squares on the sample, ``n s_y^2``, and ``b`` the
    fit's fixed and searched coefficients standardised, ``coef_j s_j / s_y`` (D36).
    """
    scale = np.asarray(moments.scale, dtype=np.float64)
    f = len(fit.gamma)
    sy = scale[-1]
    b = np.abs(np.asarray(fit.gamma)) * scale[:f] / sy
    b = np.concatenate([b, np.abs(np.asarray(fit.beta)) * scale[f + np.asarray(fit.subset)] / sy])
    return float(moments.n * sy**2 * (1.0 + float(np.sum(b))) ** 2)


def stage1_fit(moments: Moments, idx: tuple[int, ...]) -> Any:
    """The subset's OLS fit from the moments; a collinear one is a `ValueError`."""
    fit = moments.fit(list(idx))
    if not fit.ok:
        raise ValueError(
            f"[{', '.join(fit.terms)}] is collinear (design §5.3): the fit from the moments "
            "refuses it, so it has no refit"
        )
    return fit


def stage1_rss(moments: Moments, idx: tuple[int, ...]) -> float:
    """The RSS of the subset's OLS fit from the moments, on the caller's scale."""
    return float(stage1_fit(moments, idx).rss)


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
        relative 1e-8, or to its own rounding when that is larger (D36).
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

    def to_statsmodels(self) -> RegressionResultsWrapper:
        """The refit: statsmodels' OLS results with HAC errors, on the common sample.

        The design matrix is ``const``, the fixed terms and the finalist's terms, named
        as the search names them and indexed by the sample's periods. Its
        ``cov_params()`` is statsmodels' made symmetric, ``(C + C')/2``, the matrix
        the file holds (design §10.1, D35).

        Returns
        -------
        statsmodels.regression.linear_model.RegressionResultsWrapper
            A deep copy on each call (#54), so changing it changes neither the
            finalist nor what `ds.SearchResult.compare` shows.
        """
        return copy.deepcopy(self._result)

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

        Raises
        ------
        TypeError
            A `provenance` that is not a mapping.
        ValueError
            A `provenance` key that is `dazsubset`'s to write (``producer``, ``inference``).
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
    mom: Moments,
    df: pd.DataFrame,
    ranking: Ranking,
    *,
    rules: Sequence[Rule] | None = None,
    maxlags: int | None = None,
) -> tuple[Finalist, ...]:
    """Refit each entry of a ranking with statsmodels and export it (design §10.1).

    Parameters
    ----------
    mom : Moments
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
        The first entry whose refit's RSS is not the stage-1 RSS to a relative
        1e-8, or to ``1e-13 TSS (1 + |b|_1)^2`` when that is larger (D36), or whose
        fitted values `dm.from_statsmodels` cannot rebuild from the frame to its
        1e-10 (#42); `ds.search` goes on past such an entry instead.
    ValueError
        A ranking of other moments, a model with no residual degree of freedom, a
        collinear subset, or `maxlags` below 0.
    dazmodel.ValidationError, dazmodel.InputError
        A frame that does not reproduce the bound columns, from
        `dm.from_statsmodels`.
    TypeError
        A `mom` that is not `ds.Moments`, a `ranking` that is not a `Ranking`, a
        `df` that is not a DataFrame, or a `maxlags` that is not an integer.
    """
    if not isinstance(mom, Moments):
        raise TypeError(f"finalists refits from ds.Moments (ds.moments(space, df)), not {mom!r}")
    if not isinstance(ranking, Ranking):
        raise TypeError(f"finalists refits the entries of a Ranking (an engine's), not {ranking!r}")
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"df is the pandas DataFrame the moments were bound from, not {type(df).__name__}"
        )
    done, failed = refits(mom, df, ranking, rules=rules, maxlags=maxlags)
    if failed:
        raise failed[0]
    return done


def refits(
    mom: Moments,
    df: pd.DataFrame,
    ranking: Ranking,
    *,
    rules: Any = None,
    maxlags: int | None = None,
) -> tuple[tuple[Finalist, ...], tuple[RefitError, ...]]:
    """`finalists`, going on past a refit that fails (#42): the finalists and the failures.

    The finalists are ranked 1, 2, ... in the ranking's order among those whose refit
    passed; each failure is the `RefitError` of an entry, in the ranking's order.
    """
    bound = mom.bound
    lags = _maxlags(maxlags, mom.n)
    names = [t.name for t in mom.terms]
    for i, idx in enumerate(ranking.idx):
        if any(not 0 <= j < len(names) for j in idx) or tuple(names[j] for j in idx) != tuple(
            ranking.terms[i]
        ):
            raise ValueError(
                f"the ranking is not of these moments: its entry {i + 1}, "
                f"[{', '.join(ranking.terms[i])}], is not a subset of their terms"
            )
    sizes = sorted({int(k) for k in ranking.k})
    sign = _rules.ruleset(rules, mom, sizes).sign
    y, F, X = bound.y, bound.F, bound.X
    target = {"series": bound.target.series, "chain": [dict(o) for o in bound.target.chain]}
    out: list[Finalist] = []
    failed: list[RefitError] = []
    for i, idx in enumerate(ranking.idx):
        _criteria.parameters(len(idx), mom)
        terms = tuple(ranking.terms[i])
        stage1 = stage1_rss(mom, idx)  # the fit again: tests move this one alone
        rounding = rounding_scale(mom, stage1_fit(mom, idx))
        result = _ols(y, F, X.iloc[:, list(idx)], lags)
        rank = len(out) + 1
        try:
            check_rss(
                result.ssr,
                stage1,
                terms,
                rounding=rounding,
                condition=float(result.condition_number),
            )
            model = _export(
                result,
                df,
                bound,
                idx,
                target,
                name=f"{bound.target.series}-{rank}",
                score=float(ranking.score[i]),
                sign=sign,
                stage1=stage1,
                terms=terms,
            )
        except RefitError as err:
            failed.append(err)
            continue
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
    return tuple(out), tuple(failed)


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
    stage1: float,
    terms: tuple[str, ...],
) -> dm.Model:
    """`dm.from_statsmodels` of the refit, with the annotations `dazsubset` writes.

    Its parity check failing on the fitted values alone, the columns having been
    rebuilt from the frame, is a `RefitError` (#42): the raw columns' rounding, not
    another frame, which fails on a column.
    """
    from dazsubset import __version__

    chosen = [bound.terms[j] for j in idx]
    mapping = {"const": {"type": "const"}}
    mapping |= {t.name: t.to_dazmodel() for t in [*bound.fixed, *chosen]}
    try:
        model = dm.from_statsmodels(result, name=name, data=df, target=target, terms=mapping)
    except dm.ValidationError as err:
        if not all(
            pointer == "/spec/terms" and message.startswith("the fitted values rebuilt")
            for pointer, message in err.problems
        ):
            raise
        raise RefitError(
            f"the refit of [{', '.join(terms)}] passes the RSS check, but dazmodel's parity "
            f"check cannot rebuild its fitted values from the frame to 1e-10 (dazmodel "
            f"§10.1: {err.problems[0][1]}): its raw design's condition number is "
            f"{float(result.condition_number):.3g}; {_RESCALE}",
            refit=float(result.ssr),
            stage1=float(stage1),
            terms=tuple(terms),
        ) from err
    entry = model.to_dict()
    inputs = entry.setdefault("inputs", {})
    for j, term in zip(idx, chosen, strict=True):
        inputs.setdefault(term.series, {})["expected_sign"] = int(sign[j])
    entry["fit"]["score"] = score
    entry["provenance"] = {"producer": f"dazsubset {__version__}", "inference": INFERENCE}
    return dm.Model.from_dict(entry)
