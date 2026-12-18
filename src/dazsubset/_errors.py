"""The errors `dazsubset` raises on purpose."""

from __future__ import annotations

__all__ = ["CandidatesError", "RefitError", "RuleError"]


class CandidatesError(ValueError):
    """A declaration or the frame it is bound to cannot give one common sample.

    Raised by `Candidates` for a declaration that is not valid, and by
    `Candidates.bind` for a frame it cannot read: no period index, a gap, a
    series the declaration names and the frame lacks, a chain outside its
    domain on the sample, a holdout that leaves no period.

    Parameters
    ----------
    message
        What is wrong, naming the series and the period where there are
        ones.
    series
        The series at fault, when there is one.
    period
        The period of the first value at fault, as text (``"2025Q4"``),
        when there is one.

    Attributes
    ----------
    series : str or None
    period : str or None
    """

    def __init__(self, message: str, *, series: str | None = None, period: str | None = None):
        super().__init__(message)
        self.series = series
        self.period = period


class RuleError(ValueError):
    """A rule that is not valid, or that cannot hold on the candidates it is given.

    Raised by the rule constructors (`ds.require`, `ds.max_vif`, ...) and
    `ds.rule_from_dict` for a value that is not valid, and by a search for
    rules that name what the candidates lack, contradict each other, or put
    a sign on a series that may enter a model more than once (design §7.2).

    Parameters
    ----------
    message
        What is wrong, naming the rule and the series or term at fault.
    series
        The series or term at fault, when there is one.

    Attributes
    ----------
    series : str or None
    """

    def __init__(self, message: str, *, series: str | None = None):
        super().__init__(message)
        self.series = series


class RefitError(RuntimeError):
    """A finalist's refit is not the model the search scored (design §10.1).

    statsmodels' RSS of the refit and the stage-1 RSS from the moments differ by
    more than a relative 1e-8, or than the rounding the stage-1 RSS carries on its
    own scale when that is larger (D36): a standing check of the engines against
    statsmodels. Or the RSS agree, but `dm.from_statsmodels` cannot rebuild the
    refit's fitted values from the frame to its 1e-10 (#42). Where the refit's raw
    design is well conditioned it is a fault in `dazsubset`, not in the data, so it
    is not a `ValueError`; where it is not, the message says to centre or rescale
    the series, which the moments, standardised, did not need. `ds.search` records
    it on the result (``refit_errors``) and goes on; `ds.finalists` raises it.

    Parameters
    ----------
    message
        Both values and the model's terms.
    refit
        The refit's RSS, statsmodels' ``ssr``.
    stage1
        The RSS of the same model fitted from the moments.
    terms
        The model's candidate terms, by name.

    Attributes
    ----------
    refit, stage1 : float
    terms : tuple of str
    """

    def __init__(self, message: str, *, refit: float, stage1: float, terms: tuple[str, ...]):
        super().__init__(message)
        self.refit = refit
        self.stage1 = stage1
        self.terms = terms
