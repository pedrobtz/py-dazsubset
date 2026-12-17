"""The errors `dazsubset` raises on purpose."""

__all__ = ["CandidatesError", "RuleError"]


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
