"""Block moments of a bound declaration and the fits that come from them (design §5.1).

`moments(space, df)` binds the declaration and standardises every column the search
reads: each of the fixed terms, the candidates and the target is shifted by its mean
on the sample and divided by its standard deviation (divisor n). The rows
``Z = [1, F̃, X̃, ỹ]`` are kept, one block per period; the augmented moments of a
union U of blocks are ``M_U = Z_Uᵀ Z_U``, the sum of its blocks' ``M_b``. From the
moments of the rows in use come the centred statistics

    G = M_xx - m_x m_xᵀ / n,   c = M_xy - m_x m_y / n,   s = M_yy - m_y² / n,

with the fixed terms partialled out by the Schur complement of their block (the
Frisch-Waugh algebra of the intercept). A fold (`Moments.restrict`) recentres on its
own rows' moments; it never downdates statistics centred on the whole sample (§5.4,
D3).
"""

from __future__ import annotations

import numbers
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from dazsubset._candidates import Candidates
from dazsubset._errors import CandidatesError
from dazsubset._fit import TOL, BatchFit, SubsetFit, check_tol, cholesky, inverse, ols, readonly
from dazsubset._space import Term, constant

if TYPE_CHECKING:
    import pandas as pd

    from dazsubset._space import BoundCandidates, Sample

__all__ = ["Moments", "moments"]


def moments(space: Candidates, df: pd.DataFrame, *, tol: float = TOL) -> Moments:
    """The block moments of a declaration's columns on its common sample (design §5.1).

    Parameters
    ----------
    space : Candidates
        The declaration. It is bound to `df` (`Candidates.bind`), so its refusals
        come through as `CandidatesError`.
    df : pandas.DataFrame
        The frame, indexed by period.
    tol : float, default 1e-8
        The pivot tolerance (design §5.3): the fixed terms are tested with it here,
        and the fits of these moments use it unless given their own.

    Returns
    -------
    Moments
        The block moments of ``[1, F, X, y]`` on the declaration's common sample,
        standardised, with the bound declaration as `Moments.bound`.

    Raises
    ------
    TypeError
        If `space` is not a `Candidates`, or `tol` is not a number.
    ValueError
        If `tol` is not a finite number above 0.
    CandidatesError
        If the binding refuses the frame, or a fixed term is collinear with the
        constant and the fixed terms before it on the sample, naming the term.
    """
    if not isinstance(space, Candidates):
        raise TypeError(
            f"moments takes a ds.Candidates declaration and a frame, not {type(space).__name__}"
        )
    tol = check_tol(tol)
    bound = space.bind(df)
    columns = np.column_stack(
        [
            bound.F.to_numpy(dtype=np.float64),
            bound.X.to_numpy(dtype=np.float64),
            bound.y.to_numpy(dtype=np.float64),
        ]
    )
    shift, scale, flat = _standardisation(columns)
    rows = np.column_stack([np.ones(len(columns)), (columns - shift) / scale])
    rows[:, 1:][:, flat] = 0.0  # constant up to rounding: exactly zero (#41)
    return Moments(bound, readonly(rows), readonly(shift), readonly(scale), None, tol)


def _standardisation(columns: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each column's mean and standard deviation (divisor n), and which are constant.

    A column constant on the sample up to rounding (`_space.constant`: a spread of at
    most 2^16 eps of its size, D37, #41) is shifted by its first value and not scaled,
    and the caller sets it to exactly zero, so the pivot test refuses every subset that
    holds it, where dividing by a standard deviation made of rounding would give it
    unit variance.
    """
    shift = columns.mean(axis=0)
    scale = columns.std(axis=0)
    flat = constant(columns)
    shift[flat] = columns[0, flat]
    scale[flat] = 1.0
    return shift, scale, flat


def _cross(rows: np.ndarray) -> np.ndarray:
    """``rowsᵀ rows``, made exactly symmetric."""
    M = rows.T @ rows
    return (M + M.T) / 2.0


class Moments:
    """The moments of a bound declaration's columns, on its sample or a union of its blocks.

    Built by `ds.moments(space, df)` for the common sample, and by `restrict` for a
    union of its blocks, such as a fold's training rows. The search scores every
    subset from `G`, `c` and `s` (design §5.1); nothing here reads the frame again.

    Attributes
    ----------
    bound : BoundCandidates
        The declaration bound to the frame: its terms, columns and sample.
    terms : tuple of Term
        The candidate terms, by position (``bound.terms``).
    fixed : tuple of Term
        The fixed terms (``bound.fixed``); the constant is implicit.
    target : Term
        The target through its chain.
    sample : Sample
        The common sample and the holdout.
    n : int
        The number of rows (periods) these statistics use.
    p : int
        The number of candidate terms.
    f : int
        The number of fixed terms.
    tol : float
        The pivot tolerance the fixed terms were tested with, and the fits' default.
    blocks : numpy.ndarray
        The positions in the sample (0 to ``sample.n - 1``) of the blocks used,
        ascending: every period for `ds.moments`, a union for `restrict`.
    shift, scale : numpy.ndarray
        Shape (f + p + 1,): what each column of ``[F, X, y]`` was shifted by and
        divided by, on the whole sample.
    rows : numpy.ndarray
        Shape (n, f + p + 2): the standardised rows ``[1, F̃, X̃, ỹ]`` of the blocks
        used.
    M : numpy.ndarray
        Shape (f + p + 2, f + p + 2): their augmented moments, the sum of the
        blocks' ``M_b``.
    G : numpy.ndarray
        Shape (p, p): the centred cross-products of the standardised candidates,
        with the fixed terms partialled out. Its diagonal is n on the whole sample
        without fixed terms.
    c : numpy.ndarray
        Shape (p,): the same between the candidates and the target.
    s : float
        The same for the target.

    Notes
    -----
    Every array is read-only. A fit's pivot is relative to the whole sample's
    variance, which on a fold is not the fold's own (design §5.3).
    """

    def __init__(
        self,
        bound: BoundCandidates,
        rows: np.ndarray,
        shift: np.ndarray,
        scale: np.ndarray,
        blocks: np.ndarray | None,
        tol: float,
    ) -> None:
        self._bound = bound
        self._all = rows
        self._shift = shift
        self._scale = scale
        self._tol = tol
        f, p = len(bound.fixed), len(bound.terms)
        self._f, self._p = f, p
        self._names = tuple(t.name for t in bound.terms)
        self._index = {name: j for j, name in enumerate(self._names)}
        if blocks is None:
            blocks = np.arange(rows.shape[0])
        self._blocks = readonly(blocks)
        self._rows = readonly(rows[blocks])
        n = len(blocks)
        self._n = n
        M = _cross(self._rows)
        self._M = readonly(M)

        # Centred statistics of [F, X, y] on these rows (design §5.1).
        m = M[0, 1:]
        C = M[1:, 1:] - np.outer(m, m) / n
        fx, X, y = slice(0, f), slice(f, f + p), f + p
        self._m = m
        if f:
            L, pivot, ok = cholesky(C[None, fx, fx], n, tol)
            if not ok[0]:
                self._refuse_fixed(pivot[0], tol, n == rows.shape[0])
            Linv = inverse(L)[0]
            W = Linv @ C[fx, X]
            w = Linv @ C[fx, y]
            G = C[X, X] - W.T @ W
            c = C[X, y] - W.T @ w
            s = C[y, y] - w @ w
        else:
            Linv, W, w = np.zeros((0, 0)), np.zeros((0, p)), np.zeros(0)
            G, c, s = C[X, X], C[X, y], C[y, y]
        self._Linv, self._W, self._w = Linv, W, w
        self._G = readonly((G + G.T) / 2.0)
        self._c = readonly(np.array(c))
        self._s = float(s)

    def _refuse_fixed(self, pivot: np.ndarray, tol: float, whole: bool) -> None:
        j = int(np.flatnonzero(~(pivot >= tol))[0])
        term = self._bound.fixed[j]
        before = "the constant" + (" and the fixed terms before it" if j else "")
        where = "on the sample" if whole else "on the blocks given"
        raise CandidatesError(
            f"the fixed term {term.name} is collinear with {before} {where}: its 1 - R² is "
            f"{pivot[j]:.3g}, below tol = {tol:g}, so the fixed terms cannot be partialled out",
            series=term.series,
        )

    # --- attributes ----------------------------------------------------------------------

    @property
    def bound(self) -> BoundCandidates:
        """The declaration bound to the frame."""
        return self._bound

    @property
    def terms(self) -> tuple[Term, ...]:
        """The candidate terms, by position."""
        return self._bound.terms

    @property
    def fixed(self) -> tuple[Term, ...]:
        """The fixed terms; the constant is implicit."""
        return self._bound.fixed

    @property
    def target(self) -> Term:
        """The target through its chain."""
        return self._bound.target

    @property
    def sample(self) -> Sample:
        """The common sample and the holdout."""
        return self._bound.sample

    @property
    def n(self) -> int:
        """The number of rows these statistics use."""
        return self._n

    @property
    def p(self) -> int:
        """The number of candidate terms."""
        return self._p

    @property
    def f(self) -> int:
        """The number of fixed terms."""
        return self._f

    @property
    def tol(self) -> float:
        """The pivot tolerance: the fixed terms' test and the fits' default."""
        return self._tol

    @property
    def blocks(self) -> np.ndarray:
        """The positions in the sample of the blocks used, ascending."""
        return self._blocks

    @property
    def shift(self) -> np.ndarray:
        """What each column of ``[F, X, y]`` was shifted by: its mean on the sample."""
        return self._shift

    @property
    def scale(self) -> np.ndarray:
        """What each column of ``[F, X, y]`` was divided by: its standard deviation."""
        return self._scale

    @property
    def rows(self) -> np.ndarray:
        """The standardised rows ``[1, F̃, X̃, ỹ]`` of the blocks used."""
        return self._rows

    @property
    def M(self) -> np.ndarray:
        """The augmented moments of the blocks used: the sum of their ``M_b``."""
        return self._M

    @property
    def G(self) -> np.ndarray:
        """The candidates' centred cross-products, the fixed terms partialled out."""
        return self._G

    @property
    def c(self) -> np.ndarray:
        """The candidates' centred cross-products with the target, the fixed terms out."""
        return self._c

    @property
    def s(self) -> float:
        """The target's centred sum of squares, the fixed terms partialled out."""
        return self._s

    def __repr__(self) -> str:
        whole = self._all.shape[0]
        of = "" if self._n == whole else f" of {whole} blocks"
        return f"<Moments {self.target.name}: {self._p} terms, {self._f} fixed, n={self._n}{of}>"

    # --- blocks ---------------------------------------------------------------------------

    def block(self, b: int) -> np.ndarray:
        """The moments ``M_b = z_b z_bᵀ`` of one block (period) of the sample.

        Parameters
        ----------
        b : int
            Its position in the sample, 0 to ``sample.n - 1``.

        Returns
        -------
        numpy.ndarray
            Shape (f + p + 2, f + p + 2).

        Raises
        ------
        TypeError
            A block that is not an integer.
        ValueError
            A block that is not a position in the sample.
        """
        N = self._all.shape[0]
        if isinstance(b, bool) or not isinstance(b, numbers.Integral):
            raise TypeError(f"a block is one position in the sample, an integer, not {b!r}")
        if not 0 <= b < N:
            raise ValueError(f"block {b} is not a position in the sample, 0 to {N - 1}")
        z = self._all[int(b)]
        return np.outer(z, z)

    def union(self, blocks: Any) -> np.ndarray:
        """The moments ``M_U`` of a union of blocks: the sum of their ``M_b``.

        Parameters
        ----------
        blocks
            Distinct positions in the sample (a sequence, array or range), a boolean
            mask of length ``sample.n``, or a slice. Positions refer to the whole
            sample, also on a restricted `Moments`.

        Returns
        -------
        numpy.ndarray
            Shape (f + p + 2, f + p + 2), computed from the rows.
        """
        return _cross(self._all[self._positions(blocks)])

    def restrict(self, blocks: Any) -> Moments:
        """The moments of a union of blocks, recentred on its own rows (design §5.4).

        A fold's training set (or test set) is a union of blocks; its fits come from
        its own centred statistics, computed from its own moments ``M_U`` with the
        fixed terms partialled out on its rows, never from the whole sample's
        statistics downdated. The rows keep the whole sample's standardisation.

        Parameters
        ----------
        blocks
            As `union` takes them.

        Returns
        -------
        Moments
            The moments of those blocks alone, centred on their own rows.

        Raises
        ------
        CandidatesError
            If a fixed term is collinear with the constant and the fixed terms
            before it on those rows, such as a dummy that is constant on them.
        """
        return Moments(
            self._bound, self._all, self._shift, self._scale, self._positions(blocks), self._tol
        )

    def _positions(self, blocks: Any) -> np.ndarray:
        N = self._all.shape[0]
        if isinstance(blocks, slice):
            positions = np.arange(N)[blocks]
        else:
            arr = np.asarray(blocks)
            if arr.ndim != 1:
                raise ValueError(
                    f"a union of blocks is a 1-D sequence of positions or a mask, not shape "
                    f"{arr.shape}"
                )
            if arr.size and arr.dtype == bool:
                if arr.shape != (N,):
                    raise ValueError(
                        f"a mask of blocks has one entry per period of the sample, {N}, not "
                        f"{arr.size}"
                    )
                positions = np.flatnonzero(arr)
            elif arr.size == 0 or np.issubdtype(arr.dtype, np.integer):
                positions = arr.astype(np.intp)
                bad = positions[(positions < 0) | (positions >= N)]
                if bad.size:
                    raise ValueError(
                        f"block {int(bad[0])} is not a position in the sample, 0 to {N - 1}"
                    )
                positions = np.sort(positions)
                twice = positions[1:][positions[1:] == positions[:-1]]
                if twice.size:
                    raise ValueError(f"a union holds each block once: block {int(twice[0])} twice")
            else:
                raise TypeError(
                    f"blocks are integer positions in the sample or a mask, not {arr.dtype} values"
                )
        if positions.size == 0:
            raise ValueError("a union of blocks holds at least one block")
        return positions

    # --- fits ---------------------------------------------------------------------------

    def fit(self, subset: Sequence[int | str | Term], *, tol: float | None = None) -> SubsetFit:
        """The OLS fit of one subset: the target on a constant, the fixed terms and its terms.

        Parameters
        ----------
        subset : sequence or 1-D array
            Distinct terms, each a position in `terms`, a term name or a `Term`, in
            the order they are factored. Empty for the model of the constant and the
            fixed terms.
        tol : float, optional
            The pivot tolerance; `self.tol` by default.

        Returns
        -------
        SubsetFit
            On the caller's scale; refused (``ok`` False, estimates NaN) when a
            pivot is below `tol`.

        Raises
        ------
        TypeError
            A subset that is not a sequence of positions or names.
        ValueError
            A term that is not a candidate's, or a term given twice.
        """
        if isinstance(subset, np.ndarray) and subset.ndim == 1:
            subset = subset.tolist()
        if isinstance(subset, str | Term) or not isinstance(subset, Sequence):
            raise TypeError(
                f"a subset is a sequence of terms (positions or names), not {subset!r}; "
                "one term is a list of one"
            )
        positions = [self._position(term) for term in subset]
        seen: dict[int, Any] = {}
        for term, j in zip(subset, positions, strict=True):
            if j in seen:
                raise ValueError(
                    f"a subset holds each term once: {self._names[j]} twice ({seen[j]!r}, {term!r})"
                )
            seen[j] = term
        idx = np.array(positions, dtype=np.intp).reshape(1, len(positions))
        return self._fit(idx, tol)[0]

    def _position(self, term: Any) -> int:
        if isinstance(term, Term):
            term = term.name
        if isinstance(term, str):
            if term not in self._index:
                raise ValueError(f"{term} is not a candidate term of these moments")
            return self._index[term]
        if isinstance(term, bool) or not isinstance(term, numbers.Integral):
            raise TypeError(f"a term is a position, a name or a Term, not {term!r}")
        if not 0 <= term < self._p:
            raise ValueError(f"position {term} is not a candidate term's, 0 to {self._p - 1}")
        return int(term)

    def fit_batch(self, idx: Any, *, tol: float | None = None) -> BatchFit:
        """The OLS fits of a batch of subsets of one size (design §5.1, §5.3).

        Parameters
        ----------
        idx : array_like of int
            Shape (B, k): one subset per row, as distinct positions in `terms`.
        tol : float, optional
            The pivot tolerance; `self.tol` by default.

        Returns
        -------
        BatchFit
            On the caller's scale; the rows with a pivot below `tol` refused.

        Raises
        ------
        TypeError
            Positions that are not integers.
        ValueError
            An array that is not 2-D, a position that is not a candidate's, or a row
            holding a term twice.
        """
        arr = np.asarray(idx)
        if arr.ndim != 2:
            raise ValueError(f"a batch of subsets is 2-D, (B, k), not shape {arr.shape}")
        if arr.size == 0:
            arr = arr.astype(np.intp)
        elif arr.dtype == bool or not np.issubdtype(arr.dtype, np.integer):
            raise TypeError(f"a batch of subsets holds integer positions, not {arr.dtype} values")
        bad = arr[(arr < 0) | (arr >= self._p)]
        if bad.size:
            raise ValueError(
                f"position {int(bad[0])} is not a candidate term's, 0 to {self._p - 1}"
            )
        if arr.shape[1] > 1:
            ordered = np.sort(arr, axis=1)
            rows, _ = np.nonzero(ordered[:, 1:] == ordered[:, :-1])
            if rows.size:
                r = int(rows[0])
                raise ValueError(
                    f"a subset holds each term once: row {r}, {arr[r].tolist()}, twice"
                )
        return self._fit(arr.astype(np.intp), tol)

    def _fit(self, idx: np.ndarray, tol: float | None) -> BatchFit:
        tol = self._tol if tol is None else check_tol(tol)
        n, f = self._n, self._f
        B, k = idx.shape
        std = ols(self._G, self._c, self._s, n, idx, tol)

        # Back to the caller's scale: y = shift_y + scale_y ỹ, each column likewise.
        sF, sX, sy = self._scale[:f], self._scale[f:-1], self._scale[-1]
        mF, mX, my = self._shift[:f], self._shift[f:-1], self._shift[-1]
        zF, zX, zy = self._m[:f], self._m[f:-1], self._m[-1]  # sums of the standardised rows
        bt = std.beta

        def dot(spec: str, a: np.ndarray, b: np.ndarray, length: int) -> np.ndarray:
            # A sum over no term is 0; einsum may read an empty operand (design D26).
            return np.einsum(spec, a, b) if length else np.zeros(B)

        if f:
            # The fixed terms' coefficients: C_FF⁻¹ (C_Fy - C_FX,S β̃) = L⁻ᵀ (w - W_S β̃).
            r = self._w[None, :]
            if k:
                r = r - np.einsum("fbk,bk->bf", self._W[:, idx], bt)
            gt = np.einsum("bf,fg->bg", np.broadcast_to(r, (B, f)), self._Linv)
        else:
            gt = np.zeros((B, 0))
        at = (zy - dot("bf,f->b", gt, zF, f) - dot("bk,bk->b", bt, zX[idx], k)) / n
        beta = bt * sy / sX[idx]
        gamma = gt * sy / sF
        alpha = my + sy * at - dot("bf,f->b", gamma, mF, f) - dot("bk,bk->b", beta, mX[idx], k)
        rss = std.rss * sy**2
        dof = n - k - 1 - f
        if dof > 0:
            sigma2 = rss / dof
            cov = sigma2[:, None, None] * std.ginv / (sX[idx][:, :, None] * sX[idx][:, None, :])
        else:
            sigma2 = np.full(B, np.nan)
            cov = np.full((B, k, k), np.nan)
        return BatchFit(
            idx=readonly(idx),
            names=self._names,
            ok=readonly(std.ok),
            pivot=readonly(std.pivot),
            alpha=readonly(alpha),
            gamma=readonly(gamma),
            beta=readonly(beta),
            rss=readonly(rss),
            sigma2=readonly(sigma2),
            cov=readonly(cov),
            n=n,
            f=f,
        )
