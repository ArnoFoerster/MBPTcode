"""How an interpolated (ISDF) factorization changes along a nuclear direction,
for the analytic Hessian: derivatives of the FIT alone.

An ISDF factorization is a smooth, explicit function of the nuclei once its
conventions are frozen (interpolation points on frames that turn with the
molecule, pair layout, pivot selection): collocation X(R), fit M(R), metric
V(R). A Hessian reads, along a direction v, the change of these factors at
fixed orbital coefficients and the change of the fit's own force at fixed
adjoints. Both are taken here as a central difference of the forward fit and
of its reverse pass at four nearby geometries,

    f' = [8 (f(h/2) - f(-h/2)) - (f(h) - f(-h))] / (6 h)  +  O(h^4),

with everything that is not the fit held: the orbital coefficients, the
densities, the adjoints. No mean field, screening, quasiparticle equation or
excitation is solved at a displaced geometry, so nothing has to converge or be
followed there; those responses are analytic (`hessian_engine`). The accuracy
is set by the fit's own rounding over h; a force whose two steps disagree by
more than ISDF_FIT_DERIVATIVE_TOL is flagged (`DisplacedFits.force`).

`InterpolatedExchange` is the mean field's exchange on displaced fits
(`fitted_mean_field.InterpolatedKohnShamPieces` sets it beside the
density-fitted Coulomb term;
`exchange_derivatives.separate_exchange_derivatives` takes its share of the
mean field's own Hessian). One rank.
"""
import copy
from types import SimpleNamespace

import numpy as np

from src.Base.factorization.distributed_isdf_jk import scf_pair_layout
from src.Base.factorization.isdf_jk import reference_frames
from src.Base.geometry.geometry import displaced
from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (ISDF_FIT_DERIVATIVE_STEP,
                                         ISDF_FIT_DERIVATIVE_TOL)
from src.Base.utils.parallel.mpi_grid import current_comm
from src.gradients.isdf_derivatives import (isdf_exchange_skeleton,
                                            require_fitted_coulomb)

#: The displacements of the difference in units of the step.
NODES = (1.0, -1.0, 0.5, -0.5)


class HessianFitDifference(RuntimeWarning):
    """The two steps of the interpolation's force difference disagree."""


def one_rank(what):
    comm = current_comm()
    if comm is not None and comm.Get_size() > 1:
        raise NotImplementedError(f'{what} runs on one rank')


class DisplacedFits:
    """`build(mol)` at the four geometries of the difference along v
    (natm, 3), and the derivative of anything computed from them.

    The step is ISDF_FIT_DERIVATIVE_STEP Bohr on the atom that moves most, so
    a normal mode and a Cartesian coordinate are differenced alike."""

    def __init__(self, mol, v, build):
        v = np.asarray(v, float).reshape(mol.natm, 3)
        largest = np.linalg.norm(v, axis=1).max()
        if largest == 0.0:
            raise ValueError('DisplacedFits: a zero direction')
        self.step = ISDF_FIT_DERIVATIVE_STEP / largest
        self.largest = largest
        self.at = [build(displaced(mol, s * self.step * v)) for s in NODES]

    def derivative(self, f):
        """d/dv of f(fit), an array."""
        return self._extrapolated(f)[0]

    def force(self, f):
        """`derivative` of a force (natm, 3), flagged where the correction the
        extrapolation applies is large (Ha/Bohr^2 per unit displacement of
        the atom that moves most)."""
        out, correction = self._extrapolated(f)
        size = float(np.abs(correction).max()) / self.largest
        if size > ISDF_FIT_DERIVATIVE_TOL:
            flag('hessian_fit_difference',
                 f'the difference of the interpolation\'s force over '
                 f'{ISDF_FIT_DERIVATIVE_STEP:g} Bohr and half of it disagree '
                 f'by {3.0 * size:.1e} Ha/Bohr^2 before extrapolation: the fit '
                 'is rough on that scale and the Hessian carries it',
                 HessianFitDifference, stacklevel=3)
        return out

    def _extrapolated(self, f):
        a, b, c, d = (np.asarray(f(x)) for x in self.at)
        coarse = (a - b) / (2.0 * self.step)
        fine = (c - d) / self.step
        correction = (fine - coarse) / 3.0
        return fine + correction, correction


# ---------------------------------------------------------------------------
# the mean field's exchange
# ---------------------------------------------------------------------------

class InterpolatedExchange:
    """K_R[X] of an ISDF-K mean field at other nuclei, on its own frozen
    points, frames, pivots and pair layout, and the exchange energy's
    derivatives at fixed densities. K is the sum of `channels`
    [(omega, weight)], the bare exchange at unit weight by default; every
    channel stands on the same fit (`with_channels`)."""

    def __init__(self, mf, channels=((0.0, 1.0),)):
        one_rank('the second derivative of an interpolated exchange')
        require_fitted_coulomb(mf, 'the Hessian')
        self.mf, self.mol = mf, mf.mol
        # a mean field of a walk stands on the frames frozen at the walk's
        # reference, one of its own on its covariant ones
        held = mf.with_df.frozen_frames
        self.frames = held if held is not None else reference_frames(mf)
        if self.frames is None:
            raise NotImplementedError(
                'the Hessian needs the interpolation points as atom-local '
                'clouds; this mean field was handed its points')
        self.layout = scf_pair_layout(mf)
        self.channels = [(o, w) for o, w in channels if w != 0.0]
        self._held = {}

    def with_channels(self, channels):
        """The same exchange with other channels, on the same displaced
        fits."""
        out = copy.copy(self)
        out.channels = [(o, w) for o, w in channels if w != 0.0]
        return out

    def _moved(self, mol):
        """The mean field's J/K handle at `mol` with every convention held,
        as the (mol, with_df) an exchange skeleton reads."""
        handle = copy.copy(self.mf.with_df)
        handle.reset(mol)
        handle.pair_layout, handle.frozen_frames = self.layout, self.frames
        handle.check_tol, handle.verbose = None, 0
        handle.build()
        return SimpleNamespace(mol=mol, with_df=handle)

    def along(self, v):
        """The `DisplacedFits` along v, held for the last direction."""
        held = self._held
        if 'v' not in held or not np.array_equal(held['v'], v):
            held.clear()
            held['fits'] = DisplacedFits(self.mol, v, self._moved)
            held['v'] = np.array(v)
        return held['fits']

    def matrix(self, v, X):
        """K^v[X], symmetric X."""
        return self.along(v).derivative(
            lambda at: sum(w * at.with_df.get_jk(X, hermi=1, with_j=False,
                                                 omega=o or None)[1]
                           for o, w in self.channels))

    def _skeleton(self, at, A, B):
        return isdf_exchange_skeleton(at, dm=A, dm_other=B, prefactor=-4.0,
                                      channels=self.channels)

    def force(self, A, B):
        """(natm, 3): Tr[A K^x[B]] for every coordinate x."""
        return self._skeleton(self.mf, A, B)

    def second(self, v, A, B):
        """(natm, 3): Tr[A K^{x v}[B]] for every coordinate x."""
        return self.along(v).force(lambda at: self._skeleton(at, A, B))

    def fixed_second(self, A, B):
        """Zero: the whole second derivative comes with `columns`."""
        return 0.0

    def columns(self, v, held, pairs):
        """(natm, 3): Tr[A K^{x v}[B]] of held = (A, B) plus Tr[A K^x[B]]
        over the pairs, for every coordinate x."""
        out = np.zeros((self.mol.natm, 3))
        if np.any(held[0]) and np.any(held[1]):
            out += self.second(v, *held)
        for A, B in pairs:
            if np.any(A) and np.any(B):
                out += self.force(A, B)
        return out
