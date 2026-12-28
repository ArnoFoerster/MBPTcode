"""How an interpolated (ISDF) factorization changes along a nuclear direction,
for the analytic Hessian: derivatives of the FIT alone.

An ISDF factorization is a smooth, explicit function of the nuclei once its
conventions are frozen (interpolation points on frames that turn with the
molecule, pair layout, pivot selection): collocation X(R), fit M(R), metric
V(R). A Hessian reads, along a direction v, the change of these factors at
fixed orbital coefficients and the change of the fit's own force at fixed
adjoints. On the AO-product fit both are analytic (`ao_fit_second`). On the
Duchemin-Blase test set, and for a (nearly) linear molecule, they are taken
here as a central difference of the forward fit and of its reverse pass at
four nearby geometries,

    f' = [8 (f(h/2) - f(-h/2)) - (f(h) - f(-h))] / (6 h)  +  O(h^4),

with everything that is not the fit held: the orbital coefficients, the
densities, the adjoints. No mean field, screening, quasiparticle equation or
excitation is solved at a displaced geometry, so nothing has to converge or be
followed there; those responses are analytic (`hessian_engine`). The accuracy
is set by the fit's own rounding over h; a force whose two steps disagree by
more than ISDF_FIT_DERIVATIVE_TOL is flagged (`DisplacedFits.force`).

`InterpolatedExchange` is the mean field's exchange on either
(`fitted_mean_field.InterpolatedKohnShamPieces` sets it beside the
density-fitted Coulomb term;
`exchange_derivatives.separate_exchange_derivatives` takes its share of the
mean field's own Hessian). One rank.
"""
import contextlib
import copy
import weakref
from types import SimpleNamespace

import numpy as np

from src.Base.factorization.distributed_isdf_jk import scf_pair_layout
from src.Base.factorization.isdf_jk import (interpolated_exchange,
                                            reference_frames)
from src.Base.geometry.geometry import displaced
from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (ISDF_FIT_DERIVATIVE_STEP,
                                         ISDF_FIT_DERIVATIVE_TOL)
from src.Base.factorization.test_sets import is_ao_products
from src.Base.utils.parallel.mpi_grid import current_comm
from src.Base.utils.parallel.shared_columns import ranks_share_columns
from src.gradients.ao_exchange_second import AOProductExchange
from src.gradients.ao_fit_second import FitDerivatives, FitPoints
from src.gradients.body_frame_derivatives import has_derivatives
from src.gradients.isdf_derivatives import (isdf_exchange_skeleton,
                                            require_fitted_coulomb)

#: The displacements of the difference in units of the step.
NODES = (1.0, -1.0, 0.5, -0.5)


class HessianFitDifference(RuntimeWarning):
    """The two steps of the interpolation's force difference disagree."""


@contextlib.contextmanager
def ranks_share_mean_field_columns(mf):
    """`ranks_share_columns` on the mean field `mf` of a Hessian, whose
    interpolated exchange keeps the pair layout of the SCF's own fit inside.
    An SCF converged over the ranks leaves the handle of `mf` unbuilt and the
    layout on the ranks' slices, which a rank alone cannot read; without it
    every displaced fit would screen its pairs anew (`frozen_pair_layout`)."""
    handle = getattr(mf, 'with_df', None)
    layout = None
    if interpolated_exchange(mf) and handle.pair_layout is None:
        layout = scf_pair_layout(mf)
    with ranks_share_columns(mf):
        if layout is None:
            yield
            return
        handle.pair_layout = layout
        try:
            yield
        finally:
            handle.pair_layout = None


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

#: The analytic derivatives of a mean field's fit, held while it lives: its
#: own Hessian and every Lagrangian on it read the same.
_FITS = weakref.WeakKeyDictionary()


class InterpolatedExchange:
    """K_R[X] of an ISDF-K mean field at other nuclei, on its own frozen
    points, frames, pivots and pair layout, and the exchange energy's
    derivatives at fixed densities. K is the sum of `channels`
    [(omega, weight)], the bare exchange at unit weight by default; every
    channel stands on the same fit (`with_channels`). analytic: its
    `AOProductExchange`, or None where the fit is differenced."""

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
        self.analytic = None
        if (is_ao_products(mf.with_df.test_set)
                and has_derivatives(self.frames.body)):
            self.analytic = AOProductExchange(self._fit(), self.channels)

    def _fit(self):
        """The `FitDerivatives` of the mean field's own fit."""
        if self.mf not in _FITS:
            handle = self._moved(self.mol).with_df
            clouds, owner = handle.selection
            _FITS[self.mf] = FitDerivatives(
                self.mol, handle.fit_mole(),
                FitPoints(self.mol, handle.coords, clouds, self.frames.frames,
                          owner, self.frames.body), handle.numerics)
        return _FITS[self.mf]

    def with_channels(self, channels):
        """The same exchange with other channels, on the same fit."""
        out = copy.copy(self)
        out.channels = [(o, w) for o, w in channels if w != 0.0]
        if self.analytic is not None:
            out.analytic = self.analytic.with_channels(out.channels)
        return out

    def expect(self, directions):
        """The directions (n, natm, 3) to come, in order."""
        if self.analytic is not None:
            self.analytic.expect(directions)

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
        if self.analytic is not None:
            return self.analytic.matrix(v, X)
        if not np.any(v):
            return np.zeros_like(X)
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
        """The part of Tr[A K^xy[B]] formed once for all directions; zero
        where the fit is differenced, whose whole second derivative comes
        with `columns`."""
        return (0.0 if self.analytic is None
                else self.analytic.fixed_second(A, B))

    def columns(self, v, held, pairs):
        """(natm, 3): Tr[A K^{x v}[B]] of held = (A, B) plus Tr[A K^x[B]]
        over the pairs, for every coordinate x; less `fixed_second` and
        `rest`."""
        if self.analytic is not None:
            return self.analytic.columns(v, held, pairs)
        out = np.zeros((self.mol.natm, 3))
        if np.any(v) and np.any(held[0]) and np.any(held[1]):
            out += self.second(v, *held)
        for A, B in pairs:
            if np.any(A) and np.any(B):
                out += self.force(A, B)
        return out

    def rest(self):
        """What `columns` left out, for each of its calls in order."""
        return 0.0 if self.analytic is None else self.analytic.rest()
