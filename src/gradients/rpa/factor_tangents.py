"""First and second nuclear derivatives of the ISDF factors at fixed molecular
orbitals: the AO collocation X and D = M^T V^(1/2) of a factor chain on the
AO-product fit (`ao_fit_second`), gas phase.

The metric root R = V^(1/2) follows in the metric's eigenbasis V = U s^2 U^T
(Daleckii-Krein), with f_ab = 1 / (s_a + s_b) and hats for U^T . U:

    dR^     = f o dV^
    V_bar^  = f o R_bar^                                   the reverse pass
    dV_bar^ = f o (dR_bar^ - dR^ K - K dR^),  K = f o R_bar^

the last from sqrt's second divided difference, and adjoints (X_bar, D_bar)
reach the fit as

    M_bar = R D_bar^T,    R_bar = M D_bar.
"""
import numpy as np

from src.Base.factorization.separable_ri import (metric_eigensystem,
                                                 metric_spectrum)
from src.gradients.ao_fit_second import (FitAdjoint, FitDerivatives,
                                         FitPoints)
from src.gradients.body_frame_derivatives import has_derivatives


def _sym(a):
    return 0.5 * (a + a.T)


def unsupported_factors(chain, mol, auxmol):
    """Why these derivatives do not follow a chain's factorization, or
    None."""
    if getattr(chain.factorization, 'test_set', None) != 'ao_products':
        return 'the fit is on the Duchemin-Blase test set, not the AO products'
    if chain.environment_at(mol).aux_kernel(auxmol) is not None:
        return 'a screening environment dresses the metric root'
    if not has_derivatives(chain.body):
        return ('a (nearly) linear reference turns by its axis frame, or by a '
                'blend of that and the superposing rotation')
    kept = metric_spectrum(metric_eigensystem(auxmol.intor('int2c2e'))['w'],
                           False)
    if not kept.all():
        return (f'the metric root drops {int((~kept).sum())} directions, a '
                'cut that moves with the geometry')
    return None


class MetricRoot:
    """R = V^(1/2) of a metric that keeps its whole spectrum, its reverse
    pass and their tangents (module docstring)."""

    def __init__(self, V):
        entry = metric_eigensystem(V)
        self.U, s = entry['v'], np.sqrt(entry['w'])
        self.f = 1.0 / (s[:, None] + s[None, :])
        self.R = (self.U * s) @ self.U.T

    def _in(self, a):
        return self.U.T @ a @ self.U

    def _out(self, a):
        return self.U @ a @ self.U.T

    def tangent(self, dV):
        """dR."""
        return self._out(self.f * self._in(dV))

    def adjoint(self, R_bar):
        """V_bar of an adjoint on R."""
        return self._out(self.f * self._in(_sym(R_bar)))

    def adjoint_tangent(self, dV, R_bar, dR_bar):
        """The change of `adjoint` along (dV, dR_bar)."""
        dR = self.f * self._in(dV)
        half = dR @ (self.f * self._in(_sym(R_bar)))
        return self._out(self.f * (self._in(_sym(dR_bar)) - half - half.T))


class FactorTangents:
    """The derivatives of a chain's factors (X_ao, D) at `mol`: `along`
    a direction, and with `adjoints` (X_bar, D_bar) set the fit's force
    (`force`), its second derivatives at fixed adjoints (`second`) and the
    tangent of the force along the direction last asked for (`column`, whose
    remainder `rest` hands over after the last one)."""

    def __init__(self, chain, mol):
        auxmol = chain.auxmol(mol)
        why = unsupported_factors(chain, mol, auxmol)
        if why:
            raise ValueError(f'factor tangents: {why}')
        coords = chain.coords(mol)
        # the row fit never hands out the whole M
        fz = chain.factorization
        M = (None if fz.fit == 'rows'
             else fz.shareable_factors(mol, auxmol, coords)[1])
        # the chains' fits take the default numerics
        self.fit = FitDerivatives(mol, auxmol, FitPoints(
            mol, coords, chain.pts_local, chain.frames, chain.owner,
            chain.body), M=M)
        self.root = MetricRoot(self.fit.V)
        self.X, self.D = self.fit.X, self.fit.M.T @ self.root.R
        self.adjoint = None

    def expect(self, directions):
        self.fit.expect(directions)

    def along(self, v):
        """(dX_ao, dD) along a nuclear direction v (natm, 3)."""
        t = self.fit.along(v)
        return t.X, (t.M.T @ self.root.R
                     + self.fit.M.T @ self.root.tangent(t.V))

    def adjoints(self, X_bar, D_bar):
        self.D_bar = D_bar
        self.R_bar = self.fit.M @ D_bar
        self.adjoint = FitAdjoint(self.fit, X_bar, self.root.R @ D_bar.T,
                                  self.root.adjoint(self.R_bar))
        return self

    def force(self):
        return self.adjoint.force()

    def second(self):
        return self.adjoint.second()

    def column(self, v, dX_bar, dD_bar):
        """(natm, 3): the change of `force` along v with the adjoints'
        changes, less `second`'s part and `rest`."""
        t, root, M = self.fit.along(v), self.root, self.fit.M
        return self.adjoint.column(
            t, dX_bar,
            root.tangent(t.V) @ self.D_bar.T + root.R @ dD_bar.T,
            root.adjoint_tangent(t.V, self.R_bar,
                                 t.M @ self.D_bar + M @ dD_bar))

    def rest(self):
        return self.adjoint.rest()
