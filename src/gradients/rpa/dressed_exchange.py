"""The second derivative of a singlet's linear-response solvent term: the Casida
exchange on v + vt, vt the continuum's answer at eps_inf, everything else on
the bare factor B = R m (R = V^(1/2), m the fit of the orbital products).

The fit is the bare one's, so on B the dressed exchange is

    (ia|v + vt|jb) = B_ia^T E B_jb,    E = 1 + K vt K,   K = V^(-1/2),

and E is a function of the nuclei alone. K is the inverse of the symmetric root the
separable factors stand on, the one gauge in which B and E move together. With
the excitation energy's adjoint E_bar on E,

    vt_bar = K E_bar K,
    K_bar  = 2 sym(E_bar K vt),   R_bar = -K K_bar K,   V_bar = f o R_bar

(`factor_tangents.MetricRoot`), and the force is that of V and vt at the fixed
adjoints V_bar and vt_bar. Along a direction the adjoints' change follows by the
product rule. dV, dvt and the change of that force are differences over displaced
nuclei (`isdf_second_derivative.DisplacedFits`): smooth integrals and the
cavity's response, no metric inverted at a displaced geometry.
"""
import numpy as np

from src.Base.factorization.separable_ri import (metric_eigensystem,
                                                 metric_spectrum)
from src.gradients.dual import Dual, matmul, symmetrized
from src.gradients.hessian_engine import WholeColumns
from src.gradients.isdf_adjoint_pieces import two_centre_adjoint
from src.gradients.isdf_second_derivative import DisplacedFits
from src.gradients.rpa.factor_tangents import MetricRoot


def _product(*factors):
    out = factors[0]
    for f in factors[1:]:
        out = matmul(out, f)
    return out


class DressedExchange:
    """E of a chain's continuum at `mol` and its derivatives (module
    docstring).

    `along(v)` sets the direction: `moved` is then E as a `Dual`. `column`
    takes the adjoint E_bar as a `Dual` on the same direction and returns the
    (natm, 3) change of its force. auxmol: mol -> the auxiliary molecule."""

    def __init__(self, mol, environment, auxmol, what):
        self.mol, self.environment, self.auxmol = mol, environment, auxmol
        V, vt = self._metrics(self._at(mol))
        if not metric_spectrum(metric_eigensystem(V)['w'], False).all():
            raise NotImplementedError(
                f'{what}: the auxiliary metric is linearly dependent, and the '
                "linear-response term's second derivative needs its inverse "
                'root. Take a smaller auxiliary basis')
        self.root, self.vt = MetricRoot(V), vt
        self.K = np.linalg.inv(self.root.R)
        self.K = 0.5 * (self.K + self.K.T)
        self.along(np.zeros((mol.natm, 3)))
        self.E = self.moved.v

    def _at(self, mol):
        """(auxmol, environment) around the nuclei of `mol`."""
        return self.auxmol(mol), self.environment.for_geometry(mol)

    @staticmethod
    def _metrics(at):
        auxmol, environment = at
        return np.array([auxmol.intor('int2c2e', aosym='s1'),
                         environment.aux_kernel(auxmol)])

    @staticmethod
    def _force(at, V_bar, vt_bar):
        """(natm, 3) of Tr[V_bar V] + Tr[vt_bar vt] at fixed adjoints."""
        auxmol, environment = at
        return (two_centre_adjoint(auxmol, V_bar)
                + environment.aux_kernel_adjoint(auxmol, vt_bar))

    def along(self, v):
        """The direction v (natm, 3) of `moved` and `column`; zero where only
        the electrons answer."""
        self.fits, self.dV = None, np.zeros_like(self.vt)
        K, vt = Dual(self.K), Dual(self.vt)
        if np.any(v):
            self.fits = DisplacedFits(self.mol, v, self._at)
            self.dV, dvt = self.fits.derivative(self._metrics)
            K = Dual(self.K, -self.K @ self.root.tangent(self.dV) @ self.K)
            vt = Dual(self.vt, dvt)
        self._K, self._vt = K, vt
        self.moved = np.eye(len(self.K)) + _product(K, vt, K)

    def column(self, E_bar):
        """(natm, 3): the change of the force along the direction set, its
        second derivatives at fixed adjoints included."""
        K, vt = self._K, self._vt
        vt_bar = symmetrized(_product(K, E_bar, K))
        K_bar = 2.0 * symmetrized(_product(E_bar, K, vt))
        R_bar = -_product(K, K_bar, K)
        dV_bar = self.root.adjoint_tangent(self.dV, R_bar.v, R_bar.tangent)
        out = self._force(self._at(self.mol), dV_bar, vt_bar.tangent)
        if self.fits is not None:
            V_bar = self.root.adjoint(R_bar.v)
            out = out + self.fits.force(
                lambda at: self._force(at, V_bar, vt_bar.v))
        return out


class DressedExchangeCorrelation(WholeColumns):
    """A two-electron half of the Hessian on the bare factor (`correlation`,
    as `lagrangian_hessian` reads it) whose target carries a
    `DressedExchange`: the same half with E moving too."""

    def __init__(self, correlation, target):
        self.correlation, self.target = correlation, target
        self.gammaF, self.weights = correlation.gammaF, correlation.weights

    def rotation_gradient(self):
        return self.correlation.rotation_gradient()

    def second(self):
        """The bare factor's; E's own comes direction by direction."""
        return self.correlation.second()

    def expect(self, directions):
        self.correlation.expect(directions)

    def rest(self):
        return self.correlation.rest()

    def along(self, v, U, dF, dO):
        exchange = self.target.exchange
        exchange.along(v)
        dgF, dY, col, dw = self.correlation.along(v, U, dF, dO)
        return dgF, dY, col + exchange.column(self.target.exchange_bar), dw
