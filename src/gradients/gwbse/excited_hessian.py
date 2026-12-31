"""The analytic Hessian of the excited-state chains (`ExcitedStateChain` on the
separable factors, `DFExcitedStateChain` on the density-fitted one): the mean
field's own Hessian plus that of the excitation's Lagrangian, Omega's adjoints
and their change along a direction from `df_omega_tangent.DFOmegaTarget` on the
factorization's B.
"""
import copy

from src.Base.environment_seam import NoEnvironment
from src.Base.numerics.constants import KAPPA
from src.Base.utils.parallel.mpi_grid import lockstep
from src.Base.utils.parallel.shared_columns import in_step
from src.environments.environment import dresses_interaction
from src.environments.split_equilibrium import LinearResponseOnly
from src.gradients.evaluation import GeometryCache
from src.gradients.gwbse.dense_surfaces import flags_in_diagnostics
from src.gradients.gwbse.df_omega_tangent import DFOmegaTarget
from src.gradients.gwbse.static_correction import qp_xc_correction_Y
from src.gradients.isdf_second_derivative import ranks_share_mean_field_columns
from src.gradients.rpa.chain_hessian import ChainHessian, direction_columns
from src.gradients.rpa.dressed_exchange import DressedExchange


class ExcitedStateHessian(ChainHessian):
    """The Hessian methods of an `ExcitedStateChain` (module docstring)."""

    def hessian_target(self, mol, mf, what):
        """(Omega of the followed root as a target of the chain's Hessian
        (`chain_hessian`), the record of its Hessian). The root above the
        followed one is held as well, so that `root_gap` and the
        near-degeneracy flag see it. In a solvation loop the target stands on
        the bare factor (`bare_chain`) with its exchange dressed
        (`dressed_exchange`)."""
        with in_step():
            root, shared, solution = self.follower.tracked(mol, mf)
            root, solution = self.follower.with_the_next_root(
                shared, solution, root)
        exchange, bare = None, self.bare_chain(mol, what)
        if bare is not self and KAPPA[self.spin]:
            exchange = DressedExchange(mol, self.environment_at(mol),
                                       self.auxmol, what)
        target = DFOmegaTarget(self, shared, solution, root, what,
                               bare.hessian_factor(mol, mf), exchange)
        return target, {'omega': float(solution.omega[root]),
                        'root': int(root), 'root_gap': target.root_gap,
                        'n_qp': len(target.members)}

    def bare_chain(self, mol, what):
        """This chain on the bare interaction: itself where nothing dresses
        it, else a view on the same frozen objects without the continuum, for
        the pieces that read the factorization alone. Only the continuum of a
        solvation loop is taken off so: it dresses the exchange and nothing
        else."""
        environment = self.environment_at(mol)
        if not dresses_interaction(environment, self.auxmol(mol)):
            return self
        if getattr(environment, 'scheme', None) != LinearResponseOnly.scheme:
            raise NotImplementedError(
                f'{what}: a continuum that dresses more than the exchange is '
                'not differentiated twice; the state-specific loop '
                "(`solvation_loop`)'s is")
        view = copy.copy(self)
        view.environment = NoEnvironment()
        view._environment_cache = GeometryCache()
        return view

    def static_shift_response(self, mf, target):
        """The orbital-rotation gradient of a target's weights on
        <p|Sigma_x - v_xc|q>, zero on Hartree-Fock."""
        weights = target.partials()[2]
        return (0.0 if weights is None
                else qp_xc_correction_Y(mf, weights, self.nocc))

    @flags_in_diagnostics
    def hessian(self, mol=None, mf=None):
        """(d2E_ex/dR dR as (natm, natm, 3, 3), E_ex, diagnostics),
        analytic: the second derivative of the surface whose force
        `total_gradient` returns, every frozen convention (quasiparticle set,
        poles, shifts, curve knots, quadrature) held.

        On the sum-over-poles route; `df_omega_tangent` names what is refused:
        explicit residues, groups solved to self-consistency, a degenerate
        root, a degenerate orbital pair, an environment."""
        return self._hessian(mol, mf, None, f'{type(self).__name__}.hessian')

    def hessian_vectors(self, vectors, mol=None, mf=None):
        """(H v as (3 natm, k), E_ex, diagnostics): `hessian` applied to k
        nuclear directions, the columns of `vectors` (Cartesian,
        atom-major); one response solve of the excitation's Lagrangian
        each."""
        return flags_in_diagnostics(
            lambda chain, at, held: chain._hessian(
                at, held, vectors, f'{type(self).__name__}.hessian_vectors'))(
            self, mol, mf)

    def _hessian(self, mol, mf, vectors, what):
        mol, mf = self.mean_field(mol, mf)
        if vectors is not None:
            vectors = direction_columns(vectors, mol)
        self.flag_scf_quality(mf, what)
        with ranks_share_mean_field_columns(mf):
            tangents = self.hessian_tangents(mol, mf, what)
            target, record = self.hessian_target(mol, mf, what)
            part = self.lagrangian_part(
                mol, mf, what, tangents, target,
                self.static_shift_response(mf, target),
                shift_weights=target.partials()[2], double_counting=False,
                vectors=vectors)
            hess = self.with_mean_field(mf, tangents, part, vectors)
        hess, record = lockstep((hess, record))
        return (hess,
                float(mf.e_tot) + record['omega'],
                dict(record, e0=float(mf.e_tot)))
