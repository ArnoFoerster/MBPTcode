"""The analytic Hessian of the excited-state chains (`ExcitedStateChain` on the
separable factors, `DFExcitedStateChain` on the density-fitted one): the mean
field's own Hessian plus that of the excitation's Lagrangian, Omega's adjoints
and their change along a direction from `df_omega_tangent.DFOmegaTarget` on the
factorization's B.
"""
from src.gradients.gwbse.dense_surfaces import flags_in_diagnostics
from src.gradients.gwbse.df_omega_tangent import DFOmegaTarget
from src.gradients.gwbse.static_correction import qp_xc_correction_Y
from src.gradients.rpa.chain_hessian import ChainHessian, direction_columns


class ExcitedStateHessian(ChainHessian):
    """The Hessian methods of an `ExcitedStateChain` (module docstring)."""

    def hessian_target(self, mol, mf, what):
        """(Omega of the followed root as a target of the chain's Hessian
        (`chain_hessian`), the record of its Hessian). The root above the
        followed one is held as well, so that `root_gap` and the
        near-degeneracy flag see it."""
        root, shared, solution = self.follower.tracked(mol, mf)
        root, solution = self.follower.with_the_next_root(shared, solution,
                                                          root)
        target = DFOmegaTarget(self, shared, solution, root, what,
                               self.hessian_factor(mol, mf))
        return target, {'omega': float(solution.omega[root]),
                        'root': int(root), 'root_gap': target.root_gap,
                        'n_qp': len(target.members)}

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
        tangents = self.hessian_tangents(mol, mf, what)
        target, record = self.hessian_target(mol, mf, what)
        part = self.lagrangian_part(
            mol, mf, what, tangents, target,
            self.static_shift_response(mf, target),
            shift_weights=target.partials()[2], double_counting=False,
            vectors=vectors)
        return (self.with_mean_field(mf, tangents, part, vectors),
                float(mf.e_tot) + record['omega'],
                dict(record, e0=float(mf.e_tot)))
