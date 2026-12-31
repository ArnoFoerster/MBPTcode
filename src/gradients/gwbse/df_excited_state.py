"""The excited-state surface of BSE@GW on the density-fitted factor.

The same surface as `ExcitedStateChain` -- the same Lagrangian, quasiparticle
set and conventions, Casida step, root following and refreeze -- realized on
the density-fitted factor B = V^(-1/2) (P|pq) (`df_factorization`) instead of
the separable ISDF factors. Every stage that only hands the factors on reads
them through `qp_factors.DensityFittedFactors` (the quasiparticle-set pass);
the stages that compute on them dispatch on that handle (`state_following`,
`reverse_fold`), and the nuclear assembly is `df_nuclear_gradient`. Nothing
here places a grid, pivots points or carries a fit: the factorization is
frozen as its auxiliary basis and its chi0 mode alone (`DFFactorization`).

chi0 is taken summed directly in imaginary frequency ('frequency', the
route's own mode), or on the separable chain's time grid ('time_grid'), so a
surface of that mode differs from the ISDF chain's by the factorization
alone.

The density-fitted surface is the gas phase on one rank: an environment that
dresses the interaction, a split continuum and a sliced or distributed
factor are refused, and so is a charged state. One continuum is taken, for
energies alone: the linear-response part of a state in given charges
(`split_equilibrium.LinearResponseOnly`), which dresses the BSE exchange at
eps_inf and nothing else (`kernel_factors`). Its adjoint is not built, so a
force and a relaxed density are refused there (`require_adjoint`).

The Hessian is the separable chain's (`excited_hessian`) with the target's
half on three-index integrals (`DensityFittedChain`).
"""
from dataclasses import replace

import numpy as np

from src.Base.environment_seam import attached_environment
from src.Base.factorization.separable_ri import aux_metric_sqrt
from src.SingleReference.GW.qp_solve import static_exchange_diagonal
from src.SingleReference.GW.reaction_field import bare_gauge_transform
from src.environments.split_equilibrium import LinearResponseOnly
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.gwbse.qp_factors import (DensityFittedFactors,
                                            direct_frequency_grid)
from src.gradients.rpa.df_chain import DensityFittedChain
from src.gradients.rpa.df_factorization import DFFactorization


class DFExcitedStateChain(DensityFittedChain, ExcitedStateChain):
    """`ExcitedStateChain` on the density-fitted factor (module docstring).

    chi0: 'frequency' or 'time_grid' (`df_factorization.CHI0_MODES`), the
    factorization's own where one is handed in."""

    def __init__(self, mol, scf_factory, spin='singlet', state=0,
                 bse_tda=False, environment=None, mf=None, numerics=None,
                 factorization=None, qp_partition=None, carried=None,
                 chi0='frequency'):
        factorization = self.df_factorization(mol, numerics, factorization,
                                              chi0)
        super().__init__(mol, scf_factory, spin=spin, state=state,
                         bse_tda=bse_tda, environment=environment, mf=mf,
                         numerics=numerics, factorization=factorization,
                         qp_partition=qp_partition, carried=carried)
        if self.qp_select is not None:
            raise ValueError('the density-fitted surface takes an explicit '
                             'or admitted quasiparticle set; an adaptive '
                             'selection is the separable chain\'s')
        self.require_gas_phase()
        self.direct_chi0 = self.factorization.direct
        self.conventions.direct_chi0 = self.direct_chi0
        if self.direct_chi0:
            # the contour-deformation pass reads chi0 at its own frequencies
            self.conventions.gw_grid = direct_frequency_grid(
                self.conventions.nu, self.conventions.wt)

    # -------------------------------------------- the linear-response term
    @property
    def linear_response(self):
        """Whether the chain stands in a continuum that dresses its BSE
        exchange alone (module docstring)."""
        return isinstance(self.environment, LinearResponseOnly)

    def require_gas_phase(self):
        if not self.linear_response:
            super().require_gas_phase()

    def require_adjoint(self):
        super().require_adjoint()
        if self.linear_response:
            raise NotImplementedError(
                'the density-fitted chain has no adjoint of the '
                'linear-response dressing: no force and no relaxed density of '
                'a singlet in a continuum. Take the ISDF chain, or the state '
                'without its linear-response term')

    def kernel_factors(self, shared):
        """The factors of the BSE kernel (`ExcitedStateChain.kernel_factors`);
        with the linear-response term, B in the gauge of v + vtilde(eps_inf),
        whose exchange is dressed, and the bare static W carried into that
        gauge, so that the direct term stays the bare one."""
        if not self.linear_response:
            return super().kernel_factors(shared)
        medium, f = self.environment_at(shared.mol), shared.x_mo.f
        root = aux_metric_sqrt(shared.auxmol, medium, V=f.V)
        B = np.tensordot(root @ f.R, f.B, axes=(1, 0))
        back = bare_gauge_transform(shared.auxmol, medium, V=f.V)
        return (self.factor_handle(replace(f, B=B)), None,
                back @ shared.w_aux @ back.T)

    def xc_correction(self, mf, states, reaction_field=None):
        """<p|Sigma_x - v_xc|p> (`ExcitedStateChain.xc_correction`): the
        linear-response term has no static part, so no continuum is attached."""
        if not self.linear_response:
            return super().xc_correction(mf, states, reaction_field)
        with attached_environment(mf, None):
            return static_exchange_diagonal(mf, mf.mol, states, exchange='mf')

    # ------------------------------------------------------------ factors
    def factor_handle(self, factors):
        """The passes read the factor through `DensityFittedFactors`."""
        return DensityFittedFactors(factors, direct=self.direct_chi0)

    def factors_for(self, mol, mf):
        """(handle, None, eps, mu, auxmol, None, None, None): the density-
        fitted factor as the passes read it, in `factors_for`'s shape."""
        f = self.df_factors_at(mol, mf)
        eps = f.eps
        mu = 0.5 * (eps[:self.nocc].max() + eps[self.nocc:].min())
        return (self.factor_handle(f), None, eps, mu, f.auxmol, None, None,
                None)

    @property
    def static_grid(self):
        """The time grid of the static screening, None where chi0 is summed
        directly."""
        return None if self.direct_chi0 else self.w_grid

    # ------------------------------------------------------------ records
    @classmethod
    def from_record(cls, record, mol, scf_factory, environment=None, mf=None,
                    factorization=None):
        if factorization is None:
            factorization = DFFactorization.from_record(record['factorization'])
        chain = super().from_record(record, mol, scf_factory,
                                    environment=environment, mf=mf,
                                    factorization=factorization)
        chain.conventions.direct_chi0 = chain.direct_chi0
        if chain.direct_chi0:
            chain.conventions.gw_grid = direct_frequency_grid(
                chain.conventions.nu, chain.conventions.wt)
        return chain

    def _refuse_split_ion(self, mol):
        raise ValueError('the density-fitted surface carries no charged '
                         'state')

