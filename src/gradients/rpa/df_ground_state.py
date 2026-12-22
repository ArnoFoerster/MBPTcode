"""The dRPA ground state E_HF + E_c^dRPA on the density-fitted factor.

The same surface as `RPAGroundStateChain` -- the same E_0, quadrature,
double-counting term, orbital response and records -- with the factor step
swapped: E_c and its adjoints are taken on B = V^(-1/2) (P|pq)
(`df_space_time_adjoint`), chi0 on the chain's own time grid ('time_grid',
the separable chain's quadrature, so the two differ by the factorization
alone) or summed directly at its frequencies ('frequency'), and the nuclear
assembly is `df_nuclear_gradient` (`DensityFittedChain`). On the reference
mean field's span both chains have the same complete-grid limit.

The gas phase on one rank, as every density-fitted chain: an environment that
dresses the interaction, the continuum fold and a distributed factor are
refused.

The Hessian is the separable chain's (`RPAGroundStateChain.hessian`) with the
target's half on three-index integrals (`DensityFittedChain`).
"""
from src.SingleReference.LinearResponse.df_space_time import \
    df_rpa_correlation_energy
from src.gradients.rpa.df_chain import DensityFittedChain
from src.gradients.rpa.df_factorization import DFFactorization
from src.gradients.rpa.df_space_time_adjoint import (
    df_rpa_energy_and_adjoint, df_rpa_energy_and_adjoint_direct)
from src.gradients.rpa.ground_state import RPAGroundStateChain


class DFRPAGroundStateChain(DensityFittedChain, RPAGroundStateChain):
    """`RPAGroundStateChain` on the density-fitted factor (module docstring).

    chi0: 'frequency' or 'time_grid' (`df_factorization.CHI0_MODES`), the
    factorization's own where one is handed in."""

    READS_SLICED_FACTORS = False

    def __init__(self, mol, scf_factory, numerics=None, mf=None,
                 environment=None, factorization=None, carried=None,
                 chi0='frequency'):
        factorization = self.df_factorization(mol, numerics, factorization,
                                              chi0)
        super().__init__(mol, scf_factory, numerics=numerics, mf=mf,
                         environment=environment, factorization=factorization,
                         carried=carried)
        self.require_gas_phase()
        if self.fold:
            raise ValueError('the density-fitted dRPA ground state is the gas '
                             'phase: solvent.fold folds a continuum into E_c')

    def _forward(self, mol, mf, want_grad):
        """E_c (with want_grad its adjoints on (eps, B), in the separable
        chain's 5-tuple with no D or fold adjoint) on B at `mol`, plus the
        reverse pass's inputs (auxmol, no points, the factor)."""
        f = self.df_factors_at(mol, mf)
        direct = self.factorization.direct
        with self.phase('t_rpa_backward' if want_grad else 't_rpa'):
            if want_grad:
                kernel = (df_rpa_energy_and_adjoint_direct if direct
                          else df_rpa_energy_and_adjoint)
                e_c, eps_bar, b_bar = kernel(f.B, f.eps, self.nocc, self.grid)
                out = (e_c, eps_bar, b_bar, None, None)
            else:
                out = df_rpa_correlation_energy(f.B, f.eps, self.nocc,
                                                self.grid, direct=direct)
        return out, (f.auxmol, None, self.factor_handle(f))

    @classmethod
    def from_record(cls, record, mol, scf_factory, environment=None, mf=None,
                    factorization=None):
        if factorization is None:
            factorization = DFFactorization.from_record(record['factorization'])
        return super().from_record(record, mol, scf_factory,
                                   environment=environment, mf=mf,
                                   factorization=factorization)

    def label(self):
        return f'dRPA ground state (density-fitted) / {self.basis}'
