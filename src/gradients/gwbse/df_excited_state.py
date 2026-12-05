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
factor are refused, and so is a charged state.
"""
import numpy as np

from src.Base.utils.parallel.mpi_grid import current_comm
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.gwbse.qp_factors import (DensityFittedFactors,
                                            direct_frequency_grid)
from src.gradients.rpa.df_factorization import (DFFactorization,
                                                df_nuclear_gradient,
                                                orbital_rotation_gradient)
from src.environments.environment import dresses_interaction


class DFExcitedStateChain(ExcitedStateChain):
    """`ExcitedStateChain` on the density-fitted factor (module docstring).

    chi0: 'frequency' or 'time_grid' (`df_factorization.CHI0_MODES`), the
    factorization's own where one is handed in."""

    def __init__(self, mol, scf_factory, spin='singlet', state=0,
                 bse_tda=False, environment=None, mf=None, numerics=None,
                 factorization=None, qp_partition=None, carried=None,
                 chi0='frequency'):
        comm = current_comm()
        if comm is not None and comm.Get_size() > 1:
            raise ValueError('the density-fitted excited-state surface runs '
                             'on one rank: its factor is held whole')
        if factorization is None:
            from src.Base.numerics.numerics import required_numerics
            factorization = DFFactorization.of(
                mol, required_numerics(numerics, type(self).__name__), chi0)
        super().__init__(mol, scf_factory, spin=spin, state=state,
                         bse_tda=bse_tda, environment=environment, mf=mf,
                         numerics=numerics, factorization=factorization,
                         qp_partition=qp_partition, carried=carried)
        if self.qp_select is not None:
            raise ValueError('the density-fitted surface takes an explicit '
                             'or admitted quasiparticle set; an adaptive '
                             'selection is the separable chain\'s')
        if dresses_interaction(self.environment, None):
            raise ValueError('the density-fitted surface is the gas phase')
        self.direct_chi0 = self.factorization.direct
        self.conventions.direct_chi0 = self.direct_chi0
        if self.direct_chi0:
            # the contour-deformation pass reads chi0 at its own frequencies
            self.conventions.gw_grid = direct_frequency_grid(
                self.conventions.nu, self.conventions.wt)
        self._df_factors = {}

    # ------------------------------------------------------------ factors
    def df_factors_at(self, mol, mf):
        """`DFFactors` of `mf` at `mol`, kept per mean field."""
        key = id(mf)
        held = self._df_factors.get(key)
        if held is None or held[0] is not mf:
            self._df_factors = {key: (mf, self.factorization.factors(mol, mf))}
            held = self._df_factors[key]
        return held[1]

    def release_displaced(self):
        """`FactorChain.release_displaced`, and the factor held of a mean
        field other than the reference's (`df_factors_at`)."""
        self._df_factors = {k: v for k, v in self._df_factors.items()
                            if v[0] is self.mf0}
        super().release_displaced()

    def factors_for(self, mol, mf):
        """(handle, None, eps, mu, auxmol, None, None, None): the density-
        fitted factor as the passes read it, in `factors_for`'s shape."""
        f = self.df_factors_at(mol, mf)
        eps = f.eps
        mu = 0.5 * (eps[:self.nocc].max() + eps[self.nocc:].min())
        return (DensityFittedFactors(f, direct=self.direct_chi0), None, eps,
                mu, f.auxmol, None, None, None)

    def factors_at(self, mol, mf):
        f = self.df_factors_at(mol, mf)
        return (DensityFittedFactors(f, direct=self.direct_chi0), None, f.eps,
                f.auxmol, None, None)

    def bare_factor(self, mol, auxmol, crd):
        return None

    def split_factor(self, mol, auxmol, crd):
        return None

    def static_factor(self, mol, auxmol, crd):
        raise ValueError('the density-fitted surface is the gas phase: no '
                         'static partner factor')

    def auxmol(self, mol):
        return self.factorization.auxmol(mol)

    def coords(self, mol):
        return None

    @property
    def static_grid(self):
        """The time grid of the static screening, None where chi0 is summed
        directly."""
        return None if self.direct_chi0 else self.w_grid

    # ------------------------------------------------------------ force
    def nuclear_gradient(self, mol, mf, auxmol, crd, x_mo, eps_bar, x_bar,
                         d_bar, y_extra=None, g_extra=None, d_bar_bare=None,
                         root_bar=None, kernel_bar=None, gauges=()):
        """(natm, 3) from adjoints on (eps, B): `df_nuclear_gradient`, the
        adjoint on B arriving as x_bar; d_bar and the gauges are the
        separable chain's and are None here. A relaxed density's capture
        reads the orbital branch's inputs, as on the separable chain."""
        if any(a is not None for a in (d_bar, d_bar_bare, root_bar,
                                       kernel_bar)) or gauges:
            raise ValueError('the density-fitted factor has one adjoint, on '
                             'B; no second factor, gauge or root')
        factors = x_mo.f
        capture = getattr(self, '_orbital_capture', None)
        if capture is not None:
            y = orbital_rotation_gradient(factors, x_bar)
            if y_extra is not None:
                y = y + y_extra
            capture.append((np.array(eps_bar, float), np.array(y)))
            if getattr(capture, 'density_only', False):
                return None, {}
        return df_nuclear_gradient(
            mol, mf, factors, eps_bar, x_bar, numerics=self.settings,
            y_extra=y_extra, g_extra=g_extra,
            multiplier=getattr(self, '_held_multiplier', None),
            free=getattr(self, '_multiplier_free', None))

    def zero_adjoint(self, factor, block=None):
        if factor is None:
            return None
        return super().zero_adjoint(factor, block)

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

