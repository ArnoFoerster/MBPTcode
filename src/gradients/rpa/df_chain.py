"""What a factor chain reads differently on the density-fitted factor.

`DensityFittedChain` is mixed in ahead of a `FactorChain` subclass
(`DFExcitedStateChain`, `DFRPAGroundStateChain`): the factors at a geometry
are the factorization's B = V^(-1/2) (P|pq) (`df_factorization`), handed to
the chain's passes in the form they read (`factor_handle`), and the nuclear
assembly is `df_nuclear_gradient`. Nothing here places a grid, pivots points or carries
a fit, and the chain is the gas phase on one rank: an environment that
dresses the interaction and a distributed factor are refused.
"""
import numpy as np

from src.Base.utils.parallel.mpi_grid import current_comm
from src.environments.environment import dresses_interaction
from src.gradients.df_second_derivative import FittedIntegrals
from src.gradients.rpa.chain_hessian import whole_adjoint
from src.gradients.rpa.df_correlation import (FactorCorrelation,
                                              refuse_truncated_metric)
from src.gradients.rpa.df_factorization import (DFFactorization,
                                                df_nuclear_gradient,
                                                orbital_rotation_gradient)


class DensityFittedChain:
    """The density-fitted overrides of a `FactorChain` (module docstring)."""

    @classmethod
    def df_factorization(cls, mol, numerics, factorization, chi0):
        """The factorization a density-fitted chain stands on: the one given,
        else `DFFactorization.of` the numerics with `chi0`; refused under more
        than one rank and on a separable factorization."""
        comm = current_comm()
        if comm is not None and comm.Get_size() > 1:
            raise ValueError(f'{cls.__name__} runs on one rank: its '
                             'density-fitted factor is held whole')
        if factorization is None:
            from src.Base.numerics.numerics import required_numerics
            return DFFactorization.of(
                mol, required_numerics(numerics, cls.__name__), chi0)
        if not isinstance(factorization, DFFactorization):
            raise ValueError(f'{cls.__name__} stands on a density-fitted '
                             'factorization, not on '
                             f'{type(factorization).__name__}')
        return factorization

    def require_gas_phase(self):
        if dresses_interaction(self.environment, self.auxmol(self.mol0)):
            raise ValueError('the density-fitted surface is the gas phase: '
                             'in a continuum take the separable factors '
                             "(chi0='space-time', factorization='isdf')")

    # ------------------------------------------------------------ factors
    def df_factors_at(self, mol, mf):
        """`DFFactors` of `mf` at `mol`, held by the factorization, so every
        chain on it reads one B per mean field."""
        return self.factorization.factors_at(mol, mf)

    def factor_handle(self, factors):
        """`factors` (`DFFactors`) as this chain's passes read them: as they
        are here; an excited chain's passes read the handle of
        `qp_factors.DensityFittedFactors`."""
        return factors

    def factors_at(self, mol, mf):
        f = self.df_factors_at(mol, mf)
        return self.factor_handle(f), None, f.eps, f.auxmol, None, None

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

    def zero_adjoint(self, factor, block=None):
        if factor is None:
            return None
        return super().zero_adjoint(factor, block)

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
        # a pass handle holds the factors as .f; a bare DFFactors is them
        factors = getattr(x_mo, 'f', x_mo)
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

    # ------------------------------------------------------------ Hessian
    def refuse_hessian(self, mol, mf, what):
        """No Hessian on a truncated metric (`refuse_truncated_metric`)."""
        refuse_truncated_metric(self.df_factors_at(mol, mf), what)

    def hessian_factor(self, mol, mf):
        return self.df_factors_at(mol, mf).B

    def factor_force(self, eps_bar, B_ov_bar, mol, mf):
        factors = self.df_factors_at(mol, mf)
        return self.nuclear_gradient(mol, mf, factors.auxmol, None, factors,
                                     eps_bar, whole_adjoint(B_ov_bar),
                                     None)[0]

    def hessian_correlation(self, mol, mf, target):
        """The target's half on the density-fitted factor."""
        factors = self.df_factors_at(mol, mf)
        return FactorCorrelation(FittedIntegrals(mol, factors.auxmol),
                                 factors, target)
