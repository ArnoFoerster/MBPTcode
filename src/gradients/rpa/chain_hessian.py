"""The analytic Hessian of a factor chain's correlated Lagrangian: what the
ground-state and the excited-state chains share, on either factorization.

A chain names its target (`df_correlation.FactorCorrelation` says what one is)
and its orbital-rotation gradient outside the target; the mean field's half is
picked by how the mean field builds its exchange
(`fitted_mean_field.skeleton_pieces`), the target's by the chain's factorization
(`hessian_correlation`: separable here, density-fitted in `df_chain`). The two
are independent: a separable chain on a density-fitted mean field, or on an
ISDF-K one, takes the same calls.

The bare interaction (a singlet in a solvation loop adds its exchange's metric,
`dressed_exchange`). Over several ranks the directions are divided
(`Base.utils.parallel.shared_columns`), each rank holding the state whole.
"""
import numpy as np

from src.environments.environment import dresses_interaction
from src.gradients.fitted_mean_field import (refuse_exact_integrals,
                                             skeleton_pieces)
from src.gradients.hessian_engine import (LagrangianColumns,
                                          lagrangian_hessian,
                                          mean_field_hessian)
from src.gradients.isdf_second_derivative import one_rank
from src.gradients.orbital_tangents import (MOTangents,
                                            refuse_unsupported_mean_field)
from src.gradients.rpa.dressed_exchange import DressedExchangeCorrelation
from src.gradients.rpa.separable_correlation import (SeparableCorrelation,
                                                     separable_factor)


def direction_columns(vectors, mol):
    """`vectors` as (3 natm, k) floats, or a ValueError."""
    v = np.asarray(vectors, float)
    if v.ndim != 2 or v.shape[0] != 3 * mol.natm:
        raise ValueError(f'vectors: (3 natm, k) = ({3 * mol.natm}, k), got '
                         f'{v.shape}')
    return v


def whole_adjoint(B_ov_bar):
    """The symmetric (naux, norb, norb) adjoint on B of one on its
    occupied-virtual block."""
    naux, nocc, nvir = B_ov_bar.shape
    out = np.zeros((naux, nocc + nvir, nocc + nvir))
    out[:, :nocc, nocc:] = 0.5 * B_ov_bar
    out[:, nocc:, :nocc] = 0.5 * B_ov_bar.transpose(0, 2, 1)
    return out


class ChainHessian:
    """The Hessian's pieces of a `FactorChain` (module docstring)."""

    def refuse_hessian(self, mol, mf, what):
        """Refuse what this factorization cannot differentiate twice; the
        separable one covers what its force covers."""

    def hessian_factor(self, mol, mf):
        """B (naux, norb, norb), the factor the targets read."""
        return separable_factor(self, mol, mf).B

    def factor_force(self, eps_bar, B_ov_bar, mol, mf):
        """(natm, 3) of sum eps_bar.eps + sum B_ov_bar.B_ia at fixed
        adjoints, (norb,) and (naux, nocc, nvir)."""
        factor = separable_factor(self, mol, mf)
        x_bar, d_bar = factor.pull_back(whole_adjoint(B_ov_bar))
        return self.nuclear_gradient(mol, mf, self.auxmol(mol),
                                     self.coords(mol), factor.X, eps_bar,
                                     x_bar, d_bar)[0]

    def hessian_correlation(self, mol, mf, target):
        """The target's half on this chain's factorization."""
        return SeparableCorrelation(self, mol, mf, target)

    def hessian_tangents(self, mol, mf, what, held_operator=False):
        """The `MOTangents` of mf, whose solves every Hessian of this mean
        field shares, after the refusals of a second derivative: a mean field
        `refuse_unsupported_mean_field` names or one on exact integrals, an
        environment that dresses
        the interaction, more than one rank. held_operator: as
        `refuse_unsupported_mean_field`'s."""
        one_rank(what)
        refuse_unsupported_mean_field(mf, what, held_operator)
        refuse_exact_integrals(mf, what)
        if dresses_interaction(self.environment_at(mol), self.auxmol(mol)):
            raise NotImplementedError(f'{what}: the gas phase; a continuum '
                                      'is not differentiated twice')
        self.refuse_hessian(mol, mf, what)
        return MOTangents(mf, None, self.settings,
                          held_operator=held_operator)

    def lagrangian_part(self, mol, mf, what, tangents, target, y_extra, *,
                        shift_weights=None, double_counting, vectors=None,
                        fields=None):
        """The Hessian of `target`'s Lagrangian, its product with `vectors`
        or its columns along one-electron operators `fields` ((nao, nao)
        each, `hessian_engine.lagrangian_hessian`), on three-index
        quantities. The target reads canonical orbital energies, so its
        tangents are taken in the canonical gauge."""
        correlation = self.hessian_correlation(mol, mf, target)
        if fields is not None:
            fields = [tangents.field(q, what) for q in fields]
        return lagrangian_hessian(
            mol, mf, correlation.gammaF, correlation,
            skeleton_pieces(mf, tangents), y_extra,
            numerics=self.settings, tangents=tangents.canonical(what),
            shift_weights=shift_weights, double_counting=double_counting,
            vectors=vectors, fields=fields)

    def lagrangian_columns(self, mol, mf, what, tangents, target, y_extra, *,
                           shift_weights=None, double_counting):
        """(`LagrangianColumns` of `target`'s Lagrangian, the canonical
        tangents it stands on), for a caller that takes its two halves and the
        density's change apart. A target that carries a `DressedExchange`
        moves its metric too."""
        correlation = self.hessian_correlation(mol, mf, target)
        if getattr(target, 'exchange', None) is not None:
            correlation = DressedExchangeCorrelation(correlation, target)
        tangents = tangents.canonical(what)
        return LagrangianColumns(
            mol, mf, correlation.gammaF, correlation,
            skeleton_pieces(mf, tangents), y_extra, numerics=self.settings,
            tangents=tangents, shift_weights=shift_weights,
            double_counting=double_counting), tangents

    @staticmethod
    def with_mean_field(mf, tangents, part, vectors=None):
        """`part` plus the mean field's own Hessian, whole or on
        `vectors`."""
        h = mean_field_hessian(mf, tangents)
        if vectors is None:
            return h + part
        n = 3 * mf.mol.natm
        return h.transpose(0, 2, 1, 3).reshape(n, n) @ vectors + part
