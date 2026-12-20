"""The derivative coupling between the ground state and an excited state,
d_0n = <Psi_0 | d/dR Psi_n>, for any correlated method on an RHF reference
whose states are determinant expansions on the moving molecular orbitals --
the method-general half; a method supplies its seed (ADC(2):
src.gradients.adc.ground_coupling).

THE EQUATION. Write both states on the determinants of the orbitals at R,
Psi = sum_K c_K(R) Phi_K(R). The orbitals' motion is the one-body operator
sum_pq A_pq a^dag_p a_q with A_pq = <phi_p | d phi_q / dR> (antisymmetric),
so

    d_0n = sum_pq gamma^0n_pq A_pq  -  sum_K (d c_K / dR) n_K,

gamma^0n the ground-to-excited transition density and n_K the excited
state's coefficients. The second term follows from <Psi_0|Psi_n> = 0 at
every geometry, which the method's construction guarantees (the
intermediate states of ADC are orthogonal to Psi_0 order by order): its
derivative turns <Psi_0 | d_c Psi_n> into -<d_c Psi_0 | Psi_n>. So the
excited state's own coefficients never need a derivative -- no term over
E_n - E_0 and no displaced solve, as for GW-BSE
(`gwbse.derivative_coupling.ground_state_coupling`, where the ground
state is one determinant and the second term is absent).

THE SEED. A method hands over, for state n at R0 (`GroundCouplingSeed`):
gamma^0n, and the derivatives of its pseudo-energy f(R) = sum_K n_K c_K(R)
(n held at its R0 value) in the correlation-force format: dE/df (the Fock
matrix) and dE/dB (the RI factors), dense (`df_correlation_force`) or on
the fold's tiles (`df_correlation_force_tiled`). This module contracts both
with ONE Z-vector:

  * the occupied-virtual part of the orbital term,
    sum_ai (gamma_ai - gamma_ia) A_ai with A_ai = U_ai + Sigma_ai, enters the
    Z-vector as an orbital gradient (Y_extra[a, i]) and its basis motion
    Sigma (`orbital_coupling.sigma_contraction`) is added at fixed
    coefficients;
  * the within-block part takes A in the SYMMETRIC gauge,
    A^sym = (Sigma - Sigma^T) / 2, the gauge in which the correlation force
    moves the orbitals (its Fock derivative is taken in a non-canonical basis,
    `orbital_coupling.symmetric_gauge_coupling`), so the two terms move the
    same orbitals and their sum is invariant (each one alone is not);
  * the amplitude term is the correlation force of weight x the seed's
    derivatives: -1 x those of f (ADC(2)), or 1 / omega_n x a numerator's
    (CC2, whose amplitude term is its Lagrangian numerator over the gap).

A frozen core keeps its canonical separation from the active orbitals in the
force, and gamma^0n is zero on it.

IN A CONTINUUM the coupling is that of the molecule in a frozen reaction
field, the convention of every coupling of the rate layer (`ee_coupling`).

ONE DIRECTED ELEMENT, NO SYMMETRIZATION. A seed is one ordered pair
(bra, ket) and this module returns F = <bra | d/dR ket> for it: the
identity above needs only <bra(R)|ket(R)> = 0 at every geometry, not a
Hermitian method, and A is antisymmetric whatever the states are. A
Hermitian method (ADC(2)) needs one seed, d_n0 = -d_0n. A non-Hermitian one
such as CC2 hands over both orderings as two seeds -- F_0n with bra
<Lambda_0| (the ground-state multipliers) and ket R_n, F_n0 with bra <L_n|
and ket the ground state -- each gamma = <bra|a^dag_p a_q|ket> and
f = sum_K bra_K(R) ket_K(R0) of its own, and the rate layer takes
|d|^2 = -F_0n F_n0 mode by mode (Kjonstad and Koch, J. Chem. Theory Comput.
17, 127 (2021), the biorthonormal right coupling). How the two are combined
is the method's and the rate layer's, never this module's.
"""
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.gradients import df_correlation_force as dcf
from src.gradients import df_correlation_force_tiled as tcf
from src.gradients.orbital_coupling import sigma_contraction

ROUTES = ('dense', 'tiled')


@dataclass
class GroundCouplingSeed:
    """One directed element F = <bra | d/dR ket> (module docstring).

    method: the method's label ('adc2', ...); bra, ket: labels of the
    ordered pair (('ground', 0), ('singlet', k)); gamma: (nmo, nmo)
    <bra|a^dag_p a_q|ket>, charge part, full MO layout, zero on a frozen
    core; value: f = sum_K bra_K ket_K at R0 (a diagnostic); route: 'dense' or
    'tiled'; derivatives: dense (RIFactors, g (nmo, nmo), Gam (nmo, nmo,
    naux)) or tiled (DFFactors, auxmol, FactoredDerivatives, core factors
    or None); weight: what those derivatives enter the coupling with, -1
    for the derivatives of f itself (ADC(2), module docstring), 1 / omega_n
    for a numerator over the gap (a coupled-cluster Lagrangian numerator); the
    orbital term sum gamma A takes no weight; frozen: the frozen-core
    count; info: anything the method records."""
    method: str
    gamma: np.ndarray
    value: float
    route: str
    derivatives: Any
    frozen: int
    info: dict = field(default_factory=dict)
    bra: tuple = ('ground', 0)
    ket: tuple = None
    weight: float = -1.0


def orbital_gradient(gamma, nocc, nf):
    """Y_extra of the orbital term's occupied-virtual part:
    Y[a, i] = gamma_ai - gamma_ia, zero elsewhere (module docstring)."""
    g = np.asarray(gamma, float)
    Y = np.zeros_like(g)
    Y[nocc:, nf:nocc] = g[nocc:, nf:nocc] - g[nf:nocc, nocc:].T
    return Y


def basis_motion(mol, mf, gamma, nocc, nf):
    """(natm, 3) the orbital term at fixed coefficients: Sigma_ai on the
    occupied-virtual weight, A^sym inside the active blocks."""
    g = np.asarray(gamma, float)
    C = np.asarray(mf.mo_coeff, float)
    w_ov = np.zeros_like(g)
    w_ov[nocc:, nf:nocc] = g[nocc:, nf:nocc] - g[nf:nocc, nocc:].T
    w_in = np.zeros_like(g)
    w_in[nf:nocc, nf:nocc] = g[nf:nocc, nf:nocc]
    w_in[nocc:, nocc:] = g[nocc:, nocc:]
    return (sigma_contraction(mol, C, w_ov, False)
            + sigma_contraction(mol, C, w_in, True))


def ground_coupling(mol, mf, seed, numerics=None, flags=None):
    """(d_0n (natm, 3) in 1/Bohr, info) of one seed: one Z-vector for the
    orbital term's occupied-virtual part and the amplitude term together
    (module docstring). info: route, value, the branches' max |d| (the
    basis motion at fixed coefficients and the rest), max |Y - Y^T|. Under
    ranks the tiled route is a collective, the same bits on every rank."""
    if seed.route not in ROUTES:
        raise ValueError(f'route={seed.route!r}: one of {ROUTES}')
    nocc = mol.nelectron // 2
    nf = int(seed.frozen)
    Y = orbital_gradient(seed.gamma, nocc, nf)
    if seed.route == 'dense':
        ri, g, Gam = seed.derivatives
        w = float(seed.weight)
        F, _, asym = dcf.correlation_force(mol, mf, ri, w * np.asarray(g),
                                           w * np.asarray(Gam), nf, Y, numerics, flags)
    else:
        factors, auxmol, d, Bc = seed.derivatives
        w = float(seed.weight)
        scaled = tcf.FactoredDerivatives(w * d.g_oo, w * d.g_vv, w * d.GL,
                                         None if d.Goo is None else w * d.Goo, d.X,
                                         None if d.y is None else w * d.y,
                                         g_ov=None if getattr(d, 'g_ov', None) is None else w * d.g_ov)
        F, _, asym = tcf.correlation_force(mol, mf, factors, auxmol, scaled, nf, Bc, Y,
                                           numerics=numerics, flags=flags)
    S = basis_motion(mol, mf, seed.gamma, nocc, nf)
    return F + S, {'route': seed.route, 'value': float(seed.value),
                   'bra': seed.bra, 'ket': seed.ket,
                   'branch_basis': float(np.abs(S).max()),
                   'branch_response': float(np.abs(F).max()),
                   'asymmetry': float(asym)}
