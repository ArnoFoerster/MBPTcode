"""The ADC(2) seed of the ground-to-excited derivative coupling d_0n
(src.gradients.ground_coupling): the S1 -> S0 coupling of internal
conversion, on the roots of one spectrum (gradients.adc.ee_spectrum).

THE SEED. Under the ISR truncation of the ground row
(SingleReference.ADC.eeADC.ee_transition_density: singles through second
order, doubles through first) the coupling is

    d_0n = sum_pq gamma^0n_pq A_pq  -  d/dR [ u1 . t1_2 + 1/2 u2 . t2 ]

with u1, u2 the state's ISR singles and doubles in the paper scaling (spin
blocks, ee_transition_density.fold_state), held at their R0 values, t2 the
MP1 doubles and t1_2 the MP2 second-order singles (spin blocks). Every other
product of a ground-state coefficient's derivative with the state's
coefficients is third order or higher: the singles intermediate states carry
no doubles at first order and the doubles ones no singles. Checked exactly on
the determinant space (tests/test_adc2_ground_coupling.py: the finite
difference of the truncated <Psi_0(R0)|Psi_n(R)> of the exact ISR equals the
two terms).

For a singlet in spatial orbitals (x = sqrt(t1 / 2) y the alpha singles, Z
the fold's opposite-spin doubles in (i a j b), Z^x = Z with a <-> b):

    f = 2 sum_ia x_ia tau1_ia + sum_iajb T_iajb (4 Z - 2 Z^x)_iajb
    T_iajb = (ia|jb) / D_iajb,      D = e_a + e_b - e_i - e_j
    tau1_ia = (C_ia - A_ia) / (e_i - e_a)
    A_ia = sum_jbc tau_ibjc (ab|jc),  C_ia = sum_jkb tau_jakb (ji|kb),
    tau = 2 T - T^x

and its derivatives (the Lagrangian of f in the RI factors and the Fock
matrix, `ee_ground_pieces.dense_pieces`) with w = 2 x / (e_i - e_a), X_ib^P = sum_jc tau_ibjc
B^P_jc, V_ib^P = sum_a w_ia B^P_ab, U_ja^P = sum_i w_ia B^P_ji:

    dE/dB^P_ab = -sum_i w_ia X_ib^P        dE/dB^P_ji = sum_a w_ia X_ja^P
    dE/dB^P_jc = sum_ib tau_ibjc (U - V)_ib^P + 2 sum_jb lam_iajb B^P_jb
    lam = sym[2 R - R^x + 4 Z - 2 Z^x] / D,   R_ibjc = sum_P (U - V)_ib^P B^P_jc
    dE/df: the amplitudes' (df_amplitudes.amplitude_fock(lam, T)) and
           tau1's, -sum_a w_ia tau1_ja (oo) and sum_i w_ia tau1_ib (vv)

THE GAUGE is the correlation force's symmetric one, as for the excited-
excited couplings (`ee_coupling`); the orbital term takes the same
(`ground_coupling`).

ROUTES. The dense reference holds every tensor whole and is serial; the
tiled route runs on the fold's occupied tiles and ranks, the same bits on
every rank. Triplets have no coupling to the closed-shell ground state and are
refused; so is SCS-ADC(2), as for the excited-excited couplings
(`ee_coupling`: the rate layer reads it with the spin-orbit couplings, which
SCS-ADC(2) does not have).
"""
import numpy as np
from pyscf import df as pyscf_df

from src.Base.utils.parallel.mpi_grid import lockstep
from src.SingleReference.ADC.eeADC import ee_ri_tiles as _rd
from src.SingleReference.ADC.eeADC.ee_ground_pieces import dense_pieces, tiled_pieces
from src.gradients import df_correlation_force as dcf
from src.gradients import df_correlation_force_tiled as tcf
from src.gradients.adc.ee_spectrum import require_solving_comm
from src.gradients.df_factors import DFFactors
from src.gradients.ground_coupling import GroundCouplingSeed, ground_coupling
from src.gradients.state_models import tiled_force_route

def _require_singlet(spectrum, key):
    if spectrum.method != 'adc2':
        raise ValueError(f'an ADC(2) ground-state coupling on a {spectrum.method!r} '
                         'spectrum: plain ADC(2) only, as its excited-state couplings')
    if key[0] != 'singlet':
        raise ValueError(f'd_0n couples the closed-shell ground state to a singlet; '
                         f'{key!r} is a {key[0]}')


def seed(spectrum, key, route=None):
    """The `GroundCouplingSeed` of the singlet `key` = ('singlet', k) of an
    ADC(2) spectrum. route: 'dense' or 'tiled'; None takes the spectrum's
    MP2 model's force route, and the tiled one for a fold over several
    ranks (as `ee_coupling.interstate_numerator`). gamma^0n is the
    spectrum's own ground row (`ADC2Spectrum.transition_density`)."""
    require_solving_comm(spectrum, 'an ADC(2) ground-state coupling')
    _require_singlet(spectrum, key)
    if spectrum.auxbasis is None:
        raise ValueError('the spectrum names no correlation fit (auxbasis): its '
                         'coupling differentiates that fit')
    op, y, omega, t1 = spectrum.root(key)
    y = np.asarray(y, float) / np.linalg.norm(y)
    ranks = 1 if op.comm is None else op.comm.Get_size()
    if route is None:
        route = ('tiled' if ranks > 1 or tiled_force_route(spectrum.force_route,
                                                           spectrum.mol) else 'dense')
    if route == 'dense' and ranks > 1:
        raise ValueError("route='dense' on a fold distributed over ranks: the dense "
                         'reference is serial')
    gamma = spectrum.transition_density(('ground', 0), key)[0]
    mol, mf, nf = spectrum.mol, spectrum.mf, spectrum.frozen
    nocc = mol.nelectron // 2
    if route == 'dense':
        ri = dcf.RIFactors(mol, mf, spectrum.auxbasis, spectrum.numerics)
        Z, _ = _rd.root_doubles(op, y, omega, t1)
        x = np.sqrt(t1 / 2.0) * y.reshape(op.no, op.nv)
        f, g, Gam = dense_pieces(ri.B, mf.mo_energy, nf, nocc, x, Z)
        derivatives = (ri, g, Gam)
    elif route == 'tiled':
        f, arrays = tiled_pieces(op, y, omega, t1, spectrum.numerics)
        d = tcf.FactoredDerivatives(*arrays)
        factors = DFFactors.of_fold(op)
        Bc = factors.core_factors(mol, mf, nf, spectrum.auxbasis) if nf else None
        auxmol = pyscf_df.addons.make_auxmol(mol, spectrum.auxbasis)
        derivatives = (factors, auxmol, d, Bc)
    else:
        raise ValueError(f"route={route!r}: 'dense' or 'tiled'")
    # ADC(2) is Hermitian: this one ordering is the coupling, d_n0 = -d_0n
    return GroundCouplingSeed('adc2', gamma, f, route, derivatives, nf,
                              {'omega': float(omega), 't1': float(t1)},
                              bra=('ground', 0), ket=tuple(key))


def adc2_ground_coupling(spectrum, key, route=None):
    """(d_0n (natm, 3) in 1/Bohr, info) between the ADC(2) ground state and
    the singlet `key` of `spectrum` (module docstring); info: the general
    one's (`ground_coupling.ground_coupling`) plus omega_n, gap (= omega_n,
    Hartree) and the Z-vector's flags."""
    s = seed(spectrum, key, route)
    flags = []
    d, info = ground_coupling(spectrum.mol, spectrum.mf, s, spectrum.numerics, flags)
    d = lockstep(np.asarray(d, float))
    return d, dict(info, omega_n=s.info['omega'], gap=s.info['omega'], flags=flags)
