"""Derivative couplings between two CC2 excited states of one spin, on the roots of one CC2 spectrum
(gradients.cc2.cc2_spectrum.CC2Spectrum).

THE NUMERATOR. For biorthogonal right and left eigenvectors of the CC2 Jacobian, the amplitude term of the coupling
is <L_m| dA/dR |R_n> / (w_n - w_m), dA/dR the total derivative of the Jacobian at fixed vectors (Christiansen, JCP
110, 711 (1999); Tajti and Szalay, JCP 131, 124104 (2009)). Its numerator is the gradient of the interstate
Lagrangian

    L_mn = <L_m| A(t) |R_n> + N_mn . Omega(t),     N_mn A = -d<L_m|A|R_n>/dt,

the excited-state gradient's reverse pass with the interstate seed (cc2_gradient.lagrangian_pieces with states
[(1, L_m, R_n)] and no energy), one Z-vector in the force engine. At m = n it is the excitation gradient (the
excited force less the ground force). Being non-Hermitian, g_mn != g_nm: the coupling is DIRECTED, F_mn = g_mn /
(w_n - w_m) (the biorthonormal right coupling <L_m|d R_n>, Kjonstad and Koch, JCTC 17, 127 (2021)), and a rate reads
the product |d_mn|^2 = -F_mn F_nm per component (`coupling_product`, which flags a product of
the wrong sign). The left-right average (g_mn + g_nm) / 2 / (w_n - w_m) (Tajti and Szalay) is kept in the
info, and the Herzberg-Teller paths, which need one signed vector, use it (properties.cc2_spin_vibronic).

THE GAUGE is the engine's symmetric one (no rotation inside the active occupied or the virtual block, the frozen core
canonical against them), as for ADC(2) (gradients.adc.ee_coupling): the part of d that grows as 1 / (w_n - w_m) is
gauge-free, the rest belongs to the remainder D of the spin-vibronic sum, which must be taken in the same gauge.
Pairs closer than COUPLING_GAP_MIN are refused or NaN and flagged (coupling_gap.gap_rule); near such a pair CC2
roots can turn complex (Koehn and Tajti 2007), which the root polish flags.
"""
import numpy as np

from src.Base.numerics.constants import BIORTHOGONAL_SIGN_TOL
from src.gradients import df_correlation_force as dcf
from src.gradients import df_correlation_force_tiled as tcf
from src.gradients.cc2.cc2_gradient import lagrangian_pieces, tiled_correlation_force
from src.gradients.coupling_gap import gap_rule
from src.gradients.state_models import tiled_force_route

ROUTES = ('dense', 'tiled')


def seed_force(spectrum, states, route='dense', flags=None):
    """(natm, 3) gradient of sum_k c_k <L_k|A|R_k> (+ its t response) on the spectrum's reference, no ground-state
    or Hartree-Fock term; states = [(c_k, left root, right root)] (cc2_gradient.lagrangian_pieces); the tiled route
    refused up front where its memory estimate does not fit (df_correlation_force_tiled.prepare) and run on the
    engine as the tiled force is (cc2_gradient.tiled_correlation_force)."""
    ref = spectrum.ref
    if route == 'dense':
        gamma, Gam, _ = lagrangian_pieces(ref, states, energy_weight=0.0, flags=flags)
        F, _, _ = dcf.correlation_force(ref.mol, ref.mf, ref.ri, gamma, Gam, ref.nf, None, ref.numerics, flags)
        return F
    if route == 'tiled':
        tcf.prepare(ref.mf, ref.mol, ref.nf, ref.auxbasis, True)
        _, _, _, d = lagrangian_pieces(ref, states, energy_weight=0.0, flags=flags, factored=True)
        return tiled_correlation_force(ref, d, flags)[0]
    raise ValueError(f'route={route!r}: one of {ROUTES}')


def interstate_numerator(spectrum, m, n, route=None):
    """((g_mn + g_nm) / 2 (natm, 3) Hartree/Bohr, info) between two roots m, n = (spin, k) of one spin (module
    docstring); info: g_mn, g_nm, route, omegas, flags."""
    if m == n:
        raise ValueError('a derivative coupling needs two different roots')
    if m[0] != n[0]:
        raise ValueError(f'{m!r} and {n!r} are of different spin')
    if route is None:
        route = 'tiled' if tiled_force_route(getattr(spectrum, 'force_route', 'dense'), spectrum.mol) else 'dense'
    rm, rn = spectrum._root(m), spectrum._root(n)
    flags = []
    g_mn = seed_force(spectrum, [(1.0, rm, rn)], route, flags)
    g_nm = seed_force(spectrum, [(1.0, rn, rm)], route, flags)
    return 0.5 * (g_mn + g_nm), dict(g_mn=g_mn, g_nm=g_nm, route=route, omega=(rm['omega'], rn['omega']),
                                     flags=flags)


def coupling_product(F_mn, F_nm):
    """(|d|^2 = -F_mn F_nm elementwise, count of elements whose product is positive beyond BIORTHOGONAL_SIGN_TOL of
    its scale, a breakdown diagnostic of the biorthogonal pair)."""
    p = -np.asarray(F_mn) * np.asarray(F_nm)
    return p, int(np.sum(p < -BIORTHOGONAL_SIGN_TOL * max(1e-300, float(np.abs(p).max()))))


def derivative_coupling(spectrum, m, n, route=None, below_gap='refuse'):
    """(F_mn (natm, 3) 1/Bohr, info): the directed coupling g_mn / (w_n - w_m) (module docstring); info: g_mn, g_nm,
    F_nm, 'average' ((g_mn + g_nm) / 2 / (w_n - w_m), antisymmetric), 'd2' = -F_mn F_nm and 'product_wrong_sign'
    (flagged 'cc2_coupling_product_sign'), gap, route. A pair closer than COUPLING_GAP_MIN is refused
    (below_gap='refuse') or NaN and flagged ('undefined')."""
    gap = float(spectrum.omega[n[0]][n[1]] - spectrum.omega[m[0]][m[1]])
    if below_gap == 'undefined' and m != n and m[0] == n[0]:
        nan = gap_rule(below_gap, gap, m, n, spectrum.mol)
        if nan is not None:
            return nan, {'route': route, 'flags': [], 'gap': gap, 'numerator': None, 'undefined': True,
                         'average': nan}
    num, info = interstate_numerator(spectrum, m, n, route)
    gap_rule(below_gap, gap, m, n, spectrum.mol)
    F_mn, F_nm = info['g_mn'] / gap, info['g_nm'] / (-gap)
    d2, wrong = coupling_product(F_mn, F_nm)
    if wrong:
        info['flags'].append({'flag': 'cc2_coupling_product_sign',
                              'message': f'{wrong} components of -F_mn F_nm of CC2 {m}-{n} are negative: a breakdown '
                                         'of the biorthogonal pair (near-degenerate or complex roots)'})
    return F_mn, dict(info, gap=gap, numerator=num, F_nm=F_nm, average=num / gap, d2=d2, product_wrong_sign=wrong)
