"""Second-order spin-vibronic coupling of CC2: the nuclear derivative of <S|H_SO|T> of one CC2 spectrum
(gradients.cc2.cc2_spectrum.CC2Spectrum) by Eq. (1) of `properties.spin_vibronic`,

    dV/dQ = sum_n d^T_n1 V(S, T_n) + sum_m d^S_m1 V(S_m, T) + D,

with the CC2 derivative couplings (gradients.cc2.cc2_coupling: the left-right average, which a path needs as one
signed vector; the rate layer's |d|^2 = -F_mn F_nm is for magnitudes; the engine's symmetric gauge) and
the symmetrized elements V = sign(V_ST) sqrt|s V_ST V_TS| of the EOM-type CC2 spin transition densities
(properties.transition_moments.symmetrized_elements, s = -1 for the antisymmetric operator).

THE REMAINDER D is the derivative of the element at fixed CC2 vectors, in the same gauge. For one element V_ST^e =
L_S A^{h_e}(t) R_T (h_e the operator's component e in the active MO basis, entering the alpha Fock with + and the beta
Fock with -), the CC2 residual is linear in the Fock matrix, and its only term of second order in t that carries the
Fock matrix is the dressing's -(t1 h_ov t1)_vo of the singles; so dV/dt has singles only,

    dV/dt1_s = -(h_s,ov^T R1_s^T L1_s + L1_s R1_s^T h_s,ov^T)   (each spin s, h_alpha = h, h_beta = -h),

and V depends on the geometry through

  - the ground-state amplitudes t: one multiplier solve N A = -dV/dt (N of spin-flip parity -s_L s_R), and
    N . Omega's derivatives through the force engine (its Z-vector: the orbital response), the folded Lagrangian's
    reverse pass (gradients.cc2.cc2_folded); dV/d(f, B) at fixed t is zero (the residual's Fock coefficient depends
    on t only);
  - the orbitals of h_MO and the density of its mean-field term (Y_extra = h gamma^T + h^T gamma and
    `spin_orbit_mean_field.mean_field_adjoint`, as for ADC(2), `adc2_spin_vibronic.direct_term`);
  - the AO operator's own derivative at fixed orbitals and density, by central differences
    (`spin_orbit.richardson_operator_derivative`, shared with ADC(2) and GW-BSE).

d(V_sym) = s (V_TS dV_ST + V_ST dV_TS) / (2 V_sym) combines the two elements' remainders. Paths: the next root of
each spin above the crossing's states, as for ADC(2).
"""
import numpy as np

from src.Base.numerical_flags import flag

from src.Base.numerics.constants import HT_AVERAGE_MISMATCH
from src.Base.pyscf.spin_orbit_mean_field import mean_field_adjoint
from src.Base.utils.parallel.mpi_grid import lockstep
from src.gradients import df_correlation_force as dcf
from src.gradients.cc2.cc2_coupling import derivative_coupling
from src.gradients.cc2.cc2_folded import parity, state
from src.gradients.cc2.cc2_spectrum import engine_layout, factor_derivative
from src.properties.spin_orbit import SOC_PREFACTOR, declared_operator, richardson_operator_derivative, soc_operator
from src.properties.spin_vibronic import mode_derivatives, second_order_derivative
from src.properties.transition_moments import symmetrized_elements



class CC2CouplingWarning(RuntimeWarning):
    """A Herzberg-Teller path's left-right averaged CC2 coupling differs from the rate layer's sqrt(-F_mn F_nm)."""


def _check_average(info, pair, flags):
    """Flag 'cc2_ht_average_mismatch' when |average| and sqrt(-F_mn F_nm) (norms over the atoms and axes) differ
    by more than HT_AVERAGE_MISMATCH of |average|: there the average is a real approximation."""
    avg, d2 = info.get('average'), info.get('d2')
    if avg is None or d2 is None or not np.isfinite(avg).all():
        return
    a, b = float(np.linalg.norm(avg)), float(np.sqrt(np.abs(d2).sum()))
    if a > 0 and abs(a - b) > HT_AVERAGE_MISMATCH * a:
        flag('cc2_ht_average_mismatch', f'CC2 HT path {pair}: |averaged d| {a:.3e} vs sqrt(-F_mn F_nm) {b:.3e} '
             f'/Bohr differ by {abs(a - b) / a:.1%}; the average is an approximation here', CC2CouplingWarning,
             into=flags)


def _label(key):
    return f'{key[0]}{key[1] + 1}'


def element_pieces(ref, lroot, rroot, h_act, flags=None):
    """(gamma (nmo, nmo), Gamma (nmo, nmo, naux)) of the t response of V = L A^{h} R (module docstring) at fixed L, R
    (a left and a right root of CC2Reference.roots) and orbitals: N A = -dV/dt, then d(N . Omega)/d(f, B)."""
    st = state(ref)
    L1, R1 = np.asarray(lroot['l1'], float), np.asarray(rroot['r1'], float)
    hov = np.asarray(h_act, float)[:ref.no, ref.no:]
    source = -(hov.T @ R1.T @ L1 + L1 @ R1.T @ hov.T)
    N1, N2 = st.solve(source, None, flags, p=-parity(lroot) * parity(rroot))
    _, gf, gB, _ = st.reverse(N1, N2, 0.0)
    return engine_layout(ref, gf.b, factor_derivative(ref, (gB, 'b', 1.0)))


def direct_term(spectrum, bra, ket, *, numerics):
    """(D (natm, 3, 3), info) of the element <bra|H_SO|ket> (one direction; a singlet and a triplet in either order)
    at fixed CC2 vectors (module docstring), last axis the component."""
    ref, mol, mf = spectrum.ref, spectrum.mol, spectrum.mf
    C = np.asarray(mf.mo_coeff)
    nocc, nf = mol.nelectron // 2, spectrum.frozen
    term = declared_operator(numerics)
    dm = mf.make_rdm1()
    h_mo = np.einsum('xmn,mp,nq->xpq', soc_operator(mol, dm, **term), C, C, optimize=True)
    gamma_t = spectrum.transition_density(bra, ket)[1]
    P = C @ gamma_t @ C.T
    A = None
    if term['two_electron'] is not None:
        A = SOC_PREFACTOR * mean_field_adjoint(mol, P, term['two_electron'], auxbasis=term['auxbasis'])
    L, R = spectrum._root(bra), spectrum._root(ket)
    flags, response = [], np.zeros((mol.natm, 3, 3))
    for e in range(3):
        h = h_mo[e]
        g0, Gam = element_pieces(ref, L, R, h[nf:, nf:], flags)
        Y = h @ gamma_t.T + h.T @ gamma_t
        if A is not None:
            Y[:, :nocc] += 4.0 * (C.T @ A[e] @ C)[:, :nocc]
        F, _, _ = dcf.correlation_force(mol, mf, ref.ri, g0, Gam, nf, Y, ref.numerics, flags)
        response[..., e] = F
    parts, _ = richardson_operator_derivative(mol, dm, P[None], term, numerics)
    operator = sum(d[0] for d in parts.values() if d is not None)
    response, operator = lockstep((response, operator))
    return response + operator, {'flags': flags, 'response': response, 'operator': operator}


def cc2_spin_vibronic(spectrum, singlet, triplet, singlet_paths=(), triplet_paths=(), modes=None, masses=None,
                      omega=None, rotation=None, direct=True, *, numerics, below_gap='refuse'):
    """The Condon element of a CC2 spectrum and its derivative by Eq. (1) (module docstring), the dict of
    `adc2_spin_vibronic.adc2_spin_vibronic`: 'v0', 'v0_vector', 'dv_cart' (natm, 3, 3), 'paths', 'couplings',
    'soc', 'direct', 'flags', 'undefined' (and the mode derivatives with modes, masses, omega)."""
    if getattr(spectrum, 'method', None) != 'cc2':
        raise ValueError(f'cc2_spin_vibronic takes a CC2 spectrum, not {getattr(spectrum, "method", None)!r}')
    term = declared_operator(numerics)
    C = np.asarray(spectrum.mf.mo_coeff)
    h_mo = np.einsum('xmn,mp,nq->xpq', soc_operator(spectrum.mol, spectrum.mf.make_rdm1(), **term), C, C,
                     optimize=True)
    pairs = [(singlet, triplet)] + [(singlet, n) for n in triplet_paths] + [(m, triplet) for m in singlet_paths]
    gam = spectrum.transition_densities(pairs + [(k, b) for b, k in pairs])
    v = {p: symmetrized_elements(h_mo, gam[p][1], gam[p[1], p[0]][1])[0] for p in pairs}
    flags, v_t, d_t, v_s, d_s = [], {}, {}, {}, {}
    for n in triplet_paths:
        v_t[n] = v[singlet, n]
        _, info = derivative_coupling(spectrum, n, triplet, below_gap=below_gap)
        d_t[n] = info['average']
        flags += info['flags']
        _check_average(info, (n, triplet), flags)
    for m in singlet_paths:
        v_s[m] = v[m, triplet]
        _, info = derivative_coupling(spectrum, m, singlet, below_gap=below_gap)
        d_s[m] = info['average']
        flags += info['flags']
        _check_average(info, (m, singlet), flags)
    paths = {_label(n): second_order_derivative({}, {n: v_t[n]}, {}, {n: d_t[n]}) for n in v_t}
    paths.update({_label(m): second_order_derivative({m: v_s[m]}, {}, {m: d_s[m]}, {}) for m in v_s})
    D = None
    if direct:
        D_st, i1 = direct_term(spectrum, singlet, triplet, numerics=numerics)
        D_ts, i2 = direct_term(spectrum, triplet, singlet, numerics=numerics)
        flags += i1['flags'] + i2['flags']
        a = np.einsum('xpq,pq->x', h_mo, gam[singlet, triplet][1])
        b = np.einsum('xpq,pq->x', h_mo, gam[triplet, singlet][1])
        vs = v[singlet, triplet]
        with np.errstate(divide='ignore', invalid='ignore'):
            w_st = np.where(vs != 0, -b / (2.0 * vs), 0.0)
            w_ts = np.where(vs != 0, -a / (2.0 * vs), 0.0)
        D = D_st * w_st + D_ts * w_ts
    if not paths and D is None:
        raise ValueError('no path and no direct term: nothing to differentiate')
    dv = sum(paths.values(), np.zeros((spectrum.mol.natm, 3, 3)))
    if D is not None:
        dv = dv + D
    v0 = v[singlet, triplet]
    out = {'v0': float(np.linalg.norm(v0)), 'v0_vector': v0, 'dv_cart': dv, 'paths': paths, 'direct': D,
           'couplings': {_label(k): x for k, x in {**d_s, **d_t}.items()},
           'soc': {_label(k): x for k, x in {**v_s, **v_t}.items()}, 'flags': flags,
           'undefined': {_label(k): True for k, x in {**d_s, **d_t}.items() if not np.isfinite(x).all()}}
    if modes is not None:
        out['dv_dq_vector'], out['dv_dq'] = mode_derivatives(dv, modes, masses, omega, rotation)
        out['dv_dq_paths'] = {k: mode_derivatives(p, modes, masses, omega, rotation)[1] for k, p in paths.items()}
    return out
