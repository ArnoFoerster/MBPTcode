"""Second-order spin-vibronic coupling of ADC(2): the nuclear derivative of
<S|H_SO|T> of one spectrum (gradients.adc.ee_spectrum.ADC2Spectrum), by Eq.
(1) of `properties.spin_vibronic`,

    dV/dQ = sum_n d^T_n1 V(S, T_n) + sum_m d^S_m1 V(S_m, T) + D,

with the analytic ADC(2) derivative couplings (gradients.adc.ee_coupling:
d = <n|dM|1> / (E_1 - E_n) of the ISR eigenvectors, the symmetric gauge) and
the spin-orbit elements of the ISR transition densities (V the spin density
contracted with the declared operator, `spin_orbit.density_vector`).

THE REMAINDER D is the derivative of the element at fixed ISR eigenvectors
(singles and doubles of both roots held), in the same gauge as d, so that
the sum over every state of the secular matrix plus D is the element's
derivative:

    V = sum_pq h_pq(R) gamma_pq(X_S, X_T; tau, ts, t1_2)

moves through
  - the amplitudes of the ISR transition density (tau, ts, t1_2;
    SingleReference.ADC.eeADC.ee_transition_adjoint), which move with the
    orbitals and the factors;
  - the orbitals of h in the molecular-orbital basis, and the ground-state
    density of its two-electron mean-field term
    (`spin_orbit_mean_field.mean_field_adjoint`);
both through one correlation force per spin-orbit component (its Z-vector
the orbital response, `df_correlation_force_tiled.correlation_force`), and
  - the operator's own nuclear derivative at fixed orbitals and density,
    sum P dh_AO/dR (P = C gamma C^T), by central differences of the AO
    operator, the Richardson derivative GW-BSE takes
    (`spin_orbit.richardson_operator_derivative`: each term differenced
    apart over (h, 2h) on the step the run's numerics names, X2C on its
    longer one, since its decoupling leaves ~1e-12 Ha of noise per operator
    element; the displaced builds spread over the ranks, and one set of them
    serves every pair of a minimum, `shared_operator_derivatives`): neither
    the X2C one-electron term nor the two-electron term has analytic
    derivative integrals here.

IN A CONTINUUM the spectrum's field is held fixed and its own derivative left
out (gradients.adc.ee_coupling, the GW-BSE convention at a scheme-B
minimum); D takes the same convention.

THE COMPLETE DERIVATIVE (direct='complete', as `spin_vibronic
.spin_vibronic_coupling` takes it). The sum over every state is the response
of the two roots' eigenvectors over the whole space of the secular matrix,
singles and doubles, one linear solve per root and component
(gradients.adc.ee_element_response), in the gauge of D: 'dv_cart' is then
that response plus D, the element's own derivative with no path left out, its
parts (ADC2_COMPLETE_PARTS) kept apart, and the paths stay as the record's
breakdown, not summed.

THE PATHS. The usual truncation keeps the triplet and the singlet above the
crossing's states (T2 and S2 at an S1-T1 crossing), the leading term near a
T1-T2 degeneracy (`spin_vibronic`, TRUNCATION); the record's paths are those,
labelled as GW-BSE's ('triplet2', 'singlet2'). Plain ADC(2) only: SCS-ADC(2)
has no spin-orbit coupling (`photophysics.minimum.SCS_SOC_REFUSAL`).
"""
import numpy as np
from pyscf import df as pyscf_df

from src.Base.pyscf.spin_orbit_mean_field import mean_field_adjoint
from src.Base.utils.parallel.mpi_grid import lockstep
from src.SingleReference.ADC.eeADC.ee_transition_adjoint import amplitude_adjoint
from src.gradients import df_correlation_force_tiled as tcf
from src.gradients.adc.ee_coupling import derivative_coupling
from src.gradients.adc.ee_element_response import element_response
from src.gradients.adc.ee_spectrum import require_solving_comm
from src.gradients.df_factors import DFFactors
from src.properties.spin_orbit import (SOC_PREFACTOR, declared_operator, density_vector,
                                       richardson_operator_derivative, soc_operator)
from src.properties.spin_vibronic import mode_derivatives, second_order_derivative


#: The parts of the complete derivative, in the order they are summed: the
#: eigenvectors of the two roots, D's amplitudes, orbitals and density, and
#: D's operator term.
ADC2_COMPLETE_PARTS = ('states', 'orbital', 'operator')


def _label(key):
    return f'{key[0]}{key[1] + 1}'


def operator_weight(spectrum, singlet, triplet):
    """(nao, nao) P = C gamma C^T, the AO weight of the operator's own
    derivative in D for <singlet|H_SO|triplet> (the spin transition
    density's)."""
    C = np.asarray(spectrum.mf.mo_coeff)
    return C @ spectrum.transition_density(singlet, triplet)[1] @ C.T


def shared_operator_derivatives(spectrum, pairs, *, numerics):
    """({pair: (natm, 3, 3)}, record): the operator's own derivative of D
    (`direct_term`) for every (singlet, triplet) of `pairs`, both terms of
    the operator `numerics` declares summed, by the Richardson derivative
    of `spin_orbit.richardson_operator_derivative` on their stacked weights:
    ONE displaced build of each term per displacement and step serves every
    pair. record: that call's numerics record (per term the steps and the
    measured floor)."""
    pairs = [tuple(p) for p in pairs]
    mol, mf = spectrum.mol, spectrum.mf
    P = np.array([operator_weight(spectrum, s, t) for s, t in pairs])
    parts, record = richardson_operator_derivative(
        mol, mf.make_rdm1(), P, declared_operator(numerics), numerics)
    out = sum(d for d in parts.values() if d is not None)
    return dict(zip(pairs, out)), record


def direct_term(spectrum, singlet, triplet, *, numerics, operator=None):
    """(D (natm, 3, 3), info): the remainder of Eq. (1) for <singlet|H_SO|
    triplet> of `spectrum` (module docstring), Hartree/Bohr, last axis the
    spin-orbit component; the operator `numerics` declares. info: the
    correlation forces' flags, the three parts (natm, 3, 3) 'response' (the
    amplitudes, orbitals and density through the Z-vector) and 'operator'.
    operator: that part already built for this pair, shared with other
    pairs (`shared_operator_derivatives`); None builds it here."""
    if singlet[0] != 'singlet' or triplet[0] != 'triplet':
        raise ValueError(f'D takes a singlet and a triplet, not {singlet!r}, {triplet!r}')
    require_solving_comm(spectrum, 'the ADC(2) spin-vibronic remainder D')
    mol, mf, nf = spectrum.mol, spectrum.mf, spectrum.frozen
    C = np.asarray(mf.mo_coeff)
    nocc = mol.nelectron // 2
    term = declared_operator(numerics)
    dm = mf.make_rdm1()
    h_ao = soc_operator(mol, dm, **term)
    h_mo = np.einsum('xmn,mp,nq->xpq', h_ao, C, C, optimize=True)
    gamma = spectrum.transition_density(singlet, triplet)[1]       # spin, MO, full
    P = C @ gamma @ C.T
    roots = {singlet: spectrum.root(singlet), triplet: spectrum.root(triplet)}
    # the alpha block's weight: the spin density is (1 - s_S s_T) = 2 of it
    act = slice(nf, None)
    weights = [2.0 * h_mo[e][act, act] for e in range(3)]
    adj = amplitude_adjoint(roots, (singlet, triplet), weights, numerics=spectrum.numerics)
    A = None
    if term['two_electron'] is not None:
        A = SOC_PREFACTOR * mean_field_adjoint(mol, P, term['two_electron'],
                                               auxbasis=term['auxbasis'])
    op = roots[singlet][0]
    factors = DFFactors.of_fold(op)
    Bc = factors.core_factors(mol, mf, nf, spectrum.auxbasis) if nf else None
    auxmol = pyscf_df.addons.make_auxmol(mol, spectrum.auxbasis)
    flags = []
    response = np.zeros((mol.natm, 3, 3))
    for e, (g_oo, g_vv, GL, Goo, y, X) in enumerate(adj):
        h = h_mo[e]
        Y = h @ gamma.T + h.T @ gamma
        if A is not None:
            Y[:, :nocc] += 4.0 * (C.T @ A[e] @ C)[:, :nocc]
        d = tcf.FactoredDerivatives(g_oo, g_vv, GL, Goo, X, y)
        F, _, _ = tcf.correlation_force(mol, mf, factors, auxmol, d, nf, Bc, Y,
                                        numerics=spectrum.numerics, flags=flags)
        response[..., e] = F
    if operator is None:
        ops, _ = shared_operator_derivatives(spectrum, [(singlet, triplet)],
                                             numerics=numerics)
        operator = ops[singlet, triplet]
    response, operator = lockstep((response, np.asarray(operator, float)))
    return response + operator, {'flags': flags, 'response': response,
                                 'operator': operator}


def adc2_spin_vibronic(spectrum, singlet, triplet, singlet_paths=(), triplet_paths=(),
                       modes=None, masses=None, omega=None, rotation=None, direct=True,
                       *, numerics, below_gap='refuse', operator=None):
    """The Condon element <singlet|H_SO|triplet> of an ADC(2) spectrum and its
    derivative by Eq. (1) (module docstring), the dict of
    `spin_vibronic.spin_vibronic_coupling`: 'v0' |V| and 'v0_vector' (3,),
    'dv_cart' (natm, 3, 3) the paths plus D, 'paths' {label: (natm, 3, 3)},
    'couplings' {label: (natm, 3) d}, 'soc' {label: (3,) V}, 'direct' D (None
    with direct=False: the paths alone), 'flags' the couplings' and D's
    Z-vector flags; with modes, masses and omega, 'dv_dq' (nmode,),
    'dv_dq_vector' (nmode, 3) and 'dv_dq_paths'. singlet_paths, triplet_paths:
    the intermediate states (keys of the spectrum, the singlet's and the
    triplet's spin); the operator is the one `numerics` declares. below_gap:
    a path state closer to its state than COUPLING_GAP_MIN is refused
    ('refuse') or its coupling is NaN and flagged ('undefined',
    `coupling_gap.gap_rule`), and so are the path and the total built on it;
    'undefined' {label: True} names those paths. direct='complete': 'dv_cart'
    is the complete derivative (module docstring), with 'parts'
    {ADC2_COMPLETE_PARTS: (natm, 3, 3)}, 'response' the solves' record and
    'model' 'complete' ('paths + D' and 'paths' otherwise); a root of either
    spin within COUPLING_GAP_MIN of its state follows below_gap. operator: D's operator
    part for this pair already built with other pairs'
    (`shared_operator_derivatives`), None to build it in D."""
    if isinstance(direct, str) and direct != 'complete':
        raise ValueError(f"direct={direct!r}: True, False or 'complete'")
    if spectrum.method != 'adc2':
        raise ValueError(f'spin-vibronic coupling of a {spectrum.method!r} spectrum: only '
                         'plain ADC(2) has spin-orbit couplings')
    require_solving_comm(spectrum, 'the ADC(2) spin-vibronic coupling')
    term = declared_operator(numerics)
    C = np.asarray(spectrum.mf.mo_coeff)
    h_mo = np.einsum('xmn,mp,nq->xpq', soc_operator(spectrum.mol, spectrum.mf.make_rdm1(),
                                                    **term), C, C, optimize=True)
    pairs = ([(singlet, triplet)] + [(singlet, n) for n in triplet_paths]
             + [(m, triplet) for m in singlet_paths])
    gam = spectrum.transition_densities(pairs)
    v = {p: density_vector(h_mo, gam[p][1]) for p in pairs}
    flags = []
    v_t, d_t, v_s, d_s = {}, {}, {}, {}
    for n in triplet_paths:
        v_t[n] = v[singlet, n]
        d_t[n], info = derivative_coupling(spectrum, n, triplet,
                                           below_gap=below_gap)
        flags += info['flags']
    for m in singlet_paths:
        v_s[m] = v[m, triplet]
        d_s[m], info = derivative_coupling(spectrum, m, singlet,
                                           below_gap=below_gap)
        flags += info['flags']
    paths = {_label(n): second_order_derivative({}, {n: v_t[n]}, {}, {n: d_t[n]})
             for n in v_t}
    paths.update({_label(m): second_order_derivative({m: v_s[m]}, {}, {m: d_s[m]}, {})
                  for m in v_s})
    D = None
    if direct:
        D, info = direct_term(spectrum, singlet, triplet, numerics=numerics,
                              operator=operator)
        flags += info['flags']
    if not paths and D is None:
        raise ValueError('no path and no direct term: nothing to differentiate')
    dv = sum(paths.values(), np.zeros((spectrum.mol.natm, 3, 3)))
    if D is not None:
        dv = dv + D
    extra = {'model': 'paths' if D is None else 'paths + D'}
    if direct == 'complete':
        act = slice(spectrum.frozen, None)
        # the alpha block's weight, as in D
        states, got = element_response(spectrum, singlet, triplet,
                                       [2.0 * h_mo[e][act, act] for e in range(3)],
                                       below_gap=below_gap)
        flags += got['flags']
        parts = {'states': states, 'orbital': info['response'], 'operator': info['operator']}
        dv = sum(parts[k] for k in ADC2_COMPLETE_PARTS)
        extra = {'model': 'complete', 'parts': parts, 'response': got['response']}
    v0 = v[singlet, triplet]
    out = {'v0': float(np.linalg.norm(v0)), 'v0_vector': v0, 'dv_cart': dv,
           'paths': paths, 'direct': D, **extra,
           'couplings': {_label(k): x for k, x in {**d_s, **d_t}.items()},
           'soc': {_label(k): x for k, x in {**v_s, **v_t}.items()},
           'flags': flags,
           'undefined': {_label(k): True for k, x in {**d_s, **d_t}.items()
                         if not np.isfinite(x).all()}}
    if modes is not None:
        out['dv_dq_vector'], out['dv_dq'] = mode_derivatives(dv, modes, masses, omega,
                                                             rotation)
        out['dv_dq_paths'] = {k: mode_derivatives(p, modes, masses, omega, rotation)[1]
                              for k, p in paths.items()}
    return out
