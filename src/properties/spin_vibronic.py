"""Second-order spin-vibronic coupling: the nuclear derivative of <S|H_SO|T>
from the analytic derivative couplings, with no displaced solve.

THE ELEMENT AND ITS DERIVATIVE. With V^eta(Q) = <S1(Q)|H_SO^eta|T1(Q)> the
spin-factored real three-vector of `spin_orbit` (|V|^2 = sum_eta V_eta^2), real
states and the resolution of identity inserted on each side,

    dV^eta/dQ_k = sum_{n != 1} d^T_{n1,k} V^eta(S1, T_n)            (1)
                + sum_{m != 1} d^S_{m1,k} V^eta(S_m, T1)
                + D^eta_k

with d_{n1,k} = <n|d/dQ_k 1> = <n|dH/dQ_k|1> / (E_1 - E_n). The first sum is
the second-order spin-vibronic term of Penfold, Gindensperger, Daniel and
Marian, Chem. Rev. 118, 6975 (2018),

    V_SO(S1, T_n) V_vib(T_n, T1) / (E_T1 - E_Tn),

spin-orbit coupling into a higher triplet that the promoting mode mixes back
into T1 (Etherington, Gibson, Monkman and Penfold, Nat. Commun. 7, 13680
(2016); Gibson and Penfold, Phys. Chem. Chem. Phys. 19, 8428 (2017)). The
second sum is the same path through the excited singlets. D holds the rest:
the operator's own geometry dependence and the occupied-virtual orbital
rotation, which reaches S1 x T1 through the ground state and through the
doubly excited configurations.

THE GROUND STATE IS NOT A PATH ON ITS OWN. <S0|d/dQ S1> <S0|H_SO|T1> is the S0
half of that rotation; its doubles half, which a singles manifold cannot hold,
cancels most of it. On twisted formaldehyde (BSE@G0W0/cc-pVDZ) the S0 term
alone is ten times the element's finite difference, so it stays in D.

TRUNCATION. The usual form keeps T2 and S2. That is the leading term when T2
is close to T1, because d_21 grows as 1/(E_T2 - E_T1) while the rest is
bounded: on formaldehyde with T2 85 meV above T1 the T2 + S2 truncation
matches the element's finite difference to 1.3%, at 0.53 eV to 22% with an
absolute residual of the same size. A pair S_n/T_n of one orbital character
enters with two large opposite paths, so truncate both manifolds at matching
states.

THE RATE. With dimensionless q_k = sqrt(omega_k) Q_k, `rates.spin_vibronic_rate`
takes |dV/dq_k| = |dV/dQ_k| / sqrt(omega_k) as the Herzberg-Teller coupling,
added incoherently to the Condon channel.

WHY NOT THE NORM OVER A BLOCK. Differencing sum_{i,j in block} |V(S_i, T_j)|^2
over displaced geometries is invariant under any rotation among the block's
triplets, and the T1-T2 mixing a promoting mode causes is such a rotation: the
block norm cancels the term that carries reverse intersystem crossing in a
multiresonance emitter. A single element differenced with root following keeps
it; (1) is that element's derivative.

NEAR DEGENERACY. d_{n1} grows as 1/(E_1 - E_n), and once the vibronic
coupling is comparable to the gap the first-order mixing behind (1) is no
longer small. `path_ratio` reads that coupling-to-gap ratio off a path's own
derivative, and `mixed_weight` gives the exact thermal mixing of the two-state
linear vibronic pair, which saturates at 1/2 where (1) diverges.

SIGNS. Every d_{n1} V(S1, T_n) product is invariant under the sign of T_n, and
the whole sum flips with T1 as V(S1, T1) does, so (1) is consistent provided
the couplings and the elements come from the same Casida vectors: one
`StateManifold.evaluate`, never two solves.

One evaluation serves every mode: the shared forward pass, one reverse pass
and one Z-vector per coupling pair (T1-T2, S1-S2).

THE COMPLETE DERIVATIVE (direct='complete', Tamm-Dancoff). Eq. (1) with
every state and D is the element's own nuclear derivative, which is built
directly, V^eta = X_S^T M^eta X_T = sum_pq G_pq h^eta_pq
(`spin_orbit.element_weight`, `element_rhs`):

    dV/dR = (dX_S/dR) . b_S + (dX_T/dR) . b_T                  amplitudes
          + sum_pq W_pq U_pq                                  orbitals
          + sum_mn (C G C^T)_mn dh_mn/dR |_(density fixed)     operator

b = dV/dX at a fixed operator. The amplitude terms are each root's response
folded through its chain (`gradients.gwbse.element_derivative`, asked of
the evaluation with `element_requests`): the roots the solve holds, inverted
spectrally ('held': the amplitude part of Eq. (1) summed over all of them),
and the rest of the space by conjugate gradients ('rest'). The orbital term
takes W = h G^T + h^T G plus the density the two-electron term is built at
(`spin_orbit_mean_field.mean_field_adjoint`, 4 C^T A C on the occupied
columns), U the canonical motion of the mean field's coefficients
(`orbital_coupling.rotation_contraction`, two Z-vectors). The operator term
is a Richardson difference of the AO operator at the fixed density, its
one- and two-electron terms apart on the steps the run's numerics names
(`spin_orbit.richardson_operator_derivative`): the one piece that is not
analytic, its steps and their measured floors recorded (the X2C one-electron
term 3e-5 of itself at 0.04 Bohr, its decoupling's noise; the others 2e-9).
The parts are kept apart (COMPLETE_PARTS), and their sum is 'dv_cart'. Full BSE is refused: its amplitude response needs the
(A, B) pair.
"""
import numpy as np
from scipy.special import k0e

from src.Base.numerics.constants import BOLTZMANN_HARTREE_PER_KELVIN
from src.Base.orbital_spaces import occupied_count
from src.Base.pyscf.spin_orbit_mean_field import mean_field_adjoint
from src.gradients.gwbse.element_derivative import ElementRequest
from src.gradients.orbital_coupling import rotation_contraction
from src.gradients.surface import require
from src.properties.spin_orbit import (SOC_PREFACTOR, declared_operator, element_rhs,
                                       element_weight,
                                       richardson_operator_derivative,
                                       soc_operator_mo, soc_vectors)
from src.properties.franck_condon import bose, require_vibrational_modes
from src.properties.vibronic import project_coupling
from src.SingleReference.LinearResponse.linear_response import (
    check_normalization)


def second_order_derivative(v_singlet_paths, v_triplet_paths, d_singlet,
                            d_triplet, direct=None):
    """(natm, 3, 3) dV^eta/dR_{A,x} of one S-T element by Eq. (1), Hartree/Bohr.

    v_triplet_paths: {n: (3,) V(S, T_n)}; d_triplet: {n: (natm, 3)
        d_{n,T} = <T_n|d/dR T>}, the intermediate triplets.
    v_singlet_paths: {m: (3,) V(S_m, T)}; d_singlet: {m: (natm, 3)
        d_{m,S} = <S_m|d/dR S>}, the intermediate excited singlets.
    direct: optional (natm, 3, 3) remainder D of Eq. (1).

    Last axis eta, the spin-orbit component.
    """
    if set(v_triplet_paths) != set(d_triplet):
        raise ValueError(f'triplet paths {sorted(v_triplet_paths)} and '
                         f'couplings {sorted(d_triplet)} differ')
    if set(v_singlet_paths) != set(d_singlet):
        raise ValueError(f'singlet paths {sorted(v_singlet_paths)} and '
                         f'couplings {sorted(d_singlet)} differ')
    terms = [np.asarray(d_triplet[n], float)[..., None]
             * np.asarray(v_triplet_paths[n], float) for n in d_triplet]
    terms += [np.asarray(d_singlet[m], float)[..., None]
              * np.asarray(v_singlet_paths[m], float) for m in d_singlet]
    if direct is not None:
        terms.append(np.asarray(direct, float))
    if not terms:
        raise ValueError('no path and no direct term: nothing to differentiate')
    return np.sum(terms, axis=0)


def path_ratio(dv_dq_path, omega, v_path, temperature):
    """r, the coupling-to-gap ratio of one second-order path.

    A path derivative is dV/dq_k = kappa_k V_path / Delta E, kappa_k the
    linear vibronic coupling <n|dH/dq_k|1> between the crossing's state and
    the path state n a gap Delta E away, so

        r^2 = sum_k (n_k + 1/2) |dV/dq_k|^2 / |V_path|^2
            = <(kappa . q)^2> / Delta E^2

    over the initial state's thermal ensemble (n_k its Bose factors): the
    mixing second-order theory assumes small, read off the path itself.
    dv_dq_path: |dV/dq_k| of the path (`mode_derivatives`), Hartree; omega:
    those modes, Hartree; v_path: |V| between the other state of the
    crossing and the path state, Hartree. inf where v_path is zero and the
    path is not.
    """
    g = np.asarray(dv_dq_path, float)
    w = np.asarray(omega, float)
    require_vibrational_modes(w, 'path_ratio')
    weight = float((g ** 2 * (bose(w, BOLTZMANN_HARTREE_PER_KELVIN
                                   * float(temperature)) + 0.5)).sum())
    if weight == 0.0:
        return 0.0
    if v_path == 0.0:
        return np.inf
    return float(np.sqrt(weight) / abs(v_path))


def mixed_weight(ratio):
    """<sin^2 theta>, the thermal weight of the path state in the crossing's
    state of a two-state linear vibronic pair at coupling-to-gap ratio r
    (`path_ratio`), exact.

    The pair's 2 x 2 Hamiltonian [[0, u], [u, Delta E]] mixes by
    cos 2 theta = Delta E / sqrt(Delta E^2 + 4 u^2), and u = kappa . q is
    Gaussian over the harmonic ensemble with variance (r Delta E)^2, so with
    a = 4 r^2

        <cos 2 theta> = e^{1/4a} K_0(1/4a) / sqrt(2 pi a),

    and <sin^2 theta> = (1 - <cos 2 theta>) / 2: r^2 - 9 r^4 + ... for a
    weak coupling (second order is its first term), 1/2 at r -> inf (two
    degenerate states fully mixed). Below r = 1e-3 the series is summed
    (r^2 - 9 r^4 + 150 r^6), where the closed form would lose digits.
    """
    r = float(ratio)
    if r < 0.0:
        raise ValueError(f'a coupling-to-gap ratio is not negative: {r}')
    if np.isinf(r):
        return 0.5
    if r < 1e-3:
        r2 = r * r
        return r2 * (1.0 - 9.0 * r2 + 150.0 * r2 * r2)
    a = 4.0 * r * r
    return 0.5 * (1.0 - k0e(0.25 / a) / np.sqrt(2.0 * np.pi * a))


def mode_derivatives(dv_cart, modes, masses, omega, rotation=None):
    """((nmode, 3) dV^eta/dq_k, (nmode,) |dV/dq_k|) on dimensionless modes.

    dq_k = sqrt(omega_k) dQ_k with Q_k mass-weighted, so the Cartesian
    derivative is projected like a gradient (`vibronic.project_coupling`) and
    divided by sqrt(omega_k); |dV/dq_k| is what `rates.spin_vibronic_rate`
    takes. Every mode must be a vibration (`require_vibrational_modes`).

    rotation: the (3, 3) Kabsch matrix of `vibronic.align_to(...,
    return_rotation=True)` when the couplings were computed in another frame
    than the modes'; a per-atom vector v goes to v @ rotation.
    """
    dv = np.asarray(dv_cart, float)
    if rotation is not None:
        dv = np.einsum('axe,xy->aye', dv, np.asarray(rotation, float))
    w = np.asarray(omega, float)
    require_vibrational_modes(w, 'mode_derivatives')
    out = np.zeros((len(w), dv.shape[-1]))
    for eta in range(dv.shape[-1]):
        proj = project_coupling(dv[..., eta], modes, masses)
        out[:, eta] = proj / np.sqrt(w)
    return out, np.linalg.norm(out, axis=1)


def _root(ev, key):
    """(spin, X, Y, omega) of state `key` of a `StateEvaluation`."""
    spin = ev.target[key][0]
    om, x, y = ev.spectrum[spin]
    r = ev.root[key]
    return spin, x[:, r], y[:, r], float(om[r])


def merge_scf_flags(held, flags):
    """Append to `held` each of `flags` (a coupling's or force's
    `scf_flags`) not held yet, by where and residual; returns `held`."""
    for flag in flags or ():
        key = (flag.get('where'), flag.get('residual'))
        if all((f.get('where'), f.get('residual')) != key for f in held):
            held.append(flag)
    return held


def _condon(ev, h_mo, singlet, triplet):
    """(V(S, T), (X_S, Y_S), (X_T, Y_T)) off `ev`: the Condon element's
    vector and the two roots it is taken between, each checked for its spin
    and its normalization."""
    for key, spin in ((singlet, 'singlet'), (triplet, 'triplet')):
        if ev.target[key][0] != spin:
            raise ValueError(f'{key!r} is not a {spin}')
    _, xs, ys, _ = _root(ev, singlet)
    _, xt, yt, _ = _root(ev, triplet)
    check_normalization(np.c_[xs], np.c_[ys])
    check_normalization(np.c_[xt], np.c_[yt])
    return (soc_vectors(h_mo, occupied_count(ev.mf), (xs, ys), (xt, yt)),
            (xs, ys), (xt, yt))


def condon_element(ev, h_mo, singlet, triplet):
    """(|V(S, T)|, V(S, T)) off ONE evaluation, the spin-orbit element alone:
    what an evaluation with no derivative coupling (no adjoint) still gives
    of `spin_vibronic_coupling`."""
    v0 = _condon(ev, h_mo, singlet, triplet)[0]
    return float(np.linalg.norm(v0)), v0


#: The parts of the complete derivative, in the order they are summed: the
#: amplitude responses (the held roots, the rest of the space), the orbitals,
#: and the operator's one- and two-electron terms.
COMPLETE_PARTS = ('held', 'rest', 'orbital', 'operator_one_electron',
                  'operator_two_electron')


def element_label(singlet, triplet, side, eta):
    """The `StateEvaluation.element_response` label of one amplitude
    response of <singlet|H_SO^eta|triplet>: side 'singlet' or 'triplet'."""
    return ('soc_element', singlet, triplet, side, int(eta))


def element_requests(operator, pairs, below_gap='undefined'):
    """The `StateManifold.evaluate(elements=)` callable of the complete
    derivative of each (singlet, triplet) of `pairs` (module docstring):
    at the evaluation, the declared operator (`spin_orbit.declared_operator`
    keywords) in its orbitals and, per pair, component and root, the
    element's derivative with respect to that root's amplitudes."""
    pairs = tuple(tuple(p) for p in pairs)

    def requests(ev):
        h_mo = soc_operator_mo(ev.mf, ev.mol, **operator)
        nocc = occupied_count(ev.mf)
        out = []
        for singlet, triplet in pairs:
            (xs, ys), (xt, yt) = _condon(ev, h_mo, singlet, triplet)[1:]
            _require_tda(ys, yt)
            b_s, b_t = element_rhs(h_mo, nocc, xs, xt)
            for eta in range(3):
                out.append(ElementRequest(
                    element_label(singlet, triplet, 'singlet', eta), singlet,
                    b_s[eta], below_gap))
                out.append(ElementRequest(
                    element_label(singlet, triplet, 'triplet', eta), triplet,
                    b_t[eta], below_gap))
        return out
    return requests


def _require_tda(*ys):
    if any(np.any(np.asarray(y)) for y in ys):
        raise ValueError("direct='complete' is the Tamm-Dancoff element's "
                         "derivative; these roots carry Y (full BSE), whose "
                         "amplitude response needs the (A, B) pair")


def complete_derivatives(ev, pairs, numerics):
    """{(singlet, triplet): out} the complete derivative of each element of
    `pairs` off ONE evaluation that folded `element_requests(operator,
    pairs)` (module docstring), the operator the run's `numerics` declares
    (`spin_orbit.declared_operator`) and its difference's steps, one
    operator difference for all of them.

    out: 'dv_cart' (natm, 3, 3) the sum of 'parts' {COMPLETE_PARTS: (natm,
    3, 3)}, 'v0_vector' (3,), 'response' {(side, eta): the response's info},
    'undefined' (a held root within COUPLING_GAP_MIN: every part NaN),
    'operator_numerics' the operator difference's record (per term: the
    operator, the step, the Richardson pair and its floor)."""
    operator = declared_operator(numerics)
    pairs = tuple(tuple(p) for p in pairs)
    mol, mf = ev.mol, ev.mf
    nocc = occupied_count(mf)
    c = np.asarray(mf.mo_coeff, float)
    dm = mf.make_rdm1()
    h_mo = soc_operator_mo(mf, mol, **operator)
    weights, held = [], {}
    for singlet, triplet in pairs:
        v0, (xs, ys), (xt, yt) = _condon(ev, h_mo, singlet, triplet)
        _require_tda(ys, yt)
        g = element_weight(nocc, xs, xt)
        weights.append(c @ g @ c.T)
        held[(singlet, triplet)] = (v0, g)
    op, op_numerics = richardson_operator_derivative(mol, dm, weights, operator,
                                                     numerics)
    out = {}
    for i, (singlet, triplet) in enumerate(pairs):
        v0, g = held[(singlet, triplet)]
        parts = {k: np.zeros((mol.natm, 3, 3)) for k in COMPLETE_PARTS}
        response, undefined = {}, False
        for eta in range(3):
            for side in ('singlet', 'triplet'):
                label = element_label(singlet, triplet, side, eta)
                if label not in ev.element_response:
                    raise ValueError(
                        f'the evaluation folded no response {label!r}: '
                        f'evaluate it with elements=element_requests('
                        f'operator, {pairs!r})')
                got = ev.element_response[label]
                parts['held'][..., eta] += got['held']
                parts['rest'][..., eta] += got['rest']
                response[(side, eta)] = got['info']
                undefined |= bool(got['info']['undefined'])
        a_adj = (None if operator['two_electron'] is None else
                 SOC_PREFACTOR * mean_field_adjoint(
                     mol, weights[i], operator['two_electron'],
                     auxbasis=operator['auxbasis']))
        for eta in range(3):
            h = h_mo[eta]
            w = h @ g.T + h.T @ g
            if a_adj is not None:
                w[:, :nocc] += 4.0 * (c.T @ a_adj[eta] @ c)[:, :nocc]
            parts['orbital'][..., eta] = rotation_contraction(mol, mf, nocc, w,
                                                              ev.numerics)
        for term in ('one_electron', 'two_electron'):
            if op[term] is not None:
                parts[f'operator_{term}'] = op[term][i]
        if undefined:
            parts = {k: np.full_like(v, np.nan) for k, v in parts.items()}
        out[(singlet, triplet)] = {
            'dv_cart': sum(parts[k] for k in COMPLETE_PARTS), 'parts': parts,
            'v0_vector': v0, 'response': response, 'undefined': undefined,
            'operator_numerics': op_numerics}
    return out


def spin_vibronic_coupling(ev, h_mo, singlet, triplet, singlet_paths=(),
                           triplet_paths=(), modes=None, masses=None,
                           omega=None, rotation=None, direct=None,
                           below_gap='refuse', numerics=None, complete=None):
    """Condon element and its second-order derivative off ONE evaluation.

        man = StateManifold(chain, states=(S1, S2, T1, T2))
        ev = man.evaluate(couplings=((S2, S1), (T2, T1)))
        h_mo = spin_orbit.soc_operator_mo(
            ev.mf, ev.mol, **spin_orbit.declared_operator(numerics))
        out = spin_vibronic_coupling(ev, h_mo, S1, T1, (S2,), (T2,),
                                     modes=modes, masses=masses, omega=omega)
        rates.spin_vibronic_rate(dE, out['v0'], out['dv_dq'], omega, rho, T)

    with S1 = ('singlet', 0) etc. `singlet_paths`/`triplet_paths` are the
    intermediate states of Eq. (1) as keys of `ev`; each needs its pair with
    `singlet`/`triplet` in `ev.interstate`. `direct` is the optional remainder
    D, (natm, 3, 3), in the frame of `ev`, or 'complete': 'dv_cart' is then
    the element's complete derivative (module docstring), read off `ev`'s
    folded responses with the run's `numerics` and `complete`
    (`complete_derivatives` of this pair, computed here where None), with
    'parts' its parts (COMPLETE_PARTS), 'operator_numerics' and 'model'
    'complete'; the paths are kept as the record's breakdown, not summed.

    Returns a dict: 'v0' |V(S, T)| and 'v0_vector', 'dv_cart' (natm, 3, 3),
    'paths' {label: (natm, 3, 3)} per intermediate state, 'couplings'
    {label: (natm, 3)} the d used, 'soc' {label: (3,)} the elements used,
    'scf_flags' the couplings' own (a mean field above `scf_force_tol`,
    warned about and carried on; empty when clean), and
    with modes, masses and omega given, 'dv_dq' (nmode,) and 'dv_dq_vector'
    (nmode, 3), plus 'dv_dq_paths' {label: (nmode,)}.

    below_gap: a path state closer to its state than COUPLING_GAP_MIN is
    refused ('refuse'), or its coupling is NaN and flagged ('undefined',
    `coupling_gap.gap_rule`), and so are the path's and the total
    derivative built on it; 'undefined' {label: True} names those paths.
    """
    coupling = require(ev, 'coupling', 'spin_vibronic_coupling')
    nocc = occupied_count(ev.mf)
    v0, (xs, ys), (xt, yt) = _condon(ev, h_mo, singlet, triplet)
    v_s, d_s, v_t, d_t, labels = {}, {}, {}, {}, {}
    scf = []
    for key in triplet_paths:
        _, xn, yn, _ = _root(ev, key)
        v_t[key] = soc_vectors(h_mo, nocc, (xs, ys), (xn, yn))
        d_t[key], diags = coupling(key, triplet, below_gap=below_gap)
        merge_scf_flags(scf, diags.get('scf_flags'))
        labels[key] = f'{key[0]}{key[1] + 1}'
    for key in singlet_paths:
        _, xm, ym, _ = _root(ev, key)
        v_s[key] = soc_vectors(h_mo, nocc, (xm, ym), (xt, yt))
        d_s[key], diags = coupling(key, singlet, below_gap=below_gap)
        merge_scf_flags(scf, diags.get('scf_flags'))
        labels[key] = f'{key[0]}{key[1] + 1}'
    paths = {}
    for key in v_t:
        paths[labels[key]] = second_order_derivative({}, {key: v_t[key]}, {},
                                                     {key: d_t[key]})
    for key in v_s:
        paths[labels[key]] = second_order_derivative({key: v_s[key]}, {},
                                                     {key: d_s[key]}, {})
    extra = {}
    if isinstance(direct, str):
        if direct != 'complete':
            raise ValueError(f"direct={direct!r}: an array D, None or 'complete'")
        if complete is None:
            if numerics is None:
                raise ValueError("direct='complete' needs the run's numerics "
                                 "(its operator and the operator's steps)")
            complete = complete_derivatives(ev, ((singlet, triplet),), numerics)
        got = complete[(singlet, triplet)]
        dv = got['dv_cart']
        extra = {'parts': got['parts'], 'operator_numerics': got['operator_numerics'],
                 'response': got['response'], 'model': 'complete'}
    else:
        dv = second_order_derivative(v_s, v_t, d_s, d_t, direct)
        extra = {'model': 'paths' if direct is None else 'paths + D'}
    out = {'v0': float(np.linalg.norm(v0)), 'v0_vector': v0, 'dv_cart': dv,
           'paths': paths, **extra,
           'couplings': {labels[k]: v for k, v in {**d_s, **d_t}.items()},
           'soc': {labels[k]: v for k, v in {**v_s, **v_t}.items()},
           'scf_flags': scf,
           'undefined': {labels[k]: True for k, v in {**d_s, **d_t}.items()
                         if not np.isfinite(v).all()}}
    if modes is not None:
        out['dv_dq_vector'], out['dv_dq'] = mode_derivatives(
            dv, modes, masses, omega, rotation)
        out['dv_dq_paths'] = {k: mode_derivatives(p, modes, masses, omega,
                                                  rotation)[1]
                              for k, p in paths.items()}
    return out
