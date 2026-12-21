"""evGW: the spectrum reinjected into G and P0 until it stops moving.

Two properties carry the gate, an identity and a divergence. The first cycle
screens with the mean field's own eigenvalues, so it is G0W0. The loop
converges only because the quasiparticle equation stays anchored on the mean
field while the screening follows the iterate; anchored on the iterate, each
cycle adds its own correction a second time and the gap runs away, which the
test asserts so that a dropped anchor is noticed.

evGW0 (`screening='fixed'`) is gated on the Casida problem being solved once
for the whole loop and on its gap landing between G0W0 and evGW. In a
continuum the reaction field's term follows the iterate under evGW, as W does,
and stays the mean field's under evGW0.

The `update=` window is gated on water, which owns a core state: outside the
window every orbital stays at its Kohn-Sham energy, while the default moves the
oxygen 1s by electronvolts.

Run: python tests/test_evgw.py
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from pyscf import dft, gto

from src.Base.numerics.constants import HARTREE_TO_EV, HARTREE_TO_MEV
from src.Base.environment_seam import attach_environment
from src.Base.numerics.numerics import Numerics
from src.environments.solvent_screening import SolventScreening
from src.SingleReference.GW.evGW import (EvGWNotConverged, evgw_eigenvalues,
                                         shifted_mean_field)
from src.SingleReference.GW.reaction_field import environment_quasiparticle_shift
from src.SingleReference.GW.imaginary_time import (DEFAULT_TAU_TARGET,
                                                   minimax_points_for_gw)
from src.SingleReference.GW.qp_energy import EVGW_MODES, calc_qp_energy
from src.SingleReference.GW.space_time import solve_qp_energy_space_time
import src.SingleReference.GW.qp_energy as qpe
import src.SingleReference.GW.space_time as gwst
import src.SingleReference.BSE.solve as dv
from tests.isdf_test_grid import g1, g1_route
from tests.pins import RECORDING_BLAS, matches
from tests.molecules import WATER, WATER_CS


MODES = sorted(set(EVGW_MODES.values()))


def truncated(mf, max_cycle, mol=None, **kwargs):
    """(eps, info) of a loop cut short at `max_cycle` cycles with tol = 0:
    the last iterate it returns with its warning, read only to test what one
    cycle does."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', EvGWNotConverged)
        eps, info = evgw_eigenvalues(mf, mf.mol if mol is None else mol, **g1_route(mf, kwargs.get('mode', 'space-time')), **kwargs, numerics=Numerics(evgw={'max_cycle': max_cycle, 'tol': 0.0}))
    assert not info['converged']
    return eps, info


def check(ok, label, detail=''):
    print(f"  [{'ok' if ok else 'FAIL'}] {label}" + (f'   ({detail})' if detail else ''))
    return bool(ok)


def build_reference():
    mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='cc-pvdz', verbose=0)
    m = dft.RKS(mol)
    m.xc = 'pbe0'
    m.conv_tol = 1e-12
    m.kernel()
    return m


def check_the_first_cycle_is_g0w0(mf):
    """Cycle one screens with the mean field's own spectrum, so it must
    reproduce the single-shot route: the same grid, the same anchor, the same
    call, to the round-off of the one unit conversion the dispatcher makes."""
    eps0 = np.asarray(mf.mo_energy, float)
    nocc = mf.mol.nelectron // 2
    states = np.arange(len(eps0))

    _, info = truncated(mf, max_cycle=1)
    one_cycle = info['eps_mean_field'] + info['shift']
    g0w0 = np.asarray(solve_qp_energy_space_time(mf, mf.mol, nocc, states, counts=g1(mf.mol)), float)
    d = np.abs(one_cycle[states] - g0w0).max()
    return check(d < 1e-12 * max(np.abs(g0w0).max(), 1.0),
                 'the first evGW cycle IS G0W0', f'max |d eps| {d:.1e} Ha')


def check_it_converges_and_opens_the_gap_beyond_g0w0(mf):
    """evGW screens with the opened gap, so P0 is less polarizable, W less
    screening, and the gap ends above the G0W0 one. A loop that came back below
    it would have the feedback backwards."""
    nocc = mf.mol.nelectron // 2
    ks_gap = (mf.mo_energy[nocc] - mf.mo_energy[nocc - 1]) * HARTREE_TO_EV
    eps, info = evgw_eigenvalues(mf, mf.mol, counts=g1(mf), numerics=Numerics(evgw={'max_cycle': 20}))
    ev_gap = (eps[nocc] - eps[nocc - 1]) * HARTREE_TO_EV
    first = info['eps_mean_field'] + np.asarray(
        truncated(mf, max_cycle=1)[1]['shift'])
    g0w0_gap = (first[nocc] - first[nocc - 1]) * HARTREE_TO_EV

    ok = check(info['converged'], 'the loop converges',
               f"{info['cycles']} cycles, last residual "
               f"{info['history'][-1] * HARTREE_TO_EV:.2e} eV")
    ok &= check(ev_gap > g0w0_gap > ks_gap,
                'KS < G0W0 < evGW on the gap',
                f'{ks_gap:.3f} < {g0w0_gap:.3f} < {ev_gap:.3f} eV')
    ok &= check(info['history'][-1] < info['history'][0],
                'the residual falls')
    return ok


#: Ha: the every-orbital loop's tolerance, 2.7 meV, above the cycle-to-cycle
#: motion of a high virtual whose root lies outside (0, 1] (a few 1e-4 eV)
#: and below the 1e-2 eV wandering a grid too narrow for the high virtuals
#: leaves.
WIDE_TOL = 1e-4


def check_the_whole_spectrum_converges_and_a_short_loop_says_it_did_not(mf):
    """The default decides convergence on the frontier pair; asked to decide
    it on every state the loop converges within max_cycle (20), and cut short
    it is refused with the residual rather than returned.

    Converging on every state needs W's frequency grid to span the range its
    transform to imaginary time is fitted over; frequencies built for the bare
    transition window leave the high virtuals wandering from cycle to cycle
    (near 1e-2 eV for all 20 cycles). With the grid as built it converges in
    10 cycles on the workstation and 13 on a cluster's MKL: the gate is
    convergence, not the count. It converges to WIDE_TOL, not the default
    EVGW_TOL (2.7e-4 eV): one high virtual's root carries Z = 1.22, outside
    (0, 1], and moves by 2e-4 to 1e-3 eV per cycle without settling, so the
    every-orbital residual sits at the default tolerance (2.4e-4 eV after 9
    cycles on OpenBLAS, 3.2e-4 eV after 20 on another run) and passes or not by
    the rounding of that one state.
    """
    nocc = mf.mol.nelectron // 2
    _, info = evgw_eigenvalues(mf, mf.mol, counts=g1(mf), numerics=Numerics(evgw={'max_cycle': 20}))
    ok = check(info['converged'] and set(info['converge_on']) == {nocc - 1, nocc},
               'convergence is decided on the HOMO and LUMO alone',
               f"converge_on={sorted(info['converge_on'])}")
    ok &= check(info['residual_untested'] > info['history'][-1],
                'and the rest of the spectrum reports its own, larger residual',
                f"{info['residual_untested'] * HARTREE_TO_EV:.3e} eV vs "
                f"{info['history'][-1] * HARTREE_TO_EV:.3e}")
    all_states = np.arange(len(np.asarray(mf.mo_energy)))
    _, wide = evgw_eigenvalues(mf, mf.mol, converge_on=all_states, counts=g1(mf), numerics=Numerics(evgw={'max_cycle': 20, 'tol': WIDE_TOL}))
    ok &= check(wide['converged'],
                'converging on every orbital converges too',
                f"{len(wide['history'])} cycles, "
                f"{wide['history'][-1] * HARTREE_TO_EV:.3e} eV")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        _, short = evgw_eigenvalues(mf, mf.mol, converge_on=all_states, counts=g1(mf), numerics=Numerics(evgw={'max_cycle': 3, 'tol': WIDE_TOL}))
    message = ' '.join(str(w.message) for w in caught
                       if issubclass(w.category, EvGWNotConverged))
    ok &= check(not short['converged']
                and 'not converged after 3 of max_cycle = 3 cycles' in message
                and short['history'][-1] > wide['history'][-1],
                'cut short, it warns with its residual and flags the record',
                message[:60])
    return ok


def check_the_anchor_is_what_makes_it_converge(mf):
    """The same loop driven by hand with the equation anchored on the iterate
    diverges, opening the gap by more than 1 eV every cycle; without this
    check, dropping `eps_anchor` would leave every other test here passing."""
    eps0 = np.asarray(mf.mo_energy, float)
    nocc = mf.mol.nelectron // 2
    states = np.arange(len(eps0))
    # the grid the loop freezes: sized from the mean field
    ntau = minimax_points_for_gw(eps0, nocc, mu=0.5 * (eps0[nocc - 1] + eps0[nocc]),
                                 target=DEFAULT_TAU_TARGET)[0]

    eps = eps0.copy()
    gaps = []
    for _ in range(4):
        # no eps_anchor: the route uses the iterate for both the screening and
        # the eps_p of w = eps_p + ..., which is the mistake
        w = np.asarray(solve_qp_energy_space_time(
            shifted_mean_field(mf, eps), mf.mol, nocc, states, numerics=Numerics(quadrature={'ntau_st': ntau}), counts=g1(mf.mol)), float)
        eps = eps.copy()
        eps[states] = w
        gaps.append(eps[nocc] - eps[nocc - 1])

    steps = np.diff(gaps)
    _, good = evgw_eigenvalues(mf, mf.mol, counts=g1(mf), numerics=Numerics(evgw={'max_cycle': 20}))
    ok = check((steps > 0).all() and steps.min() * HARTREE_TO_EV > 1.0,
               'anchored on the ITERATE the gap runs away, > 1 eV per cycle',
               ' '.join(f'{s * HARTREE_TO_EV:+.2f}' for s in steps) + ' eV')
    ok &= check(good['converged'] and good['history'][-1] < good['history'][1] / 5.0,
                'anchored on the MEAN FIELD it converges')
    return ok


def check_the_quadrature_is_frozen_on_the_anchor(mf):
    """A grid re-derived per cycle shrinks as the gap opens, so the fixed point
    would depend on the schedule that reached it. The space-time route sizes
    its grid from the anchor when one is given: on a spectrum whose gap is
    opened by 30 eV it keeps the mean field's count, and without the anchor it
    wants fewer points for the narrower ratio e_max/e_min."""
    eps0 = np.asarray(mf.mo_energy, float)
    nocc = mf.mol.nelectron // 2
    states = np.arange(len(eps0))
    opened = eps0.copy()
    opened[nocc:] += 30.0 / HARTREE_TO_EV
    t_mf, t_free, t_anchored = {}, {}, {}
    solve_qp_energy_space_time(mf, mf.mol, nocc, states, timings=t_mf, counts=g1(mf.mol))
    solve_qp_energy_space_time(shifted_mean_field(mf, opened), mf.mol, nocc,
                               states, timings=t_free, counts=g1(mf.mol))
    solve_qp_energy_space_time(shifted_mean_field(mf, opened), mf.mol, nocc,
                               states, eps_anchor=eps0, timings=t_anchored, counts=g1(mf.mol))
    return check(t_anchored['ntau_auto'] == t_mf['ntau_auto']
                 and t_free['ntau_auto'] < t_mf['ntau_auto'],
                 'the tau grid follows the anchor, not the iterate',
                 f"mean field {t_mf['ntau_auto']}, anchored "
                 f"{t_anchored['ntau_auto']}, free {t_free['ntau_auto']}")


def check_every_orbital_is_updated(mf):
    """G and P0 are built from the whole spectrum, so a partial update leaves
    the rest screening at mean-field values and the result is not evGW."""
    _, info = truncated(mf, max_cycle=2)
    n = len(np.asarray(mf.mo_energy))
    return check(np.array_equal(info['states'], np.arange(n))
                 and (np.abs(info['shift']) > 0).all(),
                 'every orbital moves, so every orbital screens',
                 f"smallest |shift| {np.abs(info['shift']).min() * HARTREE_TO_EV:.3f} eV")


def check_diis_reaches_the_same_fixed_point_in_fewer_cycles(mf):
    """A fixed point reached faster must be the same fixed point; an
    accelerator that moved the answer would be extrapolating a different map.
    The comparison is against the damped linear mixing DIIS replaces, since on
    a two-electron system the undamped iteration already converges in five."""
    plain_eps, plain = evgw_eigenvalues(mf, mf.mol, counts=g1(mf), numerics=Numerics(evgw={'max_cycle': 40, 'diis_size': 0, 'damping': 0.5}))
    diis_eps, diis = evgw_eigenvalues(mf, mf.mol, counts=g1(mf), numerics=Numerics(evgw={'max_cycle': 40}))
    nocc = mf.mol.nelectron // 2
    worst = max(abs(plain_eps[p] - diis_eps[p]) * HARTREE_TO_EV
                for p in (nocc - 1, nocc))
    ok = check(plain['converged'] and diis['converged']
               and diis['cycles'] < plain['cycles'],
               'DIIS converges in fewer cycles than damped mixing',
               f"{diis['cycles']} vs {plain['cycles']}")
    ok &= check(worst < 1e-3, 'to the same fixed point', f'{worst:.1e} eV')
    return ok


def check_the_shift_view_does_not_move_the_original(mf):
    """The loop builds one of these per cycle; mutating the caller's mean field
    would leave it holding a spectrum from an abandoned iterate."""
    before = np.asarray(mf.mo_energy, float).copy()
    view = shifted_mean_field(mf, before + 0.1)
    return check(np.array_equal(np.asarray(mf.mo_energy, float), before)
                 and np.allclose(np.asarray(view.mo_energy, float), before + 0.1)
                 and view.mo_coeff is mf.mo_coeff and view.mol is mf.mol,
                 'the shifted view shares everything but the spectrum')


def check_the_shift_view_builds_j_and_k_on_the_direct_path(mf):
    """A molecule too large for in-core J/K takes PySCF's direct branch, which
    reads the optimizer the mean field caches; a view made through the pickle
    hooks arrives without it and the static correction of every cycle raises.
    `max_memory = 0` with no cached ERI forces that branch on the small
    reference; the view shares the reference's ERI until it is cleared, and
    the in-core branch would store a fresh one, so an ERI still absent after
    the build is the witness that the direct branch ran."""
    view = shifted_mean_field(mf, np.asarray(mf.mo_energy, float))
    view.max_memory = 0
    view._eri = None
    dm = mf.make_rdm1(mf.mo_coeff, mf.mo_occ)
    try:
        v_direct = view.get_veff(mf.mol, dm)
        ok = (np.allclose(v_direct, mf.get_veff(mf.mol, dm), atol=1e-10)
              and view._eri is None)
        detail = f'direct and in-core V_Hxc agree, ERI cached: {view._eri is not None}'
    except AttributeError as err:
        ok, detail = False, f'direct get_veff raised: {err}'
    return check(ok, 'the shifted view builds V_Hxc on the direct J/K path',
                 detail)


def check_g0w0_is_unchanged_when_the_anchor_is_not_given(mf):
    """Anchoring the single-shot route on the mean field's own eigenvalues is
    the unanchored call: two solves of the same roots, so to a few ulp
    (`matches` of tests/pins.py), not bitwise."""
    nocc = mf.mol.nelectron // 2
    states = np.arange(len(np.asarray(mf.mo_energy)))
    plain = np.asarray(solve_qp_energy_space_time(mf, mf.mol, nocc, states,
                                                  numerics=Numerics(quadrature={'ntau_st': 14}), counts=g1(mf.mol)), float)
    given = np.asarray(solve_qp_energy_space_time(
        mf, mf.mol, nocc, states, numerics=Numerics(quadrature={'ntau_st': 14}),
        eps_anchor=np.asarray(mf.mo_energy, float), counts=g1(mf.mol)), float)
    d = float(np.abs(plain - given).max())
    return check(matches(plain, given, RECORDING_BLAS, quantity='continued'),
                 'eps_anchor=None leaves G0W0 unchanged', f'{d:.1e} Ha')


def check_the_anchor_reaches_every_route_through_the_dispatcher(mf):
    """The loop hands `eps_anchor` to `calc_qp_energy`, so on a spectrum that
    is not the mean field's the anchored root must differ from the unanchored
    one by about the shift -- on every route, or that route would compound."""
    eps0 = np.asarray(mf.mo_energy, float)
    nocc = mf.mol.nelectron // 2
    opened = eps0.copy()
    opened[:nocc] -= 0.5 / HARTREE_TO_EV
    opened[nocc:] += 0.5 / HARTREE_TO_EV
    view = shifted_mean_field(mf, opened)
    ok = True
    for mode in MODES:
        free = calc_qp_energy(view, mode=mode, state=nocc - 1,
                              **g1_route(view, mode))
        anchored = calc_qp_energy(view, mode=mode, state=nocc - 1,
                                  eps_anchor=eps0, **g1_route(view, mode))
        ok &= check(0.2 < anchored - free < 0.8,
                    f'{mode}: the anchor moves the root by about the shift',
                    f'{anchored - free:+.3f} eV of the 0.5 eV applied')
    return ok


def check_calc_qp_energy_drives_every_route(mf):
    """`self_consistency='evGW'` must work on all three GW routes, and all
    three must reach the same fixed point: they differ only in how chi0 is
    built, so a disagreement beyond the quadratures would be a bug in one."""
    ok = True
    got = []
    for mode in MODES:
        g0w0 = calc_qp_energy(mf, mode=mode, **g1_route(mf, mode))
        evgw = calc_qp_energy(mf, mode=mode, self_consistency='evGW',
                              **g1_route(mf, mode))
        got.append(evgw)
        ok &= check(-0.5 < evgw - g0w0 < -0.1,
                    f'{mode}: evGW pushes the occupied level down',
                    f'G0W0 {g0w0:.4f} -> evGW {evgw:.4f} eV')
    ok &= check(max(got) - min(got) < 0.01,
                'three screening constructions, one fixed point',
                f'spread {(max(got) - min(got)) * 1e3:.1f} meV')
    return ok


def check_the_refusals(mf):
    """A vertex or a non-RPA screening would need its own fixed point rather
    than riding on this one; an unknown mode or switch is a typo, not a
    fallback."""
    ok = True
    for kw in ({'selfenergy': 'PSD1'}, {'polarizability': 'BSE'}):
        try:
            calc_qp_energy(mf, self_consistency='evGW', **kw)
            ok &= check(False, f'{kw} is refused')
        except NotImplementedError as exc:
            ok &= check('GW@RPA only' in str(exc), f'{kw} is refused')
    try:
        calc_qp_energy(mf, self_consistency='evGW',
                       eps_anchor=np.asarray(mf.mo_energy, float))
        ok &= check(False, 'an eps_anchor under evGW is refused')
    except TypeError as exc:
        ok &= check('eps_anchor' in str(exc), 'an eps_anchor under evGW is refused')
    try:
        evgw_eigenvalues(mf, mf.mol, mode='nonsense')
        ok &= check(False, 'an unknown mode is refused')
    except ValueError as exc:
        ok &= check('choose one of' in str(exc), 'an unknown mode is refused')
    try:
        evgw_eigenvalues(mf, mf.mol, mode='casida', screening='nonsense')
        ok &= check(False, 'an unknown screening is refused')
    except ValueError as exc:
        ok &= check('choose one of' in str(exc), 'an unknown screening is refused')
    try:
        evgw_eigenvalues(mf, mf.mol, mode='space-time', screening='fixed')
        ok &= check(False, "screening='fixed' off the Casida route is refused")
    except NotImplementedError as exc:
        ok &= check('Casida route' in str(exc),
                    "screening='fixed' off the Casida route is refused")
    try:
        dv.solve_bse_isdf(mf, mf.mol, mf.mol.nelectron // 2, numerics=Numerics(bse={'nroots': 1}),
                          probe=False, self_consistency='qsGW', counts=g1(mf.mol))
        ok &= check(False, "an unknown self_consistency is refused")
    except ValueError as exc:
        ok &= check("choose 'G0W0' or 'evGW'" in str(exc),
                    'an unknown self_consistency is refused')
    try:
        dv.solve_bse_isdf(mf, mf.mol, mf.mol.nelectron // 2, numerics=Numerics(bse={'nroots': 1}),
                          probe=False, qp=np.asarray(mf.mo_energy, float),
                          screen_at='whatever', counts=g1(mf.mol))
        ok &= check(False, 'an unknown screen_at is refused')
    except ValueError as exc:
        ok &= check("choose 'qp' or 'mean-field'" in str(exc),
                    'an unknown screen_at is refused')
    return ok


def check_w_is_rebuilt_from_the_updated_spectrum_every_cycle(mf):
    """chi0 is evaluated once per cycle on the current eigenvalues, and W is
    its Dyson inverse; a screening cached on the geometry instead of the
    spectrum would converge to G0W0 with extra steps.

    The norm falling is the physics: the gap opens, chi0 is less polarizable,
    W is less screened.
    """
    seen = []
    original = gwst.chi0_imaginary_frequency

    def counted(X, D, eps, nocc_, grid, **kw):
        out = original(X, D, eps, nocc_, grid, **kw)
        chi0 = out[0] if isinstance(out, tuple) else out
        seen.append((float(eps[nocc_] - eps[nocc_ - 1]),
                     float(np.linalg.norm(chi0))))
        return out

    gwst.chi0_imaginary_frequency = counted
    try:
        truncated(mf, max_cycle=4)
    finally:
        gwst.chi0_imaginary_frequency = original

    gaps = [g for g, _ in seen]
    norms = [n for _, n in seen]
    ok = check(len(seen) == 4 and len(set(gaps)) == 4 and len(set(norms)) == 4,
               'chi0 is rebuilt on a different spectrum every cycle',
               f'{len(seen)} builds, {len(set(gaps))} distinct gaps')
    ok &= check(gaps[1] > gaps[0] and norms[1] < norms[0],
                'a wider gap gives a smaller chi0',
                f'gap {gaps[0]:.4f} -> {gaps[1]:.4f} Ha, '
                f'|chi0| {norms[0]:.4f} -> {norms[1]:.4f}')
    return ok


def check_screen_at_selects_which_spectrum_builds_w(mf):
    """G0W0 screens W0 at the mean field, evGW at its fixed point. An explicit
    `qp` array therefore defaults to the G0W0 split, and `screen_at='qp'` is
    the opt-in for an array that is a converged spectrum; the knob must reach
    the W build."""
    eps_qp, _ = truncated(mf, max_cycle=3)
    nocc = mf.mol.nelectron // 2
    seen = {}
    original = dv.isdf_bse_factors

    def spy(mf_in, mol, nocc_, **kw):
        e = np.asarray(mf_in.mo_energy, float)
        seen[len(seen)] = float(e[nocc_] - e[nocc_ - 1])
        return original(mf_in, mol, nocc_, **kw)

    mfe = np.asarray(mf.mo_energy, float)
    wanted = {'qp': eps_qp[nocc] - eps_qp[nocc - 1],
              'mean-field': mfe[nocc] - mfe[nocc - 1]}
    dv.isdf_bse_factors = spy
    ok = True
    try:
        for mode in ('qp', 'mean-field', None):
            seen.clear()
            kw = {} if mode is None else {'screen_at': mode}
            dv.solve_bse_isdf(mf, mf.mol, nocc, numerics=Numerics(bse={'nroots': 1}), probe=False,
                              qp=eps_qp, counts=g1(mf.mol), **kw)
            gap = list(seen.values())[0]
            ok &= check(abs(gap - wanted[mode or 'mean-field']) < 1e-12,
                        f"screen_at={mode!r} builds W at that gap"
                        + (' (the default)' if mode is None else ''),
                        f'{gap:.6f} Ha')
    finally:
        dv.isdf_bse_factors = original
    return ok


def check_an_unrestricted_reference_is_driven_channel_by_channel():
    """Both spin channels are updated and converged together, on the Casida
    route and on the space-time route alike, and the dispatcher's evGW answer
    for one channel is that channel's fixed point. The alpha HOMO of a radical
    is its ionization, so GW pushes it down from the Kohn-Sham value."""
    mol = gto.M(atom='O 0 0 0; H 0 0 0.97', basis='cc-pvdz', spin=1, verbose=0)
    mf = dft.UKS(mol)
    mf.xc = 'pbe0'
    mf.conv_tol = 1e-11
    mf.kernel()

    eps, info = evgw_eigenvalues(mf, mol, mode='casida')
    na, nb = mf.nelec
    ok = check(info['converged'] and eps.shape == (2, mf.mo_coeff[0].shape[1]),
               'both channels converge together',
               f"{info['cycles']} cycles, spectrum {eps.shape}")
    ok &= check(eps[0, na - 1] < mf.mo_energy[0][na - 1] - 1.0 / HARTREE_TO_EV
                and eps[1, nb - 1] < mf.mo_energy[1][nb - 1] - 1.0 / HARTREE_TO_EV,
                'GW pushes both spin HOMOs down from Kohn-Sham',
                f'alpha {(eps[0, na - 1] - mf.mo_energy[0][na - 1]) * HARTREE_TO_EV:+.2f}, '
                f'beta {(eps[1, nb - 1] - mf.mo_energy[1][nb - 1]) * HARTREE_TO_EV:+.2f} eV')
    for label, ch, n, row in (('alpha', 'alpha', na, 0), ('beta', 'beta', nb, 1)):
        got = calc_qp_energy(mf, mode='casida', self_consistency='evGW',
                             spin_channel=ch)
        ok &= check(abs(got - eps[row, n - 1] * HARTREE_TO_EV) < 1e-8,
                    f'the dispatcher returns the {label} fixed point')
    # evGW0 through the same channel loop: the poles of each channel move, the
    # one Casida spectrum stays, so each channel's gap opens less than evGW's
    eps_fixed, fixed = evgw_eigenvalues(mf, mol, mode='casida', screening='fixed')
    ordered = True
    for ch, n, row in (('alpha', na, 0), ('beta', nb, 1)):
        g0w0 = calc_qp_energy(mf, mode='casida', state=[n - 1, n], spin_channel=ch)
        ordered &= (g0w0[n]['GW'] - g0w0[n - 1]['GW']
                    < (eps_fixed[row, n] - eps_fixed[row, n - 1]) * HARTREE_TO_EV
                    < (eps[row, n] - eps[row, n - 1]) * HARTREE_TO_EV)
    ok &= check(fixed['converged'] and ordered,
                'evGW0 converges both channels, G0W0 < evGW0 < evGW on each gap',
                f"{fixed['cycles']} cycles")
    # The space-time route drives the same loop: one W from both spins of the
    # iterate, each channel's self-energy. Its frontier fixed points sit within
    # the continuation's error of the Casida loop's (largest on the beta pair,
    # where Pade feeds every deep level back into W).
    eps_st, st = evgw_eigenvalues(mf, mol, mode='space-time', counts=g1(mf))
    frontier = [(0, na - 1), (0, na), (1, nb - 1), (1, nb)]
    worst = max(abs(eps_st[s, p] - eps[s, p]) for s, p in frontier) * HARTREE_TO_EV
    ok &= check(st['converged'] and worst < 6e-3,
                'the space-time route converges the same fixed point',
                f"{st['cycles']} cycles, frontier {worst * 1e3:.2f} meV from Casida")
    return ok


def check_evgw0_keeps_w_and_moves_the_poles():
    """evGW0 reinjects the eigenvalues into G alone: the RPA Casida problem is
    solved once for the whole loop, and only the poles of Sigma_c follow the
    iterate. Its gap lands between G0W0 and evGW on water: the moved poles open
    it, the frozen W leaves it below the loop that screens less every cycle.
    The first cycle is the Casida G0W0."""
    mol = gto.M(atom=WATER,
                basis='cc-pvdz', verbose=0)
    mf = dft.RKS(mol)
    mf.xc = 'pbe0'
    mf.conv_tol = 1e-12
    mf.kernel()
    nocc = mol.nelectron // 2
    states = list(range(len(np.asarray(mf.mo_energy))))

    def gap(e):
        return (e[nocc] - e[nocc - 1]) * HARTREE_TO_EV

    builds = []
    original = qpe.casida_spectrum

    def counted(*args, **kw):
        builds.append(1)
        return original(*args, **kw)

    qpe.casida_spectrum = counted
    try:
        eps_fixed, fixed = evgw_eigenvalues(mf, mol, mode='casida',
                                            screening='fixed')
        n_fixed = len(builds)
        builds.clear()
        eps_updated, updated = evgw_eigenvalues(mf, mol, mode='casida')
        n_updated = len(builds)
    finally:
        qpe.casida_spectrum = original
    _, one = truncated(mf, max_cycle=1, mol=mol, mode='casida',
                       screening='fixed')
    first = one['eps_mean_field'] + one['shift']
    g0w0 = calc_qp_energy(mf, mode='casida', state=states)
    g0w0 = np.array([g0w0[p]['GW'] for p in states]) / HARTREE_TO_EV

    ok = check(fixed['converged'] and fixed['screening'] == 'fixed',
               'evGW0 converges',
               f"{fixed['cycles']} cycles, last residual "
               f"{fixed['history'][-1] * HARTREE_TO_EV:.2e} eV")
    d = np.abs(first - g0w0).max()
    ok &= check(d < 1e-10, 'the first evGW0 cycle IS the Casida G0W0',
                f'max |d eps| {d:.1e} Ha')
    ok &= check(n_fixed == 1 and n_updated == updated['cycles'],
                'one Casida solve for the whole evGW0 loop, one per evGW cycle',
                f"{n_fixed} vs {n_updated} in {updated['cycles']} cycles")
    ok &= check(gap(g0w0) < gap(eps_fixed) < gap(eps_updated),
                'G0W0 < evGW0 < evGW on the gap',
                f'{gap(g0w0):.3f} < {gap(eps_fixed):.3f} < {gap(eps_updated):.3f} eV')
    homo = calc_qp_energy(mf, mode='casida', self_consistency='evGW0')
    ok &= check(abs(homo - eps_fixed[nocc - 1] * HARTREE_TO_EV) < 1e-8,
                "self_consistency='evGW0' returns the evGW0 fixed point")
    eps_tda, _ = evgw_eigenvalues(mf, mol, mode='casida', screening='fixed',
                                  tda=True)
    homo_tda = calc_qp_energy(mf, mode='casida', self_consistency='evGW0', tda=True)
    moved = (eps_tda[nocc - 1] - eps_fixed[nocc - 1]) * HARTREE_TO_EV
    ok &= check(abs(homo_tda - eps_tda[nocc - 1] * HARTREE_TO_EV) < 1e-8
                and abs(moved) > 1e-3,
                'a route keyword, tda=True, reaches the loop through the front door',
                f'TDA moves the evGW0 HOMO by {moved * 1e3:+.1f} meV')
    return ok


def check_the_reaction_field_follows_the_iterate():
    """In a continuum the reaction field's Delta W screens with the eigenvalues
    it is built at, so the evGW step on the Casida route rebuilds its term
    every cycle at the iterate. On water with eps_inf = 1.78 and a spectrum
    opened by 0.5 eV, one step equals calc_qp_energy on that view anchored on
    the mean field to 1e-10 Ha, while the term moves the HOMO by more than
    1e-6 Ha between the two spectra. evGW0 keeps it at the mean field."""
    mol = gto.M(atom=WATER,
                basis='cc-pvdz', verbose=0)
    mf = dft.RKS(mol, xc='pbe0').density_fit(auxbasis='cc-pvdz-ri')
    mf.conv_tol = 1e-11
    mf.kernel()
    attach_environment(mf, SolventScreening(mol, eps=1.78))
    nocc = mol.nelectron // 2
    eps0 = np.asarray(mf.mo_energy, float)
    states = list(range(len(eps0)))
    opened = eps0.copy()
    opened[:nocc] -= 0.5 / HARTREE_TO_EV
    opened[nocc:] += 0.5 / HARTREE_TO_EV
    view = shifted_mean_field(mf, opened)
    step = qpe.casida_evgw_step(mf, mol, 'updated')(opened)
    ref = calc_qp_energy(view, mode='casida', state=states, eps_anchor=eps0)
    ref = np.array([ref[p]['GW'] for p in states]) / HARTREE_TO_EV
    d = np.abs(step - ref).max()
    moved = (environment_quasiparticle_shift(view, mol, nocc)[nocc - 1]
             - environment_quasiparticle_shift(mf, mol, nocc)[nocc - 1])
    ok = check(d < 1e-10 and abs(moved) > 1e-6,
               'evGW: the Casida step rebuilds the reaction field at the iterate',
               f'max |d eps| {d:.1e} Ha; the term moves the HOMO by '
               f'{moved * HARTREE_TO_MEV:+.2f} meV')
    built_at = []
    original = qpe._reaction_field_terms

    def spy(m, *args, **kw):
        built_at.append(np.asarray(m.mo_energy, float).copy())
        return original(m, *args, **kw)

    qpe._reaction_field_terms = spy
    try:
        qpe.casida_evgw_step(mf, mol, 'fixed')(opened)
    finally:
        qpe._reaction_field_terms = original
    ok &= check(len(built_at) > 0
                and all(np.array_equal(e, eps0) for e in built_at),
                'evGW0: the term is built at the mean field only',
                f'{len(built_at)} build(s)')
    return ok


def build_water():
    """H2 has no core state, so the update window has to be tested on a
    molecule that owns one."""
    mol = gto.M(atom=WATER_CS, basis='cc-pvdz',
                verbose=0)
    m = dft.RKS(mol)
    m.xc = 'pbe0'
    m.conv_tol = 1e-11
    m.kernel()
    return m


def check_orbitals_outside_the_update_window_stay_at_the_mean_field(water):
    """`update` holds every other orbital at its Kohn-Sham energy, so a deep
    core state screens but never carries its own Pade-continued correction back
    into W. The frontier pair still moves."""
    nocc = water.mol.nelectron // 2
    window = [nocc - 1, nocc]
    eps, info = evgw_eigenvalues(water, water.mol, mode='space-time',
                                 update=window, counts=g1(water))
    eps0 = np.asarray(water.mo_energy, float)
    outside = np.setdiff1d(np.arange(eps.size), window)
    ok = check(np.array_equal(eps[outside], eps0[outside])
               and np.array_equal(info['frozen'], outside),
               'every orbital outside the window stays at its Kohn-Sham energy',
               f'{outside.size} held, {info["cycles"]} cycles')
    ok &= check(abs(eps[nocc - 1] - eps0[nocc - 1]) > 1e-4,
                'and the frontier pair still moves',
                f'HOMO {(eps[nocc - 1] - eps0[nocc - 1]) * HARTREE_TO_EV:+.3f} eV')
    return ok


def check_the_full_update_is_the_default_and_moves_the_core(water):
    """Default evGW moves every orbital, which is what the windowed run is
    contrasted against; the oxygen 1s moves by electronvolts."""
    eps, info = evgw_eigenvalues(water, water.mol, mode='space-time', counts=g1(water))
    shift = (eps[0] - water.mo_energy[0]) * HARTREE_TO_EV
    return check(info['frozen'].size == 0 and abs(shift) > 1.0,
                 'the default updates every orbital, and the oxygen 1s moves by '
                 'electronvolts', f'1s {shift:+.2f} eV')


def check_an_unconverged_loop_warns_with_its_residual_and_bar(water):
    """Water/cc-pVDZ, Casida evGW, one cycle against tol = 1e-12 Ha: the
    last iterate is not a fixed point, so the loop returns it with
    info['converged'] False and a warning naming max |delta eps| against tol
    and the cycles against max_cycle (refuse inputs, warn numerics; it once
    refused)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        _, info = evgw_eigenvalues(water, water.mol, mode='casida', numerics=Numerics(evgw={'max_cycle': 1, 'tol': 1e-12}))
    message = ' '.join(str(w.message) for w in caught
                       if issubclass(w.category, EvGWNotConverged))
    return check('not converged after 1 of max_cycle = 1 cycles' in message
                 and 'max |delta eps| = ' in message
                 and 'tol = 1.000e-12 Ha' in message
                 and not info['converged']
                 and info['history'][-1] > 1e-12,
                 'an unconverged loop warns with its residual and bar and '
                 'flags its record', message[:60])


def check_an_empty_update_window_is_refused(water):
    try:
        evgw_eigenvalues(water, water.mol, mode='space-time', update=[], counts=g1(water))
    except ValueError as exc:
        return check('selects no orbital' in str(exc),
                     'an empty update window is refused', str(exc)[:60])
    return check(False, 'an empty update window is refused')


def run():
    warnings.simplefilter('ignore')
    mf = build_reference()
    all_ok = True
    print('\n-- 1. the loop starts at G0W0 and ends past it')
    all_ok &= check_the_first_cycle_is_g0w0(mf)
    all_ok &= check_it_converges_and_opens_the_gap_beyond_g0w0(mf)
    all_ok &= check_every_orbital_is_updated(mf)
    print('\n-- 2. the anchor, which is what makes it converge')
    all_ok &= check_the_anchor_is_what_makes_it_converge(mf)
    all_ok &= check_the_quadrature_is_frozen_on_the_anchor(mf)
    all_ok &= check_g0w0_is_unchanged_when_the_anchor_is_not_given(mf)
    all_ok &= check_the_anchor_reaches_every_route_through_the_dispatcher(mf)
    print('\n-- 3. the screening really follows the iterate')
    all_ok &= check_w_is_rebuilt_from_the_updated_spectrum_every_cycle(mf)
    all_ok &= check_screen_at_selects_which_spectrum_builds_w(mf)
    print('\n-- 4. convergence machinery')
    all_ok &= check_the_whole_spectrum_converges_and_a_short_loop_says_it_did_not(mf)
    all_ok &= check_diis_reaches_the_same_fixed_point_in_fewer_cycles(mf)
    all_ok &= check_the_shift_view_does_not_move_the_original(mf)
    all_ok &= check_the_shift_view_builds_j_and_k_on_the_direct_path(mf)
    print('\n-- 5. the front door, on every route')
    all_ok &= check_calc_qp_energy_drives_every_route(mf)
    all_ok &= check_the_refusals(mf)
    print('\n-- 6. an unrestricted reference')
    all_ok &= check_an_unrestricted_reference_is_driven_channel_by_channel()
    print('\n-- 7. evGW0: W of the mean field, poles of the iterate')
    all_ok &= check_evgw0_keeps_w_and_moves_the_poles()
    print('\n-- 8. in a continuum: the reaction field follows the iterate')
    all_ok &= check_the_reaction_field_follows_the_iterate()
    print('\n-- 9. the update window')
    water = build_water()
    all_ok &= check_orbitals_outside_the_update_window_stay_at_the_mean_field(water)
    all_ok &= check_the_full_update_is_the_default_and_moves_the_core(water)
    all_ok &= check_an_unconverged_loop_warns_with_its_residual_and_bar(water)
    all_ok &= check_an_empty_update_window_is_refused(water)
    print('\nALL PASSED' if all_ok else '\nFAILURES DETECTED')
    return all_ok


def test_evgw_checks():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
