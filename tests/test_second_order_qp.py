"""The quasiparticle sequences of the BSE(2) paper, as its AMS runs did them
(`BSE.second_order_qp`).

1. AMS's graphical rule on model self-energies: the root kept is the root of
   the scan whose bracket midpoint has the largest weight, converged inside
   that bracket -- also where two weights tie to 1e-5 and the converged
   weights would choose the other root. The largest weight is kept, Z > 1
   included; a window with no root of positive weight (none, or only Z <= 0)
   keeps the anchor; the window's tier follows |a - mu|, not |a|; a root pair
   inside one cell of the grid is not seen; a lone root and its Z are the
   exact pole sum's; the broadened pole sum and its slope are the closed forms.
2. The cycles on H2O/6-31G against MBPTcode's own routes: the broadened sum of
   the Sigma_TDHF@L_TDHF cycle's poles is SelfEnergySolver's evaluator and the
   G0F2 cycle's is `sigma2`, slope included; every quasiparticle (Z > 0.5) of
   G0W0@HF, Sigma_TDHF@L_TDHF (full and TDA) and Sigma_BSE@L_BSE (full) is
   `calc_qp_energy`'s, G on the cycle before (`shifted_mean_field`) and the
   equation anchored on HF; under the TDA Sigma_BSE@L_BSE screens with the
   TDA-RPA W0 where `calc_qp_energy` keeps the full one, and moves the HOMO by
   tens of meV; and the G0F2 cycle is `g0f2_energies` wherever AMS's grid
   brackets that routine's root, the orbitals where a pole of Sigma(2) shares
   the root's cell (and hides it from AMS) aside.
3. second_order_bse(mf, eps=<sequence>) is second_order_bse on that
   sequence's energies, carries its record, and collects its named flags;
   with tda=True and qp_tda=False it is second_order_bse with tda=True on the
   full sequence's energies (the TDA in the final cycle only, its W0 included),
   and with tda=True, qp_tda=True gives the default run (None follows tda), the
   TDA sequence differing from the full one at the HOMO and LUMO; the refusals.

Run: python tests/test_second_order_qp.py, or under pytest.
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from pyscf import dft, gto, scf

from src.Base.numerics.constants import HARTREE_TO_EV
from src.Base.pyscf.pyscf_interface import get_density_fitting_coefficients
from src.SingleReference.ADC.second_order import g0f2_energies, sigma2
from src.SingleReference.BSE import second_order_qp as SQ
from src.SingleReference.BSE.second_order_bse import second_order_bse
from src.SingleReference.GW.evGW import shifted_mean_field
from src.SingleReference.GW.qp_energy import calc_qp_energy
from src.Solvers.qp_equation import solve_qp_equation_poles
from tests.pins import CROSS_PATH_RTOL

SMALL_H2O = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'
#: eV: calc_qp_energy bisects to a 1e-8 Ha bracket, the cycles here converge
#: their roots: half that bracket, with room.
ROUTE_TOL = 3e-7


def check(ok, label, detail=''):
    print(f"{'OK  ' if ok else 'FAIL'} {label}{(': ' + detail) if detail else ''}")
    return bool(ok)


def quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return fn(*args, **kwargs)


def rhf(atom, basis, auxbasis=False):
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    mf = scf.RHF(mol)
    if auxbasis is not False:
        mf = mf.density_fit(auxbasis=auxbasis)
    return mf.run()


def check_ams_rule():
    ok = True
    eta = 1e-3
    rng = np.random.default_rng(11)
    models = {
        # -0.005/(w - 0.2) + 0.02/(w + 0.4): a root of Z < 1 and one of Z > 1
        'a weight above 1 beats one below': (np.array([-0.005, 0.02]),
                                             np.array([0.2, -0.4]), 0.0, 0.0),
        # two midpoint weights 1.1e-5 apart (0.480799 against 0.480788) whose
        # converged weights rank the other way round
        'a near tie, decided on the midpoints': (
            np.array([0.05, 0.0016628, 0.0017554, 0.0010784]),
            np.array([-1.6, -0.459303, -0.453531, -0.454187]), -0.5, 0.0),
        'a signed model': (rng.normal(size=60) * 2e-3, rng.uniform(-1.5, 1.5, size=60),
                           0.1, -0.2),
        'a deep level, tier by |a - mu|': (np.abs(rng.normal(size=60)) * 2e-3,
                                           rng.uniform(-3.5, -1.0, size=60), -1.9, -0.3),
    }
    for label, (res, pol, a, mu) in models.items():
        roots = SQ.ams_roots(res, pol, a, mu, eta)
        w, z = SQ.ams_qp_root(res, pol, a, mu, eta)
        # the first midpoint of the largest positive weight, and its bracket
        top = max((r for r in roots if r[1] > 0.0), key=lambda r: r[1])
        half = 0.5 * SQ.ams_bracket_width(*SQ.ams_window(a, mu))
        value, slope = SQ.pole_sum(res, pol, w, eta)
        ok &= check(abs(w - top[0]) <= half and abs(w - a - value[0]) < 1e-12,
                    f"{label}: the largest midpoint weight's root, converged in its bracket",
                    f'{len(roots)} roots; kept {w:.9f} from the midpoint {top[0]:.9f} '
                    f'(Z {z:.6f} / {top[1]:.6f})')
    # the weight at the kept root against a central difference of f
    res, pol, a, mu = models['a weight above 1 beats one below']
    w, z = SQ.ams_qp_root(res, pol, a, mu, eta)
    h = 1e-7
    f = lambda x: x - a - SQ.pole_sum(res, pol, x, eta)[0][0]
    ok &= check(z > 1.0 and abs(z * (f(w + h) - f(w - h)) / (2 * h) - 1.0) < 1e-6,
                'Z = 1/(1 - dSigma/dw) at the kept root, Z > 1 kept', f'Z = {z:.6f}')
    # no root at all (10/(w - 10) is about -1 near 0), or only one of Z < 0
    # (a strong pole at the level): the anchor stays
    w0, z0 = SQ.ams_qp_root(np.array([10.0]), np.array([10.0]), 0.3, 0.0, eta)
    roots = SQ.ams_roots(np.array([1.0]), np.array([0.0]), 0.0, 0.3, eta)
    w1, z1 = SQ.ams_qp_root(np.array([1.0]), np.array([0.0]), 0.0, 0.3, eta)
    ok &= check(w0 == 0.3 and np.isnan(z0) and len(roots) == 1 and roots[0][1] < 0.0
                and w1 == 0.0 and np.isnan(z1),
                'no root of positive weight, none or only Z < 0: the anchor stays')
    # tier by |a - mu|: 1.3 Ha from mu at a = 1.7 is the narrow tier, 1.7 is not
    ok &= check(SQ.ams_window(1.7, 0.4) == (1.2, 2.2)
                and SQ.ams_window(1.7, 0.0) == (0.7, 2.7)
                and SQ.ams_window(-5.0, 0.2) == (-7.0, -3.0),
                "AMS's window tier follows |eps_HF - mu|")
    # one positive-weight pole far from the level: one root, the exact one
    res, pol = np.array([0.03]), np.array([-1.1])
    w, z = SQ.ams_qp_root(res, pol, -0.4, 0.0, 0.0)
    w_ref, z_ref = solve_qp_equation_poles(res, pol, -0.4)
    ok &= check(abs(w - w_ref) < 1e-11 and abs(z - z_ref) < 1e-10,
                'a lone root and its Z are the exact pole sum\'s',
                f'{w:.12f} vs {w_ref:.12f}')
    # a root pair inside one cell of the grid is not seen: a pole of weight
    # 2e-5 at 0.204 Ha, 0.004 Ha above the level, pulls f through zero three
    # times within 0.01 Ha, and only the last crossing falls in another cell
    res, pol = np.array([2e-5]), np.array([0.204])

    def crossings(n):
        grid = np.linspace(*SQ.ams_window(0.2, 0.0), n)
        f = grid - 0.2 - SQ.pole_sum(res, pol, grid, eta)[0]
        return int(np.count_nonzero(f[1:] * f[:-1] < 0))
    roots = SQ.ams_roots(res, pol, 0.2, 0.0, eta)
    ok &= check(crossings(100001) == 3 and crossings(100) == len(roots) == 1,
                "only the grid's own sign changes bracket",
                f'{len(roots)} root found, {crossings(100001)} on a fine grid')
    # the broadened sum and its slope against a central difference
    rng = np.random.default_rng(3)
    res, pol = rng.normal(size=40) * 1e-3, rng.uniform(-2, 2, size=40)
    w = np.linspace(-1, 1, 7)
    h = 1e-6
    v, s = SQ.pole_sum(res, pol, w, 0.05)
    fd = (SQ.pole_sum(res, pol, w + h, 0.05)[0] - SQ.pole_sum(res, pol, w - h, 0.05)[0]) / (2 * h)
    direct = np.array([np.sum(res * (x - pol) / ((x - pol) ** 2 + 0.05 ** 2)) for x in w])
    ok &= check(np.allclose(v, direct, rtol=CROSS_PATH_RTOL, atol=0)
                and np.allclose(s, fd, rtol=1e-6, atol=1e-9),
                'the broadened pole sum and its slope')
    return ok


def check_against_calc_qp_energy(mf):
    ok = True
    nocc = mf.mol.nelectron // 2
    hf = np.asarray(mf.mo_energy)
    states = list(range(hf.size))
    B = np.asarray(get_density_fitting_coefficients(mf.mol, mf))

    def route(m, selfenergy, polarizability, tda, **kw):
        r = quiet(calc_qp_energy, m, selfenergy=selfenergy, polarizability=polarizability,
                  state=states, tda=tda, **kw)
        return np.array([r[p][selfenergy] for p in states])

    # each cycle's broadened pole sum is the evaluator's Sigma
    poles_of, eta = SQ.cycle_self_energy('Sigma_TDHF@L_TDHF', hf, B, nocc)
    sigma = SQ.SelfEnergySolver(hf, df_coeff=B, spin_mode='restricted', eta=eta)
    A, Bm = SQ.LinearResponseSolver(hf, coeff_df=B).build_casida_matrices(nocc, lBSE=True)
    om, X, Y = (np.asarray(v) for v in SQ.CasidaSolver(A, Bm).solve())
    w = np.linspace(-1.0, 1.0, 9)
    worst = 0.0
    for p in (0, nocc - 1, nocc, hf.size - 1):
        ev = sigma.self_energy_evaluator(
            p, nocc, om, sigma.get_chi_a(nocc, X, Y, p_state=p),
            sigma.get_chi_b_vertex(nocc, X, Y, eri_w=None, p_state=p),
            vertex_mode='GWGammaInf')
        mine = SQ.pole_sum(*poles_of(p), w, eta)[0]
        worst = max(worst, np.max(np.abs(mine - ev(w)) / np.abs(ev(w)).max()))
    ok &= check(worst < CROSS_PATH_RTOL, "the cycle's Sigma is SelfEnergySolver's evaluator",
                f'{worst:.1e} relative')

    cases = []
    for tda in (False, True):
        g = quiet(SQ.qp_sequence, mf, 'Sigma_BSE@L_BSE', tda=tda, coeff_df=B)
        t = quiet(SQ.qp_sequence, mf, 'Sigma_TDHF@L_TDHF', tda=tda, coeff_df=B)
        cases.append((f'G0W0@HF {"TDA" if tda else "full"}', g['cycles'][0],
                      route(mf, 'GW', 'RPA', tda)))
        cases.append((f'Sigma_TDHF@L_TDHF {"TDA" if tda else "full"}', t['cycles'][0],
                      route(mf, 'GWGammaInf', 'TDHF', tda)))
        view = shifted_mean_field(mf, g['cycles'][0]['eps'])
        bse = route(view, 'GWGammaInf', 'BSE', tda, eps_anchor=hf)
        if tda:
            homo = (g['eps'][nocc - 1] * HARTREE_TO_EV - bse[nocc - 1]) * 1e3
            ok &= check(abs(homo) > 10.0,
                        'TDA Sigma_BSE@L_BSE screens with the TDA-RPA W0, not the full one',
                        f'HOMO {homo:+.1f} meV from the full-W0 route')
        else:
            cases.append(('Sigma_BSE@L_BSE full', g['cycles'][1], bse))
    for label, cycle, ref in cases:
        qp = cycle['Z'] > 0.5
        dev = np.max(np.abs(cycle['eps'][qp] * HARTREE_TO_EV - ref[qp]))
        ok &= check(qp.sum() >= hf.size - 2 and dev < ROUTE_TOL,
                    f'{label} equals calc_qp_energy', f'{qp.sum()} quasiparticles, '
                    f'max {dev:.1e} eV')

    # G0F2: the unbroadened pole sum is sigma2's, slope included, and the cycle
    # is g0f2_energies (the largest weight over the whole axis) wherever AMS's
    # grid brackets that root, i.e. where no pole of Sigma(2) shares its cell
    poles_of, eta = SQ.cycle_self_energy('G0F2', hf, B, nocc)
    worst = 0.0
    for p in (0, nocc - 1, nocc, hf.size - 1):
        for x in (-0.83, 0.37, 1.91):
            mine = SQ.pole_sum(*poles_of(p), x, eta)
            ref = sigma2(hf, nocc, p, x, B_aa=B)
            worst = max(worst, abs(mine[0][0] - ref[0]) / abs(ref[0]),
                        abs(mine[1][0] - ref[1]) / abs(ref[1]))
    ok &= check(eta == 0.0 and worst < CROSS_PATH_RTOL,
                "the G0F2 cycle's unbroadened Sigma(2) and its slope are sigma2's",
                f'{worst:.1e} relative')
    seq = quiet(SQ.qp_sequence, mf, 'G0F2', coeff_df=B)
    whole, _ = g0f2_energies(hf, nocc, B_aa=B)
    mu = SQ.fermi_level(hf, nocc)
    hidden = []
    for p in range(hf.size):
        lo, hi = SQ.ams_window(hf[p], mu)
        grid = np.linspace(lo, hi, 100)
        k = np.searchsorted(grid, whole[p])
        _, poles = poles_of(p)
        if 0 < k < grid.size and np.any((poles > grid[k - 1]) & (poles < grid[k])):
            hidden.append(p)
    differ = [p for p in range(hf.size) if abs(seq['eps'][p] - whole[p]) * HARTREE_TO_EV > 1e-8]
    ok &= check(len(differ) <= 2 and set(differ) <= set(hidden),
                "the G0F2 cycle is g0f2_energies wherever AMS's grid brackets its root",
                f'differ at {differ}, each beside a pole of Sigma(2) in its cell '
                f'(such cells: {hidden})')
    return ok


def check_sequence_into_bse(mf):
    ok = True
    named_of = {}
    for name, kernel, tda in (('Sigma_TDHF@L_TDHF', 'v', True),
                              ('Sigma_BSE@L_BSE', '2sosex', False)):
        named = quiet(second_order_bse, mf, eps=name, kernel=kernel, tda=tda,
                      dynamical_roots=3)
        seq = quiet(SQ.qp_sequence, mf, name, tda=tda)
        given = quiet(second_order_bse, mf, eps=seq['eps'], kernel=kernel, tda=tda,
                      dynamical_roots=3)
        ok &= check(np.array_equal(named['omega'], given['omega'])
                    and np.array_equal(named['dynamical']['omega'], given['dynamical']['omega'])
                    and named['qp']['name'] == name and given['qp'] is None
                    and np.array_equal(named['eps'], seq['eps'])
                    and len(named['qp']['cycles']) == len(SQ.QP_SEQUENCES[name]),
                    f'second_order_bse(eps={name!r}) runs the sequence first')
        named_of[name] = named
    # the TDA in the final cycle only: the sequence full, the BSE(2) and its W0 in the TDA
    for name, kernel in (('Sigma_TDHF@L_TDHF', 'v'), ('Sigma_BSE@L_BSE', '2sosex')):
        last = quiet(second_order_bse, mf, eps=name, kernel=kernel, tda=True, qp_tda=False,
                     dynamical_roots=3)
        full = quiet(SQ.qp_sequence, mf, name, tda=False)
        given = quiet(second_order_bse, mf, eps=full['eps'], kernel=kernel, tda=True,
                      dynamical_roots=3)
        ok &= check(np.array_equal(last['omega'], given['omega'])
                    and np.array_equal(last['dynamical']['omega'], given['dynamical']['omega'])
                    and np.array_equal(last['W_aux'], given['W_aux'])
                    and last['qp']['tda'] is False and np.array_equal(last['eps'], full['eps']),
                    f'qp_tda=False runs {name} full and only the final BSE(2) in the TDA')
    tdhf = named_of['Sigma_TDHF@L_TDHF']
    same = quiet(second_order_bse, mf, eps='Sigma_TDHF@L_TDHF', kernel='v', tda=True,
                 qp_tda=True, dynamical_roots=3)
    full = quiet(SQ.qp_sequence, mf, 'Sigma_TDHF@L_TDHF', tda=False)
    nocc = mf.mol.nelectron // 2
    moved = (full['eps'] - tdhf['eps'])[nocc - 1:nocc + 1] * HARTREE_TO_EV * 1e3
    ok &= check(np.array_equal(same['omega'], tdhf['omega']) and np.all(np.abs(moved) > 1.0),
                'with tda=True, qp_tda=True = the default (None), and the TDA moves the sequence',
                f'HOMO, LUMO full - TDA {moved[0]:+.1f}, {moved[1]:+.1f} meV')
    # a kept root of low weight raises its flag into both records
    res = quiet(second_order_bse, mf, eps='Sigma_TDHF@L_TDHF', kernel='v', tda=True,
                dynamical_roots=1)
    names = [e['flag'] for e in res['numerical_flags']]
    ok &= check('qp_sequence_low_weight' in names
                and res['qp']['numerical_flags'][0] in res['numerical_flags'],
                "the cycles' named flags reach second_order_bse's record", f'{names}')
    B = get_density_fitting_coefficients(mf.mol, mf)
    refusals = [
        (lambda: SQ.qp_sequence(mf, 'evGW'), ValueError, 'an unknown sequence'),
        (lambda: SQ.quasiparticle_cycle('G0W2', mf.mo_energy, mf.mo_energy, B,
                                        mf.mol.nelectron // 2), ValueError, 'an unknown cycle'),
        (lambda: SQ.qp_sequence(mf, 'G0F2', eta=1e-3), ValueError,
         'a broadening of the unbroadened G0F2'),
        (lambda: SQ.qp_sequence(dft.RKS(mf.mol, xc='pbe'), 'G0W0'),
         NotImplementedError, 'a Kohn-Sham reference'),
        (lambda: SQ.qp_sequence(scf.RHF(mf.mol), 'G0W0'), ValueError,
         'a reference not run'),
        (lambda: SQ.fermi_level(np.array([-0.5, 0.2, 0.1]), 2), ValueError,
         'a HOMO above the LUMO'),
        (lambda: second_order_bse(mf, eps=mf.mo_energy, qp_tda=False), ValueError,
         'qp_tda without a named sequence'),
    ]
    for call, exc, what in refusals:
        try:
            call()
            raised = False
        except exc:
            raised = True
        ok &= check(raised, f'refuses {what}')
    return ok


def run():
    small = rhf(SMALL_H2O, '6-31g')
    ok = check_ams_rule()
    ok &= check_against_calc_qp_energy(small)
    ok &= check_sequence_into_bse(small)
    print('ALL OK' if ok else 'SOME CHECKS FAILED')
    return ok


def test_second_order_qp():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
