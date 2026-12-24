"""Restricted IP/EA-EOM-CCSDT (CC/ccsdt/eom/ip_ea_restricted.py) against the spin-orbital realization.

The restricted realization is the spin-orbital matrix on one M_s spin block, so on the same
ground state its spectrum is the spin-orbital one with each spin state once. Checked on
H2O/STO-3G and LiH/STO-3G (CCSDT amplitudes to 1e-11):

  * every root of the dense restricted matrix is a root of the dense spin-orbital matrix, and every
    spin-orbital root is a restricted one, to 1e-10 Ha (both sectors);
  * `EOMCC.kernel('ip'|'ea', nroots=3)` (the Davidson) returns the three lowest dense roots;
  * the principal root of the HOMO (IP) and of the LUMO (EA) is a dense root, with most of its
    weight on that determinant;
  * the closed-shell spin blocks of the spin-orbital T3 satisfy T3(abb) = T3(aab) with the spin
    labels relabelled, and `amplitudes(n)` returns antisymmetric spin blocks.

Run: python tests/test_eom_ccsdt_restricted.py, or under pytest.
"""
import os
import sys

import numpy as np
import pytest
from pyscf import gto, scf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from src.Base.numerics.numerics import Numerics
from src.SingleReference.CC.ccsdt.eom.eom import EOMCC  # noqa: E402
from src.SingleReference.CC.ccsdt.eom import ip_ea_restricted as eom_ccsdt_restricted  # noqa: E402
from src.SingleReference.CC.ccsdt.eom.ip_ea_restricted import (RestrictedGroundState,  # noqa: E402
                                                         spin_blocks_from_spinorbital)

TIGHT_GROUND = Numerics().derive('a tight ground state', ccsdt={'ref_tol': 1e-11})
TIGHT_EOM = Numerics().derive('a tight EOM eigenvalue',
                              ccsdt={'eom_tol': 1e-12, 'eom_max_cycle': 200, 'eom_max_space': 40})

SYSTEMS = {
    'h2o_sto3g': dict(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692', basis='sto-3g'),
    'lih_sto3g': dict(atom='Li 0 0 0; H 0 0 1.5949', basis='sto-3g'),
}
# restricted vs spin-orbital spectrum, Ha
SPECTRUM_BAR = 1e-10
# Davidson and eigenvector-following roots vs the dense ones (residual norm 1e-7), Ha
ROOT_BAR = 1e-8
# restricted vs spin-orbital CCSDT ground state, both converged to 1e-11: E_CC and spectra, Ha
GROUND_BAR = 1e-9
_CACHE = {}
_MEAN_FIELD = {}


def eomcc(name):
    if name not in _CACHE:
        mf = scf.RHF(gto.M(verbose=0, **SYSTEMS[name])).run(conv_tol=1e-12)
        _CACHE[name] = EOMCC(mf, level='ccsdt', numerics=TIGHT_GROUND)
        _MEAN_FIELD[name] = mf
    return _CACHE[name]


def eomcc_on(name, numerics):
    """An EOMCC of `name` on the cached one's amplitudes, constructed with
    `numerics` (an EOMCC keeps the Numerics it was constructed with)."""
    eom = eomcc(name)
    return EOMCC(_MEAN_FIELD[name], level='ccsdt', t_amps=(eom.t1, eom.t2, eom.t3),
                 numerics=numerics)


def spin_orbital_spectrum(eom, sector):
    """Every right root of the spin-orbital realization (dense)."""
    # the private switch, restored on exit even when the solve fails (the EOMCC object is cached)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(eom, '_restricted_sectors', ())
        return eom.kernel(sector, nroots=eom.manifold_dim(sector)).omega


def check_spectrum(name, sector):
    eom = eomcc(name)
    w_r, _, _ = eom._restricted_sector(sector).dense_roots()
    w_so = spin_orbital_spectrum(eom, sector)
    d_r = max(np.min(np.abs(w_so - w)) for w in w_r)
    d_so = max(np.min(np.abs(w_r - w)) for w in w_so)
    ok = max(d_r, d_so) < SPECTRUM_BAR
    print(f'{name} {sector.upper()}: {len(w_r)} restricted / {len(w_so)} spin-orbital roots, '
          f'restricted in spin-orbital {d_r:.1e} Ha, spin-orbital in restricted {d_so:.1e} Ha: '
          f'{"OK" if ok else "FAIL"}')
    return ok


def check_kernel_and_principal(name, sector):
    eom = eomcc(name)
    solver = eom._restricted_sector(sector)
    w_r, _, _ = solver.dense_roots()
    res = eomcc_on(name, TIGHT_EOM).kernel(sector, nroots=3)
    d_low = float(np.max(np.abs(res.omega - w_r[:3])))
    # HOMO (IP, the last occupied orbital) or LUMO (EA, the first virtual)
    orbital = solver.ham.no - 1 if sector == 'ip' else 0
    conv, omega, x, z1, weight = solver.principal(orbital)
    d_pr = float(np.min(np.abs(w_r - omega)))
    amps = res.amplitudes(0)
    r3 = amps['r3_aaaaa']
    anti = float(np.max(np.abs(r3 + r3.swapaxes(0, 1))))
    ok = (res.converged and d_low < ROOT_BAR and conv and d_pr < ROOT_BAR and weight > 0.5
          and anti == 0.0 and set(amps) == {n for _, n, _ in solver.blocks})
    print(f'{name} {sector.upper()}: Davidson 3 lowest vs dense {d_low:.1e} Ha; principal root of '
          f'orbital {orbital} omega {omega:.10f} Ha (weight {weight:.3f}) vs dense {d_pr:.1e} Ha: '
          f'{"OK" if ok else "FAIL"}')
    return ok


def check_spin_blocks(name):
    eom = eomcc(name)
    b = spin_blocks_from_spinorbital(eom.t1, eom.t2, eom.t3)
    d = float(np.max(np.abs(b[5] - np.einsum('bcajki->abcijk', b[4]))))
    ok = d < 1e-12 and float(np.max(np.abs(b[4]))) > 1e-6
    print(f'{name}: T3(abb) vs relabelled T3(aab) {d:.1e}: {"OK" if ok else "FAIL"}')
    return ok


CASES = [(n, s) for n in SYSTEMS for s in ('ip', 'ea')]


@pytest.mark.parametrize('name, sector', CASES)
def test_spectrum_matches_spin_orbital(name, sector):
    assert check_spectrum(name, sector)


@pytest.mark.parametrize('name, sector', CASES)
def test_kernel_and_principal_roots(name, sector):
    assert check_kernel_and_principal(name, sector)


@pytest.mark.parametrize('name', list(SYSTEMS))
def test_spin_blocks(name):
    assert check_spin_blocks(name)


def check_caller_settings_reach_solver(monkeypatch):
    """The construction Numerics.ccsdt eom_tol, eom_max_cycle, eom_max_space and kernel's verbose reach the restricted
    Davidson unchanged, for
    the lowest roots and for targets=."""
    seen = []
    real = eom_ccsdt_restricted.lib.davidson_nosym1

    def recording(*args, **kwargs):
        seen.append({k: kwargs[k] for k in ('tol', 'max_cycle', 'max_space', 'verbose')})
        return real(*args, **kwargs)
    monkeypatch.setattr(eom_ccsdt_restricted.lib, 'davidson_nosym1', recording)
    caller = dict(tol=3.7e-11, max_cycle=91, max_space=37, verbose=0)
    num = Numerics().derive('the caller settings', ccsdt={'eom_tol': 3.7e-11, 'eom_max_cycle': 91, 'eom_max_space': 37})
    eom = eomcc_on('h2o_sto3g', num)
    eom.kernel('ip', nroots=2, verbose=0)
    eom.kernel('ea', targets=[0], verbose=0)
    ok = len(seen) == 2 and all(d == caller for d in seen)
    print(f'caller settings at the Davidson: {seen}: {"OK" if ok else "FAIL"}')
    return ok


def check_lazy_amplitudes():
    """No amplitude solve at construction; on first use the same amplitudes as the cached object, on its mean field
    (two threaded SCF runs of one molecule differ in their last bits)."""
    ref = eomcc('h2o_sto3g')
    eom = EOMCC(_MEAN_FIELD['h2o_sto3g'], level='ccsdt', numerics=TIGHT_GROUND)
    lazy = eom._ground is None
    same = (all(np.array_equal(getattr(eom, k), getattr(ref, k)) for k in ('t1', 't2', 't3'))
            and eom.e_cc == ref.e_cc and eom.e_tot == ref.e_tot and eom.t_converged == ref.t_converged)
    print(f'amplitude solve deferred {lazy}, bitwise equal on first use {same}: '
          f'{"OK" if lazy and same else "FAIL"}')
    return lazy and same


def check_restricted_ground_state(name):
    """EOMCC on a restricted ground state (no spin-orbital solve) = EOMCC on the spin-orbital one."""
    ref = eomcc(name)
    mf = scf.RHF(gto.M(verbose=0, **SYSTEMS[name])).run(conv_tol=1e-12)
    eom = EOMCC(mf, level='ccsdt', ground_state=RestrictedGroundState.from_mf(mf, TIGHT_GROUND))
    d_e = abs(eom.e_cc - ref.e_cc)
    d = 0.0
    for sector in ('ip', 'ea'):
        w = eom._restricted_sector(sector).dense_roots()[0]
        w_ref = ref._restricted_sector(sector).dense_roots()[0]
        d = max(d, float(np.max(np.abs(w - w_ref))))
    refused = 0
    for call in (lambda: eom.kernel('ee'), lambda: eom.kernel('ip', left=True), lambda: eom.t1,
                 lambda: eom.ints):
        try:
            call()
        except ValueError:
            refused += 1
    ok = d_e < GROUND_BAR and d < GROUND_BAR and refused == 4 and eom.t_converged
    print(f'{name} restricted ground state: E_CC diff {d_e:.1e} Ha, IP/EA spectra diff {d:.1e} Ha, '
          f'{refused}/4 spin-orbital requests refused: {"OK" if ok else "FAIL"}')
    return ok


def check_targets(name, sector):
    """kernel(targets=...) = the principal root of each orbital; targets outside the sector refused."""
    eom = eomcc(name)
    solver = eom._restricted_sector(sector)
    n_space = solver.ham.no if sector == 'ip' else solver.ham.nv
    targets = [n_space - 1, 0] if sector == 'ip' else [0, 1]
    res = eomcc_on(name, TIGHT_EOM).kernel(sector, targets=targets)
    ref = [solver.principal(t)[1] for t in targets]
    d = float(np.max(np.abs(res.omega - ref)))
    refused = 0
    for kw in (dict(sector='ee', targets=[0]), dict(sector=sector, targets=[n_space]),
               dict(sector=sector, targets=[-1]), dict(sector=sector, targets=[0], left=True)):
        try:
            eom.kernel(**kw)
        except ValueError:
            refused += 1
    ok = (d < ROOT_BAR and list(res.targets) == targets and res.converged and refused == 4
          and np.all(res.weight_target > 0.5))
    print(f'{name} {sector.upper()} targets {targets}: omega {res.omega} vs principal {d:.1e} Ha, '
          f'{refused}/4 refused: {"OK" if ok else "FAIL"}')
    return ok


def test_caller_settings_reach_solver(monkeypatch):
    assert check_caller_settings_reach_solver(monkeypatch)


def test_lazy_amplitudes():
    assert check_lazy_amplitudes()


@pytest.mark.parametrize('name', list(SYSTEMS))
def test_restricted_ground_state(name):
    assert check_restricted_ground_state(name)


@pytest.mark.parametrize('name, sector', CASES)
def test_targets(name, sector):
    assert check_targets(name, sector)


def run():
    ok = all([check_spin_blocks(n) for n in SYSTEMS])
    ok &= all([check_spectrum(n, s) for n, s in CASES])
    ok &= all([check_kernel_and_principal(n, s) for n, s in CASES])
    with pytest.MonkeyPatch.context() as mp:
        ok &= check_caller_settings_reach_solver(mp)
    ok &= check_lazy_amplitudes()
    ok &= all([check_restricted_ground_state(n) for n in SYSTEMS])
    ok &= all([check_targets(n, s) for n, s in CASES])
    return ok


if __name__ == '__main__':
    good = run()
    print('\nALL PASSED' if good else '\nFAILURES DETECTED')
    sys.exit(0 if good else 1)
