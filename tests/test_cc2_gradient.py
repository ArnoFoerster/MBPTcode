"""RI-CC2 gradients: the explicit spin-block Lagrangian of the dense oracle (tests/cc2_lagrangian.py), the front
end on the force engine's factors (gradients.cc2.reference), the ground and excited forces (gradients.cc2
.cc2_gradient, on the dense and the tiled force engine) and the state models in the solvation loop
(gradients.cc2.cc2_state_model).

Water 6-31G (bent, non-symmetric), one frozen core, correlation fit cc-pvdz-ri, JK fit cc-pvdz-jkfit; formaldehyde
twisted and pyramidalized (test_adc2_derivative_coupling's geometry), cc-pVDZ, two frozen cores. Checks:

  1. the reverse pass of S = E_c + w . Omega is the complex-step derivative of S along random directions of t, f
     and B (random factors, 3 occupied, 4 virtual), to 1e-13 relative; its factored virtual-virtual block is the
     whole one (symmetrized) to 1e-14.
  2. the explicit Lagrangian is ee-cc3's CC2 (water): E_c and the singles residual at random amplitudes to 1e-13,
     Omega = 0 at ee-cc3's ground state, A R = w R and P(L A) = w L of its roots (singlet, triplet) to the roots'
     tolerance, <L|R> = 1 in the block metric.
  3. The front end's factors give ee-cc3's (pq|rs) to 1e-13; its E_c is ee-cc3's on the tool's factors
     (tools/ee_cc3/run_cc2_triples.ri_factors) to 1e-10 Ha; its roots are excitation_energies(methods=('cc2',)) to
     the tool's root tolerance (3e-9 Ha; the tool's roots stop at residual EE_CC3_RES_TOL = 1e-7), and the polished
     roots have right and left residuals below CC2_ROOT_RESIDUAL.
  4. The forces (dense engine) of S0 (E_CC2), S1 and T1 (E_CC2 + omega) on water against five-point central
     differences of the energy (h = 1e-3 Bohr, SCF gradient 1e-12) on every coordinate, to 1e-8 Ha/Bohr (measured
     about 2e-10).
  5. dense engine = tiled engine (water and formaldehyde; AO blocks of 1e-4 GB, auxiliary chunks of 20) to 1e-10 Ha/Bohr; the
     tiled force is refused up front, as ADC(2)'s, where its memory estimate exceeds mol.max_memory.
  6. formaldehyde (twisted, cc-pVDZ): S0, S1 and T1 forces against five-point differences on four coordinates, to
     1e-7 Ha/Bohr.
  7. the state models: Tr(D_eff O) is the five-point finite-field derivative of E (S0, S1, T1; O = mu_z), to 1e-8;
     eps = 1 is the gas phase (G_eq, D_eff and the loop force of S0, S1, T1 equal NoMedium's to 1e-10).
  8. overlap following: a model built at a moved geometry, handed the followed root as a walk's surface hands it
     (y_follow), takes the followed singlet although its root index names the other one, and the followed root's
     weight on itself is 1 (AO metric); a force at the call's field passes the call's root check; a polish flag
     reaches the model's flags once.
  9. one Numerics: a reference without one is refused, a force on a reference refuses another object beside it,
     the kernels' tightened copy is derived (its parent the run's), and the stage driver's plug-in derives its
     root count once.

Run: python -m pytest tests/test_cc2_gradient.py
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import df, gto, lib, scf

from src.Base.numerics.constants import CC2_GROUND_TOL, CC2_ROOT_RESIDUAL
from src.Base.numerics.numerics import Numerics
from src.environments import solvation_loop as sl
from src.environments.reaction_field import ContinuumField, NoMedium
from src.environments.solvent_screening import SolventScreening
from src.gradients.cc2.cc2_gradient import cc2_force, cc2_force_tiled
from src.gradients.cc2.cc2_state_model import CC2ExcitedState, CC2State
from src.gradients.cc2.reference import CC2Reference
from src.gradients.state_models import HFState
from src.SingleReference.CC.cc2.model import CC2
from src.SingleReference.CC.cc3.space import EESpace
from src.SingleReference.CC.ccsd.model import TERMS
from src.SingleReference.CC.dfbase.space import core_hamiltonian
from src.SingleReference.CC.drivers.ee import excitation_energies
from tests import cc2_lagrangian as cl
from tests.cc2_dense import jacobian_product, left_product
from tests.adc_common import (ATOMS, AUX, JKFIT, NF, SOLVATION_TIGHT_LOOP, check, five_point, make_scf_loop,
                              make_scf_tight, molecule)

H2CO_TWIST = 'C 0 0 0.0; O 0.05 -0.03 1.25; H 0.12 0.943 -0.588; H -0.20 -0.943 -0.588'
NF_H2CO = 2
FD_STEP = 1e-3
# two CC2 roots of each spin in the state models (cc2_nroots is not in the identity)
NUMERICS = Numerics(solvent=SOLVATION_TIGHT_LOOP, cc3={'cc2_nroots': 2})
TILED = dict(block_gb=1e-4, width=20, aux_chunk=20)
TWO_ROOTS = Numerics(cc3={'cc2_nroots': 2})
KINDS = (None, 'singlet', 'triplet')


def tool_factors(mol, mf, nf):
    """tools/ee_cc3/run_cc2_triples.ri_factors: pyscf's Cholesky-whitened factors of the active orbitals."""
    aux = df.DF(mol, auxbasis=AUX).build()
    c = mf.mo_coeff[:, nf:]
    return np.einsum('Qmn,mp,nq->Qpq', lib.unpack_tril(aux._cderi), c, c, optimize=True)


@pytest.fixture(scope='module')
def water():
    mol = molecule(ATOMS)
    mf = make_scf_tight(mol)
    mf.kernel()
    return mol, mf


def h2co(shift=None):
    m = gto.M(atom=H2CO_TWIST, basis='cc-pvdz', verbose=0)
    if shift is not None:
        m.set_geom_(m.atom_coords() + shift, unit='Bohr')
    mf = scf.RHF(m).density_fit(auxbasis=JKFIT)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle, mf.verbose = 1e-14, 1e-11, 200, 0
    mf.kernel()
    return m, mf


def total(mol, mf, nf, kind):
    ref = CC2Reference(mol, mf, nf, AUX, Numerics())
    e = ref.e_cc2
    return e if kind is None else e + ref.roots(kind, 2)[0]['omega']


def random_problem(seed=3, no=3, nv=4, naux=6):
    rng = np.random.default_rng(seed)
    n = no + nv
    B = 0.3 * rng.standard_normal((naux, n, n))
    B = B + B.transpose(0, 2, 1)
    f = 0.2 * rng.standard_normal((n, n))
    f = f + f.T + np.diag(np.r_[-np.ones(no), np.ones(nv)])

    def amplitudes():
        def a(*s):
            return 0.1 * rng.standard_normal(s)

        def anti(x):
            x = x - x.transpose(1, 0, 2, 3)
            return x - x.transpose(0, 1, 3, 2)
        return cl.Amplitudes(a(nv, no), a(nv, no), anti(a(nv, nv, no, no)), a(nv, nv, no, no),
                             anti(a(nv, nv, no, no)))
    return rng, no, f, B, amplitudes


def lagrangian(t, w, f, B, no, energy_weight=1.0):
    """S = energy_weight E_c + w . Omega, the forward value the reverse pass is checked against."""
    fw = cl.Forward(t, f, B, no)
    return energy_weight * fw.energy() + fw.residual().dot(w)


def test_reverse_pass_is_the_complex_step_derivative():
    rng, no, f, B, amplitudes = random_problem()
    t, w = amplitudes(), amplitudes()
    dt, df_, dB, (y, X) = cl.reverse(t, w, f, B, no, energy_weight=0.7, factored=True)
    h = 1e-30
    ok = True
    for name in ('t', 'f', 'B'):
        if name == 't':
            d = amplitudes()
            ref = lagrangian(t.map(lambda x: x.astype(complex)) + d.scale(1j * h), w, f, B, no, 0.7).imag / h
            got = dt.dot(d)
        elif name == 'f':
            d = rng.standard_normal(f.shape)
            ref, got = lagrangian(t, w, f + 1j * h * d, B, no, 0.7).imag / h, np.sum(df_ * d)
        else:
            d = rng.standard_normal(B.shape)
            ref, got = lagrangian(t, w, f, B + 1j * h * d, no, 0.7).imag / h, np.sum(dB * d)
        ok &= check(abs(ref - got) < 1e-13 * max(1.0, abs(ref)), f'dS/d{name} = complex step',
                    f'{got:+.15f} vs {ref:+.15f}')
    G = np.einsum('ma,mbQ->Qab', y, X)
    vv = dB[:, no:, no:]
    err = np.abs((G + G.transpose(0, 2, 1)) - (vv + vv.transpose(0, 2, 1))).max()
    ok &= check(err < 1e-14, 'factored vv block = the whole one', f'{err:.1e}')
    assert ok


def test_explicit_lagrangian_is_ee_cc3_cc2(water):
    mol, mf = water
    b = tool_factors(mol, mf, NF)
    eps = mf.mo_energy[NF:]
    no = mol.nelectron // 2 - NF
    f = np.diag(eps)
    ok = True
    for spin, s in (('singlet', 1.0), ('triplet', -1.0)):
        d = EESpace(core_hamiltonian(eps, b, no), b, eps, no, spin)
        rng = np.random.default_rng(1)
        t1 = 0.05 * rng.standard_normal((len(eps) - no, no))
        t2 = 0.05 * rng.standard_normal((len(eps) - no,) * 2 + (no, no))
        t2 = 0.5 * (t2 + t2.transpose(1, 0, 3, 2))
        d.set_amplitudes(t1, t2)
        r1 = d.evaluate(TERMS['GS'][(1, 'aa')], d.hd, d.t2)
        fw = cl.Forward(cl.singlet(t1, t2), f, b, no)
        ok &= check(np.abs(r1 - fw.residual().t1a).max() < 1e-13 and abs(d.energy() - fw.energy()) < 1e-13,
                    f'{spin}: E_c and singles residual at random t = ee-cc3')
        CC2(d).ground()
        t = cl.singlet(d.t1, d.t2ab)
        res = max(float(np.abs(x).max()) for x in cl.residual(t, f, b, no).blocks())
        ok &= check(res < 1e-7, f'{spin}: Omega = 0 at ee-cc3 ground state', f'{res:.1e}')
        ref = type('R', (), dict(t=t, f=f, b=b, no=no))()
        for r in CC2(d).roots(2):
            R, L = cl.from_ee_right(r['r1'], r['r2'], s), cl.from_ee_left(r['l1'], r['l2'], s)
            w = r['omega']
            eR = max(float(np.abs(x).max()) for x in (jacobian_product(ref, R) - R.scale(w)).blocks())
            eL = max(float(np.abs(x).max()) for x in (left_product(ref, L) - L.scale(w)).blocks())
            ok &= check(eR < 1e-6 and eL < 1e-6 and abs(L.dot(R) - 1) < 1e-12,
                        f'{spin} root {w:.6f}: A R = w R, P(L A) = w L, <L|R> = 1', f'{eR:.1e}, {eL:.1e}')
    assert ok


def test_front_end_is_ee_cc3(water):
    mol, mf = water
    ref = CC2Reference(mol, mf, NF, AUX, Numerics())
    b = tool_factors(mol, mf, NF)
    eps = mf.mo_energy[NF:]
    no = mol.nelectron // 2 - NF
    ok = True
    eri = np.abs(np.einsum('Qpq,Qrs->pqrs', b, b) - np.einsum('Qpq,Qrs->pqrs', ref.b, ref.b)).max()
    ok &= check(eri < 1e-13, '(pq|rs) of the front end = the tool\'s', f'{eri:.1e}')
    # the reference ground state to the front end's own tolerance (CC2_GROUND_TOL): ee-cc3's default stops at
    # max |Omega| 1e-8, where E_c is good to about 1e-10 Ha
    d = EESpace(core_hamiltonian(eps, b, no), b, eps, no, 'singlet',
                numerics=Numerics(cc3={'ground_conv_tol': CC2_GROUND_TOL}))
    de = abs(CC2(d).ground() - ref.ground())
    ok &= check(de < 1e-10, 'E_c = ee-cc3 on the tool\'s factors', f'{de:.1e} Ha')
    rows = excitation_energies(b, eps, no, ['singlet', 'triplet'], 3, ['cc2'])
    for spin in ('singlet', 'triplet'):
        tool = np.array([r['omega'] for r in rows[spin]])
        raw = np.array([r['omega'] for r in ref.roots(spin, 3, polish=False)])
        pol = ref.roots(spin, 3)
        dp = np.abs(np.array([r['omega'] for r in pol]) - tool).max()
        ok &= check(np.abs(raw - tool).max() < 3e-9 and dp < 3e-9,
                    f'{spin}: roots = excitation_energies(cc2)', f'raw {np.abs(raw - tool).max():.1e}, '
                    f'polished {dp:.1e} Ha')
        ok &= check(all(r['converged'] and r['residual'] < CC2_ROOT_RESIDUAL for r in pol),
                    f'{spin}: polished residuals', str([f"{r['residual']:.1e}" for r in pol]))
    assert ok


def test_water_forces_against_finite_differences(water):
    mol, mf = water
    ok = True
    for kind in KINDS:
        F, _ = cc2_force(mol, mf, NF, AUX, spin=kind, numerics=TWO_ROOTS)
        for a in range(mol.natm):
            for x in range(3):
                def e(h):
                    s = np.zeros((mol.natm, 3))
                    s[a, x] = h
                    m = molecule(ATOMS, shift=s)
                    f = make_scf_tight(m)
                    f.kernel()
                    return total(m, f, NF, kind)
                fd = five_point(e, FD_STEP)
                ok &= check(abs(F[a, x] - fd) < 1e-8, f'{kind or "S0"} dE/dR[{a},{x}] = FD',
                            f'{F[a, x]:+.10f} vs {fd:+.10f}, {F[a, x] - fd:+.1e}')
    assert ok


def test_dense_equals_tiled(water):
    ok = True
    for mol, mf, nf in (water + (NF,), h2co() + (NF_H2CO,)):
        for kind in KINDS:
            F, _ = cc2_force(mol, mf, nf, AUX, spin=kind, numerics=TWO_ROOTS)
            Ft, _ = cc2_force_tiled(mol, mf, nf, AUX, spin=kind, numerics=TWO_ROOTS, **TILED)
            err = np.abs(F - Ft).max()
            ok &= check(err < 1e-10, f'{mol.atom_symbol(1)} {kind or "S0"}: dense = tiled', f'{err:.1e}')
    assert ok


def test_tiled_force_refuses_what_does_not_fit(water, monkeypatch):
    from src.gradients.cc2 import cc2_gradient
    mol, mf = water
    small = mol.copy()
    small.max_memory = 1e-3

    def never(*args, **kwargs):
        raise AssertionError('the reference was built before the memory estimate')
    monkeypatch.setattr(cc2_gradient, 'CC2Reference', never)
    with pytest.raises(MemoryError, match='tiled force'):
        cc2_force_tiled(small, mf, NF, AUX, spin='singlet', numerics=TWO_ROOTS)


def test_formaldehyde_forces_against_finite_differences():
    mol, mf = h2co()
    ok = True
    for kind in KINDS:
        F, _ = cc2_force(mol, mf, NF_H2CO, AUX, spin=kind, numerics=TWO_ROOTS)
        for a, x in ((0, 0), (1, 2), (2, 1), (3, 0)):
            def e(h):
                s = np.zeros((4, 3))
                s[a, x] = h
                return total(*h2co(s), NF_H2CO, kind)
            fd = five_point(e, FD_STEP)
            ok &= check(abs(F[a, x] - fd) < 1e-7, f'H2CO {kind or "S0"} dE/dR[{a},{x}] = FD',
                        f'{F[a, x]:+.10f} vs {fd:+.10f}, {F[a, x] - fd:+.1e}')
    assert ok


def models(mol, make_scf, kind):
    s0 = CC2State(HFState(mol, make_scf), NF, AUX, force_route='dense', numerics=NUMERICS)
    return s0 if kind is None else CC2ExcitedState(s0, kind, 0)


def test_relaxed_density_is_the_field_derivative(water):
    mol, _ = water
    O = mol.intor('int1e_r')[2]
    ok = True
    for kind in KINDS:
        st = models(mol, make_scf_tight, kind)
        D = st(np.zeros_like(O), 0.0).dm_eff
        fd = five_point(lambda lam: models(mol, make_scf_tight, kind)(lam * O, 0.0).energy)
        an = float(np.sum(D * O))
        ok &= check(abs(an - fd) < 1e-8, f'{kind or "S0"}: Tr(D_eff mu_z) = dE/dlambda', f'{an:+.10f} vs {fd:+.10f}')
    assert ok


def test_eps_one_is_the_gas_phase(water):
    mol, _ = water
    env = SolventScreening(mol, eps=1.0, eps_static=1.0, allow_static_eps=True)
    ok = True
    for kind in KINDS:
        gas, cont = NoMedium(mol), ContinuumField.from_environment(env)
        s_gas, s_cont = models(mol, make_scf_loop, kind), models(mol, make_scf_loop, kind)
        r_gas = sl.equilibrate(s_gas, gas, numerics=NUMERICS)
        r_cont = sl.equilibrate(s_cont, cont, numerics=NUMERICS)
        F_gas, F_cont = sl.force(s_gas, gas, r_gas), sl.force(s_cont, cont, r_cont)
        ok &= check(abs(r_cont.energy - r_gas.energy) < 1e-10 and np.abs(r_cont.dm_eff - r_gas.dm_eff).max() < 1e-9
                    and np.abs(F_cont - F_gas).max() < 1e-10,
                    f'{kind or "S0"}: G_eq, D_eff and force at eps = 1 = gas',
                    f'dG {r_cont.energy - r_gas.energy:+.1e}, max |dF| {np.abs(F_cont - F_gas).max():.1e}')
    assert ok


def test_numerics_are_handed_in_once(water):
    from src.Base.numerics.constants import CC2_GROUND_TOL
    from src.gradients.cc2.reference import kernel_numerics
    from src.photophysics.method_plugins import CC2Plugin
    mol, mf = water
    with pytest.raises(TypeError, match='Numerics'):
        CC2Reference(mol, mf, NF, AUX)
    ref = CC2Reference(mol, mf, NF, AUX, TWO_ROOTS)
    with pytest.raises(ValueError, match='reads its Numerics'):
        cc2_force(mol, mf, NF, AUX, numerics=Numerics(), ref=ref)
    k = ref._kernel_numerics
    assert k.cc3.ground_conv_tol == CC2_GROUND_TOL and k.parent == TWO_ROOTS.identity()
    assert kernel_numerics(k) is k
    plug = CC2Plugin(basis='6-31g', auxbasis=AUX, jk_auxbasis=JKFIT, frozen=NF, numerics=TWO_ROOTS)
    assert plug.root_numerics(2) is TWO_ROOTS and plug.root_numerics(None) is TWO_ROOTS
    assert plug.root_numerics(3) is plug.root_numerics(3) and plug.root_numerics(3).cc3.cc2_nroots == 3


def test_overlap_following_carries_the_root(water, monkeypatch):
    from src.gradients.cc2 import folded_roots, reference
    mol, _ = water
    h0 = np.zeros((mol.nao, mol.nao))
    first = CC2ExcitedState(CC2State(HFState(mol, make_scf_tight), NF, AUX, numerics=TWO_ROOTS), 'singlet', 0,
                            follow='overlap')
    r = first(h0, 0.0)
    y = first.y_follow
    assert r.info['index'] == 0 and np.array_equal(y.mol.atom_coords(), mol.atom_coords())
    assert abs(y.weights(mol, y.T[None])[0] - 1.0) < 1e-12
    shift = np.zeros((mol.natm, 3))
    shift[1, 0] = 0.02
    moved = molecule(ATOMS, shift=shift)
    later = CC2ExcitedState(CC2State(HFState(moved, make_scf_tight), NF, AUX, numerics=TWO_ROOTS), 'singlet', 1,
                            follow='overlap')
    later.y_follow = first.followed_root(y.mol, y.T)
    polish, raised = folded_roots.polish, []

    def flagged(ref, spin, roots):
        out = polish(ref, spin, roots)
        reference.flag('cc2_near_complex_root', 'planted', reference.CC2RootWarning)
        raised.append(1)
        return out
    monkeypatch.setattr(folded_roots, 'polish', flagged)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = later(h0, 0.0)
        _, info = later.force(h0, 0.0)
    assert r.info['index'] == 0 and np.array_equal(later.y_follow.mol.atom_coords(), moved.atom_coords())
    assert [f['flag'] for f in r.info['flags']].count('cc2_near_complex_root') == 1 and raised == [1, 1]
    assert 'cc2_force_omega_mismatch' not in [f['flag'] for f in info['flags']]
    assert later.checkpoint()['y_follow'] is later.y_follow.T
