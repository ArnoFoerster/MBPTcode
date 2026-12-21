"""Finite-difference oracles of the CC2 couplings (tests/cc2_transport.py): water (bent), STO-3G, one frozen core,
cc-pvdz-ri / cc-pvdz-jkfit, one fixed unit direction u without net translation, central differences at h = 2e-3
and 1e-3 Bohr, Richardson.

  1. d_mn (amplitude term, symmetric gauge): u . F_12 and u . F_21 (cc2_coupling.derivative_coupling, directed)
     against d/dh <L_m(R0)| R_n(h)> of transported amplitudes, to 1e-7 relative (measured 1.6e-10).
  2. F_n0 = <L_1| d CC> (cc2_ground_coupling on the method-general layer: the numerator L_1 xi^H' / (E_0 - E_1)
     and the orbital term of the exact <L_1|e^-T p^+ q e^T|0>) against d/dh <L_1(R0)|CC(h)> in the determinant
     space, to 1e-7 relative (measured 4.3e-11; with the CC2 model's L xi^X density in the orbital term it was 1.0e-5).
  3. F_0n = <Lambda_0| d R_1~> (the pseudo-energy <Lambda_0(R)|R_1~(R0)>: zeta = -R/omega, one kappa solve, the
     exact transition density) against d/dh <Lambda_0(R0)|R_1~(h)>, to 1e-7 relative (measured 1.0e-10; the earlier
     numerator-over-gap seed was 1.6e-2 off).
  4. sd_density (the generated EOM densities without triples) equals the full generated routines with zero triples.
  5. The spin-block densities (sd_density_blocks) equal sd_density's on twisted formaldehyde cc-pVDZ, S1 (dense
     oracle, tests/cc2_dense.py): closed-shell, both spins and tiled, to 1e-10.
  6. F_0n and F_n0 there (the folded route, its closed-shell blocks assembled from the tiles) equal the dense
     oracle's with the spin-orbital densities, to 1e-10 relative.

The overlaps are taken on the dense oracle's amplitudes and roots (tests/cc2_dense.py, on the same RI factors); the
analytic couplings are the production (folded) route's, each root signed as the dense one.

Run: python -m pytest tests/test_cc2_coupling_transport.py
"""
import numpy as np
import pytest

from src.Base.numerics.numerics import Numerics
from src.gradients.cc2 import cc2_coupling as cc
from src.gradients.cc2 import cc2_spectrum as cs
from src.gradients.cc2.cc2_ground_coupling import cc2_ground_coupling
from src.gradients.cc2.reference import CC2Reference
from tests import cc2_dense as cd
from tests import cc2_transport as ct
from tests.adc_common import ATOMS, AUX, NF, check, make_scf_tight, molecule

STEPS = (2e-3, 1e-3)


def setup(mol):
    """The dense oracle's reference on mol."""
    mf = make_scf_tight(mol)
    mf.kernel()
    ref = cd.DenseReference(mol, mf, NF, AUX, Numerics())
    ref.ground()
    return ref


@pytest.fixture(scope='module')
def oracle():
    mol0 = molecule(ATOMS, basis='sto-3g')
    ref0 = setup(mol0)
    S0 = ref0.roots('singlet', 3)
    fol = CC2Reference(mol0, ref0.mf, NF, AUX, Numerics(), ri=ref0.ri)
    spec = cs.CC2Spectrum(fol, fol.e_cc2, {'singlet': cd.align(fol.roots('singlet', 3), S0),
                                           'triplet': fol.roots('triplet', 2)}, [], Numerics())
    u = ct.direction(mol0.natm)
    st0 = ct.DeterminantStates(ref0, cd.ground_multipliers(ref0))
    vals = {k: {} for k in ('F_12', 'F_21', 'F_0n', 'F_n0')}
    for h in STEPS:
        for sgn in (1, -1):
            refh = setup(ct.displaced(mol0, u, sgn * h))
            Sh = refh.roots('singlet', 3)
            Ro, Rv = ct.block_rotations(ref0, refh)
            Rt = [ct.transport(r['R'], Ro, Rv) for r in Sh]

            def pick(n):
                k = max(range(len(Rt)), key=lambda k: abs(S0[n]['L'].dot(Rt[k])))
                return Rt[k].scale(1.0 / S0[n]['L'].dot(Rt[k])), Sh[k]
            R2t, _ = pick(1)
            R1t, r1h = pick(0)
            vals['F_12'][h, sgn] = S0[0]['L'].dot(R2t)
            vals['F_21'][h, sgn] = S0[1]['L'].dot(R1t)
            sth = ct.DeterminantStates(refh, cd.ground_multipliers(refh))
            ov = ct.cross_overlap(st0, sth)
            Lb = st0.bra(S0[0]['L'])
            kn = sth.ket(r1h['R'])
            kn = kn / ov(Lb, kn)
            vals['F_0n'][h, sgn] = ov(st0.lambda0, kn)
            vals['F_n0'][h, sgn] = ov(Lb, sth.cc)
    fd = {}
    for k, v in vals.items():
        c = {h: (v[h, 1] - v[h, -1]) / (2 * h) for h in STEPS}
        fd[k] = ct.richardson(c, STEPS)
    F12, info = cc.derivative_coupling(spec, ('singlet', 0), ('singlet', 1))
    F0n, Fn0, _ = cc2_ground_coupling(spec, ('singlet', 0))
    an = {'F_12': np.sum(F12 * u), 'F_21': np.sum(info['F_nm'] * u), 'F_0n': np.sum(F0n * u),
          'F_n0': np.sum(Fn0 * u)}
    return an, fd


@pytest.mark.parametrize('key', ['F_12', 'F_21', 'F_n0', 'F_0n'])
def test_coupling_against_transported_overlaps(oracle, key):
    an, fd = oracle
    rel = abs(an[key] - fd[key]) / abs(fd[key])
    assert check(rel < 1e-7, f'{key}: analytic = finite difference of the overlap',
                 f'{an[key]:+.10f} vs {fd[key]:+.10f}, relative {rel:.1e}')


def test_sd_density_is_the_generated_density_without_triples():
    from src.SingleReference.CC.ccsdt.density import d1_blocks
    from tests import sd_density
    from src.SingleReference.CC.ccsdt.generated.spin_orbital import ee_density
    rng = np.random.default_rng(0)
    no, nv = 4, 5

    def anti(x):
        x = x - x.transpose(1, 0, 2, 3)
        return x - x.transpose(0, 1, 3, 2)
    t1, l1, r1 = (0.1 * rng.standard_normal(s) for s in ((nv, no), (no, nv), (nv, no)))
    t2, r2 = anti(0.1 * rng.standard_normal((nv, nv, no, no))), anti(rng.standard_normal((nv, nv, no, no)))
    l2 = anti(0.1 * rng.standard_normal((no, no, nv, nv)))
    z_o, z_v = np.zeros((no,) * 3 + (nv,) * 3), np.zeros((nv,) * 3 + (no,) * 3)
    o, v = slice(0, no), slice(no, no + nv)
    kd = np.eye(no + nv)
    rho, star, g = (np.zeros((no + nv,) * 2) for _ in range(3))
    for k, (a, b) in {'oo': (o, o), 'vv': (v, v), 'ov': (o, v), 'vo': (v, o)}.items():
        rho[a, b] = getattr(ee_density, 'rho_' + k)(l1, l2, z_o, r1, r2, z_v, t1, t2, z_v, kd, o, v)
        star[a, b] = getattr(ee_density, 'rho_star_' + k)(l1, l2, z_o, t1, t2, z_v, kd, o, v)
        g[a, b] = getattr(d1_blocks, 'd1_' + k)(t1, t2, z_v, l1, l2, z_o, kd, o, v)
    err = max(np.abs(rho - sd_density.transition_density(l1, l2, r1, r2, t1, t2)).max(),
              np.abs(star - sd_density.left_transition_density(l1, l2, t1, t2)).max(),
              np.abs(g - sd_density.ground_density(t1, t2, l1, l2)).max())
    assert check(err < 1e-15, 'sd_density = generated densities with zero triples', f'{err:.1e}')


@pytest.fixture(scope='module')
def formaldehyde():
    """Twisted formaldehyde cc-pVDZ (two frozen cores, cc-pvdz-ri / cc-pvdz-jkfit): the dense oracle's reference and
    S1, and the production CC2 spectrum on the same RI factors (its S1 signed as the dense one)."""
    from pyscf import gto, scf
    from tests.adc_common import JKFIT
    mol = gto.M(atom='C 0 0 0.0; O 0.05 -0.03 1.25; H 0.12 0.943 -0.588; H -0.20 -0.943 -0.588', basis='cc-pvdz',
                verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis=JKFIT)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-14, 1e-11, 200
    mf.kernel()
    dense = cd.DenseReference(mol, mf, 2, AUX, Numerics())
    D = dense.roots('singlet', 2)
    ref = CC2Reference(mol, mf, 2, AUX, Numerics(), ri=dense.ri)
    S = cd.align(ref.roots('singlet', 2), D)
    return dense, D[0], cs.CC2Spectrum(ref, ref.e_cc2, {'singlet': S, 'triplet': ref.roots('triplet', 1)}, [],
                                       Numerics())


def test_spin_block_densities_are_the_spin_orbital_ones(formaldehyde):
    """5. The S0-S1 transition densities on spin blocks (sd_density_blocks; closed-shell alpha only, both
    spins, and tiled to a 200 kB budget) equal tests/sd_density on the spin-orbital expansion to 1e-10."""
    from src.SingleReference.CC.ccsdt.density import sd_density_blocks as sb
    from tests import sd_density as so_ref
    ref, r, _ = formaldehyde
    tbar = cd.ground_multipliers(ref)
    t, l, rb = sb.amplitude_blocks(ref.t), sb.amplitude_blocks(tbar, False), sb.amplitude_blocks(r['R'])
    r0 = -float(tbar.dot(r['R']))
    so = so_ref.exact_transition_density(ref, tbar, r['R'])
    got = {'closed': cd.exact_transition_density(ref, tbar, r['R'])}
    for name, kw in (('both', {'spins': 'both'}), ('tiled', {'budget': 200_000})):
        got[name] = cd._charge(ref, sb.transition_density(*l, *rb, *t, **kw) + r0 * sb.ground_density(*t, *l, **kw))
    got['left'] = cd.exact_left_density(ref, r['L'])
    so_left = so_ref.exact_left_density(ref, r['L'])
    for name, g in got.items():
        err = np.abs(g - (so_left if name == 'left' else so)).max()
        assert check(err < 1e-10, f'{name}: spin blocks = spin orbitals', f'{err:.1e}')


def test_couplings_equal_the_dense_ones_with_spin_orbital_densities(formaldehyde, monkeypatch):
    """6. F_0n and F_n0 of formaldehyde's S1 on the folded route equal the dense oracle's with the spin-orbital
    densities to 1e-9 Ha/bohr (the two routes' roots and multipliers agree to their solver tolerances)."""
    from src.gradients.cc2 import cc2_ground_coupling as cgc
    from tests import sd_density as so_ref
    dense, r, spec = formaldehyde
    F0n, Fn0, _ = cgc.cc2_ground_coupling(spec, ('singlet', 0))
    for name in ('exact_transition_density', 'exact_left_density'):
        monkeypatch.setattr(cd, name, getattr(so_ref, name))
    G0n, Gn0 = cd.cc2_ground_coupling(dense, r)
    for key, a, b in (('F_0n', F0n, G0n), ('F_n0', Fn0, Gn0)):
        err = np.abs(a - b).max()
        assert check(err < 1e-9, f'{key}: folded = dense with spin-orbital densities',
                     f'{err:.1e} Ha/bohr of max {np.abs(b).max():.1e}')
