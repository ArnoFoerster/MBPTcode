"""The folded RI-CC2 Lagrangian, the production route (gradients.cc2: cc2_folded, folded_lagrangian, folded_roots,
cc2_spectrum, cc2_ground_coupling, properties.cc2_spin_vibronic), against the dense spin-block oracle
(tests/cc2_lagrangian.py, tests/cc2_dense.py):

  1. the closed-shell tiled reverse pass on random closed-shell data (two occupied tiles): its base equals
     the dense reverse pass (E_c + w . Omega), and its tangent the dense complex step along R (L . Omega, singlet and
     triplet R), for dS/dt1, dS/df, dS/dB (assembled from its blocks and virtual-virtual terms) and the doubles'
     dS/dt2, to 1e-14;
  2. water 6-31G (bent, one frozen core), both routes on the same RI factors with every multiplier solve at 1e-14,
     the folded roots signed as the dense ones: E_c to 1e-12 Ha and omega to 1e-10 Ha (3e-9 eV); the Lagrangian
     pieces (gamma, Gamma) of E_c, of an S1 and a T1 state and of an interstate seed; the spectrum's transition
     densities (<0|X|n> LR and EOM, <n|X|0>, S-S, S-T, T-S, T-T, alpha and beta); the ground-excited seeds and
     F_0n's pieces with the exact densities; the spin-vibronic remainder's t response (S->T, T->S): each to 1e-9 of
     its largest element;
  3. twisted formaldehyde cc-pVDZ (two frozen cores): the S0, S1 and T1 forces (dense engine and tiled engine) equal
     the dense oracle's on its own roots to 1e-10 Ha/Bohr at the default multiplier tolerance;
  4. the folded roots of water have the dense polish's frequencies to 1e-10 Ha and residuals below the tolerance;
  5. CC2.roots on singles (the force reference's drivers) gives the default roots (with doubles) to 1e-12
     (formaldehyde aug-cc-pVDZ, singlet and triplet);
  6. the reference's dressed Hamiltonian, released (CC2Reference.release_dressed) and made again, and the roots
     solved on it have the same bits as before (water);
  7. two folded roots that reach one state (parallel right singles) are flagged 'cc2_roots_coincide'.

Run: python -m pytest tests/test_cc2_folded.py
"""
import warnings

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerics.numerics import Numerics
from src.SingleReference.CC.cc2.model import CC2
from src.gradients import df_correlation_force as dcf
from src.gradients.cc2 import cc2_folded as cf
from src.gradients.cc2 import cc2_gradient as cg
from src.gradients.cc2 import cc2_ground_coupling as cgc
from src.gradients.cc2 import cc2_spectrum as cs
from src.gradients.cc2 import folded_lagrangian as fl
from src.gradients.cc2.reference import CC2Reference
from src.properties import cc2_spin_vibronic as sv
from tests import cc2_dense as cd
from tests import cc2_lagrangian as cl
from tests.adc_common import ATOMS, AUX, JKFIT, NF, check, make_scf_tight, molecule

H2CO_TWIST = 'C 0 0 0.0; O 0.05 -0.03 1.25; H 0.12 0.943 -0.588; H -0.20 -0.943 -0.588'
TILES = [(0, 2), (2, 3)]


def _err(a, b):
    return float(np.abs(a - b).max() / max(1e-300, np.abs(b).max()))


@pytest.fixture(scope='module')
def random_system():
    rng = np.random.default_rng(5)
    no, nv, naux = 3, 5, 7
    n = no + nv
    B = rng.normal(size=(naux, n, n))
    B = 0.3 * (B + B.transpose(0, 2, 1))
    f = np.diag(np.r_[np.sort(rng.normal(size=no)) - 2, np.sort(rng.normal(size=nv)) + 1])

    def vec(p, scale=0.1):
        x1 = scale * rng.normal(size=(nv, no))
        ab = scale * rng.normal(size=(nv, nv, no, no))
        ab = 0.5 * (ab + p * ab.transpose(1, 0, 3, 2))
        aa = scale * rng.normal(size=(nv, nv, no, no))
        aa = aa - aa.transpose(1, 0, 2, 3)
        aa = 0.5 * (aa - aa.transpose(0, 1, 3, 2))
        return x1, aa, ab
    return dict(no=no, nv=nv, B=B, f=f, vec=vec, eps=np.diag(f))


def _amp(x, p):
    return cl.Amplitudes(x[0], p * x[0], x[1], x[2], p * x[1])


def _full(ps, attr='b'):
    return np.concatenate([getattr(ps.tile(a, b), attr) for a, b in TILES], axis=2)


def test_tiled_reverse_is_the_dense_reverse(random_system):
    rs = random_system
    no, B, f = rs['no'], rs['B'], rs['f']
    t, w = rs['vec'](1), rs['vec'](1)
    d = cl.reverse(_amp(t, 1), _amp(w, 1), f, B, no, energy_weight=1.0)
    g = fl.reverse(fl.Dual(t[0]), fl.Doubles(fl.Dual(t[1]), fl.Dual(t[2]), TILES), fl.Dual(w[0]),
                   fl.Doubles(fl.Dual(w[1]), fl.Dual(w[2]), TILES), f, B, no, 1, 1.0)
    eo, ev = rs['eps'][:no], rs['eps'][no:]
    d2 = ev[:, None, None, None] + ev[None, :, None, None] - eo[None, None, :, None] - eo[None, None, None, :]
    errs = {'dt1': _err(g[0].b, d[0].t1a), 'df': _err(g[1].b, d[1]), 'dB': _err(g[2].dense('b'), d[2]),
            'dt2aa': _err(_full(g[3][0]) + d2 * w[1], d[0].t2aa), 'dt2ab': _err(_full(g[3][1]) + d2 * w[2], d[0].t2ab)}
    h = 1e-30
    for s in (1, -1):
        R, L = rs['vec'](s), rs['vec'](s)
        tc = _amp(t, 1).map(lambda x: x.astype(complex)) + _amp(R, s).scale(1j * h)
        dd = cl.reverse(tc, _amp(L, s), f, B, no, energy_weight=0.0)
        gg = fl.reverse(fl.Dual(t[0], R[0]), fl.Doubles(fl.Dual(t[1], R[1]), fl.Dual(t[2], R[2]), TILES),
                        fl.Dual(L[0], None, s), fl.Doubles(fl.Dual(L[1], None, s), fl.Dual(L[2], None, s), TILES),
                        f, B, no, s, 0.0)
        errs.update({f'xi1 {s:+d}': _err(gg[0].t, dd[0].t1a.imag / h), f'xf {s:+d}': _err(gg[1].t, dd[1].imag / h),
                     f'xB {s:+d}': _err(gg[2].dense('t'), dd[2].imag / h),
                     f'xi2aa {s:+d}': _err(_full(gg[3][0].tangent(s)), dd[0].t2aa.imag / h),
                     f'xi2ab {s:+d}': _err(_full(gg[3][1].tangent(s)), dd[0].t2ab.imag / h)})
    ok = True
    for k, e in errs.items():
        ok &= check(e < 1e-14, f'{k}: tiled closed-shell = dense', f'{e:.1e}')
    assert ok


@pytest.fixture(scope='module')
def water():
    """(dense oracle reference, production reference) of water on the same RI factors, multipliers at 1e-14."""
    mol = molecule(ATOMS, basis='6-31g')
    mf = make_scf_tight(mol)
    mf.kernel()
    num = Numerics(cc3={'cc2_multiplier_tol': 1e-14})
    ri = dcf.RIFactors(mol, mf, AUX, num)
    dense, ref = cd.DenseReference(mol, mf, NF, AUX, num, ri=ri), CC2Reference(mol, mf, NF, AUX, num, ri=ri)
    dense.ground()
    ref.ground()
    return dense, ref


def _rel(a, b):
    """max |a - b| / max |b| over a tuple of arrays."""
    return max(_err(np.asarray(x), np.asarray(y)) for x, y in zip(a, b))


def test_folded_route_is_the_dense_oracle(water):
    dense, ref = water
    ok = check(abs(ref.ground() - dense.ground()) < 1e-12, 'E_c: folded = dense',
               f'{ref.ground() - dense.ground():.1e} Ha')
    D = {spin: dense.roots(spin, 2) for spin in ('singlet', 'triplet')}
    F = {spin: cd.align(ref.roots(spin, 2), D[spin]) for spin in D}
    for spin in D:
        dw = max(abs(f['omega'] - d['omega']) for f, d in zip(F[spin], D[spin]))
        ok &= check(dw < 1e-10, f'{spin}: omega folded = dense', f'{dw:.1e} Ha')
    (S, Sd), (T, Td) = (F['singlet'], D['singlet']), (F['triplet'], D['triplet'])
    errs = {}
    for name, sf, sd, ew in (('E_c', [], [], 1.0), ('S1', [(1.0, S[0], S[0])], [(1.0, Sd[0], Sd[0])], 1.0),
                             ('T1', [(1.0, T[0], T[0])], [(1.0, Td[0], Td[0])], 1.0),
                             ('L_S1 A R_S2', [(1.0, S[0], S[1])], [(1.0, Sd[0], Sd[1])], 0.0)):
        errs[f'pieces {name}'] = _rel(cf.lagrangian_pieces(ref, sf, ew)[:2], cd.lagrangian_pieces(dense, sd, ew)[:2])
    for spin in D:
        for k in range(2):
            f, d = F[spin][k], D[spin][k]
            for method in ('lr', 'eom'):
                errs[f'<0|X|{spin} {k}> {method}'] = _rel(cs.right_ground_density(ref, f, method),
                                                          cd.right_ground_density(dense, d['L'], d['R'], d['omega'],
                                                                                  method))
            errs[f'<{spin} {k}|X|0>'] = _rel(cs.left_ground_density(ref, f), cd.left_ground_density(dense, d['L']))
    for (m, md), (n, nd) in (((S[0], Sd[0]), (S[1], Sd[1])), ((S[0], Sd[0]), (T[0], Td[0])),
                             ((T[0], Td[0]), (S[0], Sd[0])), ((T[0], Td[0]), (T[1], Td[1]))):
        errs[f"<{m['spin']}|X|{n['spin']}>"] = _rel(cs.excited_density(ref, m, n),
                                                     cd.excited_density(dense, md['L'], nd['R']))
    spec = cs.CC2Spectrum(ref, ref.e_cc2, F, [], ref.numerics)
    seeds, dseeds = cs.ground_coupling_seeds(spec, ('singlet', 0)), cd.ground_coupling_seeds(dense, Sd[0])
    for k in ('F_0n', 'F_n0'):
        errs[f'seed {k}'] = _rel(seeds[k][:2], dseeds[k])
    errs['F_0n pieces'] = _rel(cgc.forward_pieces(ref, S[0])[:3],
                               cd.forward_pieces(dense, Sd[0]['R'], Sd[0]['omega']))
    errs['<L|e^-T p^+ q e^T|0>'] = _rel((cgc.exact_left_density(ref, S[0]),),
                                        (cd.exact_left_density(dense, Sd[0]['L']),))
    rng = np.random.default_rng(5)
    h = rng.standard_normal((len(ref.eps),) * 2)
    h = 0.01 * (h - h.T)
    for name, (m, md), (n, nd) in (('S->T', (S[0], Sd[0]), (T[0], Td[0])), ('T->S', (T[0], Td[0]), (S[0], Sd[0]))):
        errs[f'SOC t response {name}'] = _rel(sv.element_pieces(ref, m, n, h),
                                              cd.element_pieces(dense, md['L'], nd['R'], h))
    for k, e in errs.items():
        ok &= check(e < 1e-9, f'{k}: folded = dense', f'{e:.1e}')
    assert ok


def test_folded_forces_are_the_dense_ones():
    mol = gto.M(atom=H2CO_TWIST, basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis=JKFIT)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-14, 1e-11, 200
    mf.kernel()
    num = Numerics(cc3={'cc2_nroots': 2})
    dense = cd.DenseReference(mol, mf, 2, AUX, num)
    ok = True
    for spin in (None, 'singlet', 'triplet'):
        F = {'dense oracle': cd.force(dense, spin, None if spin is None else dense.roots(spin, 2)[0])[0],
             'engine dense': cg.cc2_force(mol, mf, 2, AUX, spin=spin, numerics=num)[0],
             'engine tiled': cg.cc2_force_tiled(mol, mf, 2, AUX, spin=spin, numerics=num)[0]}
        for route in ('engine dense', 'engine tiled'):
            d = float(np.abs(F[route] - F['dense oracle']).max())
            ok &= check(d < 1e-10, f"{spin or 'S0'}: folded force ({route}) = dense oracle", f'{d:.1e} Ha/Bohr')
    assert ok


def test_folded_roots_are_the_dense_ones(water):
    """4. the folded roots (folded_roots.polish: singles only, omega self-consistent, <L|R> on the unfolded product)
    have the dense polish's frequencies to 1e-10 Ha and residuals below CC2_ROOT_RESIDUAL."""
    dense, ref = water
    ok = True
    for spin in ('singlet', 'triplet'):
        for d, f in zip(dense.roots(spin, 2), ref.roots(spin, 2)):
            dw = abs(d['omega'] - f['omega'])
            ok &= check(dw < 1e-10 and f['converged'], f'{spin} root: folded omega = dense',
                        f"{dw:.1e} Ha, residual {f['residual']:.1e}")
    assert ok


def test_singles_only_roots_are_the_default_ones():
    """5. CC2.roots on singles (the force reference's drivers: omega, r1, l1 only; <L|R> with the doubles per tile)
    gives the default roots' omega, r1 and normalized l1 to 1e-12, r1 and l1 up to the one sign a root may take:
    formaldehyde aug-cc-pVDZ (two frozen cores), singlet and triplet."""
    mol = gto.M(atom='C 0 0 -0.5296; O 0 0 0.6747; H 0 0.9348 -1.1188; H 0 -0.9348 -1.1188', basis='aug-cc-pvdz',
                verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='aug-cc-pvdz-jkfit')
    mf.conv_tol = 1e-12
    mf.kernel()
    ok = True
    for spin in ('singlet', 'triplet'):
        dense = cd.DenseReference(mol, mf, 2, 'aug-cc-pvdz-ri', Numerics())
        ref = CC2Reference(mol, mf, 2, 'aug-cc-pvdz-ri', Numerics(), ri=dense.ri)
        out = {}
        for route, x in (('dense', dense), ('folded', ref)):
            x.ground()
            out[route] = CC2(x.driver(spin)).roots(2)
        for d, f in zip(out['dense'], out['folded']):
            assert 'r2' not in f and 'l2' not in f
            p = np.sign(np.vdot(d['r1'], f['r1']))
            e = max(abs(d['omega'] - f['omega']), np.abs(d['r1'] - p * f['r1']).max(),
                    np.abs(d['l1'] - p * f['l1']).max())
            ok &= check(e < 1e-12, f'{spin}: singles-only root = default', f'{e:.1e}')
    assert ok


def test_released_dressed_hamiltonian_is_made_again_bitwise(water):
    """6. release_dressed drops the dressed Hamiltonian and the drivers; the next call makes them again from the
    ground state's T1 with the same factors, Fock matrix and roots, bit for bit."""
    _, w = water
    ref = CC2Reference(w.mol, w.mf, NF, AUX, Numerics())
    ref.ground()
    hd = ref.dressed_hamiltonian()
    b0, f0 = np.array(hd.pairs['aaaa'][0][0]), np.array(hd.f['aa'])
    r0 = ref.roots('singlet', 2)
    ref.release_dressed()
    assert ref._hd is None and not ref._drivers
    hd = ref.dressed_hamiltonian()
    r1 = ref.roots('singlet', 2)
    ok = check(np.array_equal(hd.pairs['aaaa'][0][0], b0) and np.array_equal(hd.f['aa'], f0),
               'dressed factors and Fock made again', 'bitwise')
    for a, b in zip(r0, r1):
        ok &= check(a['omega'] == b['omega'] and np.array_equal(a['r1'], b['r1']) and np.array_equal(a['l1'], b['l1']),
                    'root on the remade Hamiltonian', 'bitwise')
    assert ok


def test_coinciding_folded_roots_are_flagged():
    """7. two folded roots whose right singles are parallel (one state reached twice) are flagged
    'cc2_roots_coincide' and kept; distinct roots are not."""
    from src.gradients.cc2 import folded_roots
    rng = np.random.default_rng(1)
    x, y = rng.standard_normal((3, 2)), rng.standard_normal((3, 2))
    roots = [dict(omega=0.3, r1=x), dict(omega=0.3 + 1e-12, r1=-2.0 * x), dict(omega=0.4, r1=y)]
    with pytest.warns(RuntimeWarning, match='roots 0 and 1'):
        folded_roots._flag_coinciding(roots, 'singlet')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        folded_roots._flag_coinciding([roots[0], roots[2]], 'singlet')
