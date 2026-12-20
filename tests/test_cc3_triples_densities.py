"""Triples densities of the CCSDR(3)-type correction pass (SingletTriples.correction, densities=True): asking for
them changes no bit of the moments, the T3 image or the frequencies (also with release=True, the drivers' path, and
in the paired S1 + T1 pass); they are the same bits on 1-4 simulated ranks; they equal the brute-force sum over every
ordered triple; excitation_energies returns them for the singlet states with the frequencies unchanged.
"""
import numpy as np
import pytest
from pyscf import gto, lib, scf

from src.Base.numerics.numerics import Numerics
from src.SingleReference.CC.ccsd.model import CCSD
from src.SingleReference.CC.cc3.space import EESpace

WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'


@pytest.fixture(scope='module')
def system():
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='weigend')
    mf.conv_tol = 1e-12
    mf.run()
    c, no = mf.mo_coeff, mol.nelectron // 2
    b = np.einsum('Qmn,mp,nq->Qpq', lib.unpack_tril(mf.with_df._cderi), c, c, optimize=True)
    return dict(h1=c.T @ mf.get_hcore() @ c, b=b, no=no, eps=mf.mo_energy)


# ---- triples densities of the correction pass (SingletTriples.correction, densities=True) -------------------------
def _correction_args(system, seed=7):
    from src.SingleReference.CC.dfbase.hamiltonian import differentiated
    ds = EESpace(system['h1'], system['b'], system['eps'], system['no'], 'singlet')
    CCSD(ds).ground(triples=True)
    dt = EESpace(system['h1'], system['b'], system['eps'], system['no'], 'triplet')
    dt.set_amplitudes(ds.t1, ds.t2ab, True, 'ccsd')
    rng = np.random.default_rng(seed)
    args, t2 = {}, ds.t2_operand()
    for d in (ds, dt):
        r1, l1 = rng.standard_normal(d.d1.shape), rng.standard_normal(d.d1.shape)
        r2 = d.unpack(d.pack(r1, [rng.standard_normal(d.d2.shape)] * 2))[1]
        l2 = d.unpack(d.pack(l1, [rng.standard_normal(d.d2.shape)] * 2))[1]
        hr = differentiated(d.h1, d.b, d.t1, r1, d.s)
        args[d.spin] = ([(ds.hd, d.right_vectors(None, r2)), (hr, t2)], (ds.hd, d.left_vectors(l1, l2)), 0.33 + 0.01 * d.s,
                        (ds.hd, t2, hr))
    return ds, args


@pytest.mark.parametrize('occ_block', [None, 2])
def test_triples_densities_leave_the_correction_unchanged(system, occ_block):
    """Asking for the densities changes no bit of the moments or the T3 image; the paired pass gives the singlet's
    densities with the same bits as its own run, and the triplet's result as before."""
    from src.SingleReference.CC.cc3.triples import TriplesCorrection
    ds, args = _correction_args(system)
    tc = TriplesCorrection(ds.no, ds.nv, ds.eps, block=occ_block)
    off = tc.run(*args['singlet'], singlet=True)
    on = tc.run(*args['singlet'], singlet=True, densities=True)
    assert np.array_equal(off[0], on[0]) and all(np.array_equal(off[1][k], on[1][k]) for k in off[1])
    assert set(on[2]) == {'ground', 'right', 'left'}
    pair = tc.run_pair(args['singlet'], args['triplet'], densities=True)
    assert np.array_equal(pair[0][0], on[0])
    assert all(np.array_equal(pair[0][2][k], on[2][k]) for k in on[2])
    ref_t = tc.run(*args['triplet'], singlet=False)
    assert len(pair[1]) == 2 and np.array_equal(pair[1][0], ref_t[0])


def test_triples_densities_are_the_same_bits_on_ranks(system, monkeypatch):
    """Densities summed per chunk of triples in triple order: bitwise equal on 1, 2, 3 and 4 simulated ranks (chunks
    of 3 triples, so several chunks and ranks with empty chunks)."""
    from src.Base.utils.parallel.simulated_comm import run_simulated
    from src.SingleReference.CC.cc3 import triples as cc3_triples_batched
    from src.SingleReference.CC.cc3.triples import TriplesCorrection
    monkeypatch.setattr(cc3_triples_batched, 'CC3_TRIPLES_DENSITY_CHUNK', 3)
    ds, args = _correction_args(system)

    def rank(comm):
        return TriplesCorrection(ds.no, ds.nv, ds.eps, block=2).run(*args['singlet'], comm=comm, singlet=True,
                                                                  densities=True)[2]
    one = run_simulated(rank, 1)[0]
    for size in (2, 3, 4):
        for got in run_simulated(rank, size):
            assert all(np.array_equal(got[k], one[k]) for k in one)


def test_triples_densities_equal_the_sum_over_every_ordered_triple():
    """CH2O/6-31G: the unique-triple densities with their ordering multiplicities = the brute-force sum over every
    ordered (i, j, k) (not all equal) of sum_cd X^acd X^bcd, X built directly for that ordering."""
    from src.SingleReference.CC.cc3.triples import (SingletTriples, TriplesCorrection, _Slices,
                                                               contravariant)
    mol = gto.M(atom='C 0 0 -0.5296; O 0 0 0.6745; H 0 0.9343 -1.1177; H 0 -0.9343 -1.1177', basis='6-31g',
                verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='weigend')
    mf.conv_tol = 1e-11
    mf.run()
    c, no = mf.mo_coeff, mol.nelectron // 2
    b = np.einsum('Qmn,mp,nq->Qpq', lib.unpack_tril(mf.with_df._cderi), c, c, optimize=True)
    sysd = dict(h1=c.T @ mf.get_hcore() @ c, b=b, no=no, eps=mf.mo_energy)
    ds, args = _correction_args(sysd)
    right, left, w0, ground = args['singlet']
    got = TriplesCorrection(ds.no, ds.nv, ds.eps).run(right, left, w0, ground, singlet=True, densities=True)[2]
    sk = SingletTriples(ds.no, ds.nv, ds.eps)
    state = sk._correction_setup(right, left, w0, ground, 1)
    slices = _Slices(sk.blocks, ds.nv)
    nv = ds.nv
    ref = {k: np.zeros((nv, nv)) for k in ('ground', 'right', 'left')}
    for i in range(no):
        for j in range(no):
            for k in range(no):
                if i == j == k:
                    continue
                ijk = (i, j, k)
                dinv = sk.inverse_gap(w0, ijk)
                hd, t2, _ = state['ground']
                xs = {'ground': contravariant(sk._v([(hd, t2)], ijk, slices)) * sk.inverse_gap(0.0, ijk),
                      'right': sk._v(state['sources'], ijk, slices) * dinv,
                      'left': sk._v_left(state['lham'], state['llay'], ijk, slices) * dinv}
                for key, x in xs.items():
                    y = x.reshape(nv, nv * nv)
                    ref[key] += y @ y.T
    for key in ref:
        assert np.max(np.abs(got[key] - ref[key])) < 1e-10 * np.max(np.abs(ref[key]))


def _copied(args):
    """The arguments with fresh right lists (release=True empties the list it is given)."""
    return {spin: (list(a[0]),) + tuple(a[1:]) for spin, a in args.items()}


@pytest.mark.parametrize('occ_block', [None, 2])
def test_triples_densities_with_release_equal_without(system, occ_block):
    """release=True (the drivers' path: the right sources' doubles freed after the setups) gives the same bits as
    release=False with densities, in run and in run_pair."""
    from src.SingleReference.CC.cc3.triples import TriplesCorrection
    ds, args = _correction_args(system)
    tc = TriplesCorrection(ds.no, ds.nv, ds.eps, block=occ_block)
    keep = tc.run(*_copied(args)['singlet'], singlet=True, densities=True)
    freed = tc.run(*_copied(args)['singlet'], singlet=True, densities=True, release=True)
    pk = tc.run_pair(*[_copied(args)[s] for s in ('singlet', 'triplet')], densities=True)
    a = _copied(args)
    pf = tc.run_pair(a['singlet'], a['triplet'], densities=True, release=True)
    for x, y in ((keep, freed), (pk[0], pf[0])):
        assert np.array_equal(x[0], y[0]) and all(np.array_equal(x[2][k], y[2][k]) for k in x[2])
    assert np.array_equal(pk[1][0], pf[1][0])
    assert all(np.array_equal(keep[2][k], pf[0][2][k]) for k in keep[2])


@pytest.mark.parametrize('fno', [False, True])
def test_excitation_energies_densities_leave_the_frequencies(system, fno):
    """t_cc2 on S1 and T1 (paired pass) with triples_densities: the same frequencies to the last bit, densities in
    the singlet rows, and with FNO the basis of the frozen natural virtuals."""
    from src.SingleReference.CC.drivers.ee import excitation_energies
    num = Numerics().derive('fno keeping 80 %', cc3={'fno_fraction': 0.8}) if fno else Numerics()
    args = (system['b'], system['eps'], system['no'], ['singlet', 'triplet'], 1, ('t_cc2',))
    off = excitation_energies(*args, numerics=num)
    on = excitation_energies(*args, numerics=num, triples_densities=True)
    for spin in ('singlet', 'triplet'):
        for a, b in zip(off[spin], on[spin]):
            assert a['corrected_omega'] == b['corrected_omega'] and a['omega'] == b['omega']
    dens = on['singlet'][0]['corrected_triples_densities']
    assert set(dens) == {'ground', 'right', 'left'} and 'corrected_triples_densities' not in on['triplet'][0]
    basis = on['triples_density_basis']
    nv = len(system['eps']) - system['no']
    assert (basis is None) == (not fno)
    assert dens['right'].shape == ((nv, nv) if not fno else (basis.shape[1],) * 2)
