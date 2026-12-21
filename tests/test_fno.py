"""Frozen natural virtuals, the one FNO module (src/SingleReference/CC/fno.py)."""
import numpy as np
import pytest

from src.Base.numerics.numerics import Numerics
from src.SingleReference.CC import fno


def _random_density(n, rng, rank=None):
    x = rng.standard_normal((n, rank or n))
    return x @ x.T


def test_the_plain_path_is_the_ee_cc3_fno_bit_for_bit():
    """Without forced orbitals and labels the kept block is the EE-CC3 FNO's (eigh, descending, then the virtual
    Fock diagonalized in the kept span), to the bit."""
    rng = np.random.default_rng(7)
    eps = np.sort(rng.uniform(0.1, 3.0, 12))
    d = _random_density(12, rng)
    occ, vec = np.linalg.eigh(d)
    order = np.argsort(occ)[::-1]
    occ, vec = occ[order], vec[:, order]
    keep = vec[:, :5]
    e, rot = np.linalg.eigh(keep.T @ np.diag(eps) @ keep)
    u, ev, occ_new, info = fno.natural_virtuals(d, eps, 5)
    assert np.array_equal(u[:, :5], keep @ rot) and np.array_equal(ev[:5], e) and np.array_equal(occ_new, occ)
    assert info['n_keep'] == 5


def test_kept_count_reads_the_fraction_or_threshold_of_the_cc3_section():
    occ = np.array([0.5, 0.2, 0.01, 1e-5, 1e-7])
    assert fno.kept_count(occ, Numerics(cc3={'fno_fraction': 0.55}).cc3) == 3
    assert fno.kept_count(occ, Numerics(cc3={'fno_threshold': 1e-4}).cc3) == 3
    assert fno.kept_count(occ, Numerics(cc3={'fno_threshold': 0.9}).cc3) == 1      # at least one
    assert fno.kept_count(occ, Numerics().cc3) == 5                                 # no cut: every virtual
    cut = Numerics(cc3={'fno_threshold': 1e-4}).cc3
    u, ev, occ_new, info = fno.natural_virtuals(np.diag(occ), np.arange(5.0), lambda o: fno.kept_count(o, cut))
    assert info['n_keep'] == 3


def test_keeping_every_virtual_returns_the_canonical_orbitals():
    rng = np.random.default_rng(1)
    eps = np.sort(rng.uniform(0.1, 3.0, 9))
    u, ev, _, _ = fno.natural_virtuals(_random_density(9, rng), eps, 9)
    assert np.allclose(ev, eps, atol=1e-12)
    assert np.allclose(np.abs(u), np.eye(9), atol=1e-10)


def test_an_attached_orbital_outside_the_mp2_space_is_forced_in():
    rng = np.random.default_rng(3)
    eps = np.sort(rng.uniform(0.1, 3.0, 10))
    d = np.diag(np.r_[np.ones(9), 1e-8])        # MP2 alone drops the last canonical virtual
    attached = np.zeros((10, 10))
    attached[9, 9] = 1.0
    plain = fno.natural_virtuals(d, eps, 3)[0]
    u, ev, _, info = fno.natural_virtuals(fno.combined_density(d, [attached]), eps, 3,
                                          forced=[attached])
    assert np.sum(plain[9, :3] ** 2) < 1e-12
    assert np.isclose(np.sum(u[9, :3] ** 2), 1.0, atol=1e-12)
    assert info['n_forced'] == 1 and np.isclose(info['forced_trace_kept'][0], 1.0)
    assert np.allclose(u.T @ u, np.eye(10), atol=1e-10)
    assert np.allclose(u[:, :3].T @ np.diag(eps) @ u[:, :3], np.diag(ev[:3]), atol=1e-10)


def test_two_states_on_one_orbital_force_it_once():
    eps = np.linspace(0.1, 1.0, 6)
    d = np.diag(np.linspace(1.0, 0.1, 6))
    a = np.zeros((6, 6))
    a[5, 5] = 1.0
    assert fno.natural_virtuals(d, eps, 2, forced=[a, a.copy()])[3]['n_forced'] == 1


def test_orbitals_stay_inside_their_irrep():
    rng = np.random.default_rng(4)
    irreps = np.array(['A1', 'B1', 'A1', 'B2', 'A1', 'B1', 'B2', 'A1'])
    eps = np.sort(rng.uniform(0.1, 3.0, 8))
    d = np.zeros((8, 8))
    for g in set(irreps):
        b = np.flatnonzero(irreps == g)
        d[np.ix_(b, b)] = _random_density(len(b), rng)
    st = np.zeros((8, 8))
    b = np.flatnonzero(irreps == 'B2')
    st[np.ix_(b, b)] = _random_density(len(b), rng, 1)
    u, ev, _, info = fno.natural_virtuals(fno.combined_density(d, [st]), eps, 4, forced=[st],
                                          irreps=irreps)
    for col, g in zip(u.T, info['irreps']):
        assert np.all(np.abs(col[irreps != g]) < 1e-14)
    assert 'B2' in list(info['irreps'][:4])


def test_n_keep_out_of_range_refuses():
    with pytest.raises(ValueError):
        fno.natural_virtuals(np.eye(3), np.ones(3), 0)
    with pytest.raises(ValueError):
        fno.natural_virtuals(np.eye(3), np.ones(3), 4, forced=[np.eye(3)])


def _h2o(basis):
    from pyscf import gto, scf
    mol = gto.M(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692', basis=basis, verbose=0)
    return scf.RHF(mol).run(conv_tol=1e-11)


def _space(mf, ncore, n_keep):
    """FNO space of a pyscf RHF with the lowest DF-EOM-EA-CCSD state forced in (MP2-fit DF factors)."""
    from pyscf import df, lib
    from pyscf.cc import dfccsd, eom_rccsd
    aux = df.DF(mf.mol, auxbasis=df.make_auxbasis(mf.mol, mp2fit=True)).build()
    c = mf.mo_coeff[:, ncore:]
    b = np.einsum('Qmn,mp,nq->Qpq', lib.unpack_tril(aux._cderi), c, c, optimize=True)
    eps, no = mf.mo_energy[ncore:], int(np.sum(mf.mo_occ > 0)) - ncore
    dv = fno.mp2_virtual_density(b, eps, no)
    ccsd = dfccsd.RCCSD(mf, frozen=ncore or None).run()
    _, v = ccsd.eaccsd(nroots=1)
    states = [fno.ea_state_density(*eom_rccsd.vector_to_amplitudes_ea(np.asarray(v), ccsd.nmo, ccsd.nocc))]
    return fno.natural_virtuals(fno.combined_density(dv, states), eps[no:], n_keep, forced=states)


def test_ccsd_in_the_fno_orbitals_equals_ccsd_with_the_dropped_virtuals_frozen():
    """Truncated (rectangular) orbitals in pyscf equal the full rotated set with the dropped virtuals frozen, and
    keeping every virtual gives the canonical CCSD energy."""
    from pyscf import cc
    mf = _h2o('cc-pvdz')
    nocc, ncore = 5, 1
    nv = mf.mo_coeff.shape[1] - nocc
    for n_keep in (nv, 9):
        u, ev, _, _ = _space(mf, ncore, n_keep)
        c = np.hstack([mf.mo_coeff[:, :nocc], mf.mo_coeff[:, nocc:] @ u])
        e = np.r_[mf.mo_energy[:nocc], ev]
        full = cc.RCCSD(mf, frozen=list(range(ncore)) + list(range(nocc + n_keep, nocc + nv)), mo_coeff=c)
        full.mo_energy = e
        e_frozen = full.run(conv_tol=1e-10).e_corr
        mf2 = mf.copy()
        mf2.mo_coeff, mf2.mo_energy, mf2.mo_occ = c[:, :nocc + n_keep], e[:nocc + n_keep], mf.mo_occ[:nocc + n_keep]
        e_rect = cc.RCCSD(mf2, frozen=ncore).run(conv_tol=1e-10).e_corr
        assert abs(e_rect - e_frozen) < 1e-9
        if n_keep == nv:
            assert abs(e_rect - cc.RCCSD(mf, frozen=ncore).run(conv_tol=1e-10).e_corr) < 1e-9


def test_state_specific_fno_keeps_the_attached_orbital_of_water_in_aug_cc_pvdz():
    """The lowest EA-EOM-CCSD state of water in aug-cc-pVDZ attaches to a diffuse orbital; with 6 of 36 virtuals
    the forced space holds most of its density."""
    u, ev, _, info = _space(_h2o('aug-cc-pvdz'), 1, 6)
    assert info['n_forced'] == 1 and info['forced_trace_kept'][0] > 0.9
