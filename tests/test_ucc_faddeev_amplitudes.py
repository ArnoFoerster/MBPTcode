"""Common ground-state amplitudes of the Faddeev-ADC(3) pair channels (SingleReference/ADC/pair_channel_amplitudes.py,
SingleReference/CC/ucc/ground_doubles.py): the Bogoliubov map keeps the channel metric positive for any generator,
the restricted channels are the spin-orbital ones in the spin-adapted basis, and the closed-shell UCC doubles are the
alpha-beta block of the spin-orbital ones (two commutators, water/STO-3G, close to MP2)."""
import numpy as np
import pytest
from pyscf import gto, mp, scf

from src.CodeGeneration.ucc.generate import GenerateUCC
from src.SingleReference.ADC.pair_channel_amplitudes import (bogoliubov_map, metric_floor,
                                                             restricted_channel_amplitudes,
                                                             spin_orbital_channel_amplitudes)
from src.SingleReference.CC.ucc.cache import UCCSpec
from src.SingleReference.CC.ucc.ground_doubles import ucc_doubles

H2O = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'


def _closed_shell_t2(no, nv, scale, seed):
    """Random alpha-beta doubles with the closed-shell pair symmetry t_ij^ab = t_ji^ba."""
    t = np.random.default_rng(seed).normal(size=(no, no, nv, nv)) * scale
    return 0.5 * (t + t.transpose(1, 0, 3, 2))


def _spin_orbital_t(t2):
    """Antisymmetric spin-orbital doubles of a closed shell; orbitals ordered occ alpha, occ beta, vir alpha, vir beta."""
    no, _, nv, _ = t2.shape
    aa = t2 - t2.transpose(0, 1, 3, 2)
    t = np.zeros((2 * no,) * 2 + (2 * nv,) * 2)
    A, B = slice(0, no), slice(no, 2 * no)
    a, b = slice(0, nv), slice(nv, 2 * nv)
    t[A, A, a, a] = t[B, B, b, b] = aa
    t[A, B, a, b] = t2
    t[B, A, b, a] = t2.transpose(1, 0, 3, 2)
    t[A, B, b, a] = -t2.transpose(0, 1, 3, 2)
    t[B, A, a, b] = -t2.transpose(1, 0, 2, 3)
    return t


def test_bogoliubov_metric_positive_and_second_order():
    rng = np.random.default_rng(3)
    theta = rng.normal(size=(7, 5))
    for scale in (0.01, 1.0, 3.0):          # beyond |theta| ~ 8, 1 - tanh^2 underflows in double precision
        T = bogoliubov_map(scale * theta)
        s = np.linalg.svd(scale * theta, compute_uv=False)
        # N = 1 - T^T T = cosh^-2|theta|: positive for any size of the generator
        assert np.allclose(np.sort(np.linalg.eigvalsh(np.eye(5) - T.T @ T)), np.sort(1.0 / np.cosh(s) ** 2))
        assert metric_floor(T) > 0.0
    small = 1e-3 * theta
    # tanh x = x - x^3/3: T = theta - theta theta^T theta / 3 + O(theta^5)
    assert np.abs(bogoliubov_map(small) - small + small @ small.T @ small / 3.0).max() < 1e-11
    sym = theta[:5] + theta[:5].T
    assert np.abs(bogoliubov_map(sym) - bogoliubov_map(sym).T).max() < 1e-13


def test_restricted_channels_are_the_spin_orbital_ones():
    no, nv = 3, 4
    t2 = _closed_shell_t2(no, nv, 0.4, 11)
    t = _spin_orbital_t(t2)
    for variant in ('generator', 'bogoliubov'):
        so = spin_orbital_channel_amplitudes(t, variant)
        r = restricted_channel_amplitudes(t2, variant)
        # eh: the alpha-alpha block (spin-conserving pairs) is (singlet + triplet) / 2
        eh_aa = so['eh'].reshape(2 * no, 2 * nv, 2 * no, 2 * nv)[:no, :nv, :no, :nv].reshape(no * nv, no * nv)
        assert np.abs(eh_aa - 0.5 * (r['eh']['singlet'] + r['eh']['triplet'])).max() < 1e-13
        # pp: pairs (i alpha < j beta) -> (a alpha < b beta) are the ordered alpha-beta amplitude
        iu, ju = np.triu_indices(2 * no, k=1)
        au, bu = np.triu_indices(2 * nv, k=1)
        rows = [k for k, (i, j) in enumerate(zip(iu, ju)) if i < no <= j]
        cols = [k for k, (a, b) in enumerate(zip(au, bu)) if a < nv <= b]
        pp_ab = so['pp'][np.ix_(rows, cols)].reshape(no, no, nv, nv)
        assert np.abs(pp_ab - r['pp_ab']).max() < 1e-13
        assert np.abs(so['hh'] - so['pp'].T).max() == 0.0


def test_closed_shell_ucc_doubles_are_the_spin_orbital_alpha_beta_block():
    GenerateUCC(*[UCCSpec(rank=2, bch=2, kmax=2, spin=s) for s in ('restricted', 'so')], log=None)
    mf = scf.RHF(gto.M(atom=H2O, basis='sto-3g', verbose=0))
    mf.conv_tol = 1e-12
    mf.kernel()
    no = mf.mol.nelectron // 2
    nv = mf.mo_coeff.shape[1] - no
    theta, e_r, _ = ucc_doubles(mf, bch=2)
    t2_mp2 = mp.MP2(mf).run().t2
    assert np.sum(theta * t2_mp2) / np.linalg.norm(theta) / np.linalg.norm(t2_mp2) > 0.99
    t, e_so, _ = ucc_doubles(mf, bch=2, spin='so')
    assert abs(e_r - e_so) < 1e-8
    assert np.abs(t[:no, no:, :nv, nv:] - theta).max() < 1e-6
    with pytest.raises(ValueError, match='spin'):
        ucc_doubles(mf, spin='unrestricted')
    with pytest.raises(ValueError, match='density-fitted'):
        ucc_doubles(scf.RHF(mf.mol).density_fit())
