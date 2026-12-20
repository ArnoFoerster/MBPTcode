"""Multilevel CC3 (mlcc.multilevel: CC3 triples in a triples space, CCSD doubles in a CCSD space, CC2 doubles outside,
singles everywhere): every orbital in both spaces gives CC3, empty spaces give CC2 (also in randomly rotated orbitals,
where the Fock matrix couples the groups); the reduced-cost driver (triples kernels on the triples space, CCSD rows on
the CCSD block, CC2 rows from restricted term lists) equals the masked full-size equations (MaskedMultilevel below:
full-size kernels with the orbital energies outside the triples space pushed to +-1e12, rows from the full term lists)
for partial spaces, singlets and triplets; the rows are the derivative of the residual; the triples kernels on a
space equal the full ones with shifted orbital energies; the automatic spaces keep the requested fraction of the
natural-orbital trace; the driver gives the same results on 1 and 3 simulated ranks; excitation_energies('mlcc3')
with every orbital in both spaces gives the CC3 increments and resumes from its checkpoint stages.
"""
import numpy as np
import pytest
from pyscf import gto, lib, scf

from src.Base.numerics.constants import EE_CC3_ORACLE_GATE_TOL
from src.Base.numerics.numerics import Numerics
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.SingleReference.CC.mlcc import multilevel as ml
from src.SingleReference.CC.cc3.triples import TriplesPass
from src.SingleReference.CC.dfbase.hamiltonian import DFHamiltonian, differentiated, fock
from src.SingleReference.CC.cc2.model import CC2
from src.SingleReference.CC.ccsd.model import CCSD
from src.SingleReference.CC.cc3.space import EESpace
from src.SingleReference.CC.ccsd.model import TERMS
from src.SingleReference.CC.drivers.ee import excitation_energies

WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'
TIGHT = Numerics().derive('reference ground states converged to 1e-10 Ha',
                          cc3={'ground_conv_tol': 1e-10})
# test_ee_cc3_df.REFERENCE (stored-triples code): the two lowest CC2 and CC3 roots of each spin
REFERENCE = {'singlet': {'cc2': [0.3076412936173391, 0.39223931605865847],
                         'cc3': [0.3114848381277762, 0.3939932666661119]},
             'triplet': {'cc2': [0.2793287197024731, 0.3603857118424246],
                         'cc3': [0.28460927818949533, 0.36615194082039193]}}
# orbital energies outside the triples space in the masked reference: triples with such an index fall like 1/shift
SHIFT = 1e12
# the reduced-cost driver against the masked reference (Ha)
MASKED_TOL = 1e-10


@pytest.fixture(scope='module')
def system():
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='weigend')
    mf.conv_tol = 1e-12
    mf.run()
    c, no = mf.mo_coeff, mol.nelectron // 2
    b = np.einsum('Qmn,mp,nq->Qpq', lib.unpack_tril(mf.with_df._cderi), c, c, optimize=True)
    return dict(h1=c.T @ mf.get_hcore() @ c, b=b, no=no, eps=mf.mo_energy)


@pytest.fixture(scope='module')
def cc2(system):
    """CC2 ground state (t2) and the two lowest CC2 roots of each spin."""
    out = {}
    for spin in ('singlet', 'triplet'):
        d = EESpace(system['h1'], system['b'], system['eps'], system['no'], spin, numerics=TIGHT)
        CC2(d).ground()
        out[spin] = [(r['omega'], r['r1'], r['r2']) for r in CC2(d).roots(2)]
        out['t1'], out['t2'] = d.t1, d.t2ab
    return out


class MaskedMultilevel(EESpace):
    """The multilevel equations on full-size arrays (the equations prototype): the triples kernels on every orbital
    with the orbital energies outside the triples space at -+SHIFT, the CCSD and CC2 rows from the full term lists
    and masks (the CC2 rows from the CCSD lists by their order in T2: c0 + c1 = rows(0) + (rows(T) - rows(-T)) / 2)."""

    def __init__(self, h1, b, eps, no, spin, ccsd, t3, numerics=None):
        super().__init__(h1, b, eps, no, spin, numerics=numerics)
        (oa, va), (ot, vt) = ccsd, t3
        nv = self.nv
        o, v = np.arange(no), np.arange(nv)
        self.mask_a = ((v < va)[:, None, None, None] & (v < va)[None, :, None, None] & (o < oa)[None, None, :, None]
                       & (o < oa)[None, None, None, :]).astype(float)
        self.mask_s = 1.0 - self.mask_a
        self.e3 = np.concatenate([np.where(o < ot, self.eps[:no], -SHIFT), np.where(v < vt, self.eps[no:], SHIFT)])
        f = fock(h1, [(b, b)], no)
        zero = np.zeros((1,) + f.shape)
        self.h_fock = DFHamiltonian({'aa': f, 'bb': f}, {s: [(zero, zero)] for s in ('aaaa', 'abab', 'bbbb')}, no)

    def _triples_kernel(self):
        return TriplesPass(self.no, self.nv, self.e3, block=self.occ_block)

    def triples_row_mask(self, y2):
        return [None if x is None else self.mask_a * x for x in y2]

    def ground_residual(self):
        ta = self.mask_a * self.t2ab
        r1 = self.evaluate(TERMS['GS'][(1, 'aa')], self.hd, self.t2)
        ccsd = self.evaluate(TERMS['GS'][(2, 'abab')], self.hd, self.t2)
        g = {lam: self.evaluate(TERMS['GS'][(2, 'abab')], self.hd, self.t2_blocks(lam * ta)) for lam in (0.0, 1.0, -1.0)}
        cc2 = g[0.0] + 0.5 * (g[1.0] - g[-1.0]) + self.evaluate(TERMS['GS'][(2, 'abab')], self.h_fock,
                                                             self.t2_blocks(self.t2ab - ta))
        img = self.triples_pass(t3=(self.hd, self.t2_operand(), [('B1', self.hd, 'res'), ('B2', self.hd, 'res')]))
        r2 = self.mask_a * (ccsd + img['res']['abab']) + self.mask_s * cc2
        return r1 + img['res']['aa'], 0.5 * (r2 + r2.transpose(1, 0, 3, 2))

    def _rows2(self, ham, t2ab, r1, r2, s):
        v = dict(self.t2_blocks(t2ab), **self.right_vectors(r1, r2, s))
        spins = ('abab',) if s > 0 else ('aaaa', 'abab')
        out = {s: sum(self.evaluate(TERMS['R'][(2, n, s)], ham, v) for n in (1, 2)) for s in spins}
        return [out.get('aaaa'), out['abab']]

    def sd_rows(self, r1, r2, s=None):
        s = self.s if s is None else s
        v = dict(self.t2, **self.right_vectors(r1, r2, s))
        y1 = sum(self.evaluate(TERMS['R'][k], self.hd, v) for k in [(1, 1, 'aa'), (1, 2, 'aa')])
        full = self._rows2(self.hd, self.t2ab, r1, r2, s)
        ta = self.mask_a * self.t2ab
        zero1, zero2 = np.zeros_like(r1), [np.zeros_like(x) for x in r2]
        p, m, z = (self._rows2(self.hd, lam * ta, r1, zero2, s) for lam in (1.0, -1.0, 0.0))
        r2a = [self.mask_a * x for x in r2]
        a2 = self._rows2(self.hd, 0.0 * ta, zero1, r2a, s)
        f2 = self._rows2(self.h_fock, 0.0 * ta, zero1, [x - y for x, y in zip(r2, r2a)], s)
        y2 = [None if full[n] is None else
              self.mask_a * full[n] + self.mask_s * (z[n] + 0.5 * (p[n] - m[n]) + a2[n] + f2[n]) for n in range(2)]
        return y1, y2

    def right_sd(self, r1, r2):
        y1, y2 = self.sd_rows(r1, r2)
        if y2[0] is None:
            y2[0] = y2[1] - y2[1].transpose(1, 0, 2, 3)
        return y1, y2


def _rotation(no, nv, seed):
    rng = np.random.default_rng(seed)
    u = np.zeros((no + nv,) * 2)
    u[:no, :no] = np.linalg.qr(rng.standard_normal((no, no)))[0]
    u[no:, no:] = np.linalg.qr(rng.standard_normal((nv, nv)))[0]
    return u


def _rotated_system(system, u):
    h1, b = ml.rotated(system['h1'], system['b'], u)
    return h1, b, np.diag(u.T @ np.diag(system['eps']) @ u)


def _solve(x, cc2, u, spin, roots=1):
    """Multilevel ground state from the rotated CC2 amplitudes and the lowest roots from the rotated CC2 states."""
    no = x.no
    t1, (t2,) = ml.rotate_state(u, no, cc2['t1'], [cc2['t2']])
    x.set_amplitudes(t1, t2, True, 'mlcc3')
    energy = ml.MLCC3(x).ground()
    starts = [(w,) + ml.rotate_state(u, no, r1, r2) for w, r1, r2 in cc2[spin][:roots]]
    return energy, [r['omega'] for r in ml.MLCC3(x).roots(starts)]


@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
@pytest.mark.parametrize('case', ['all-in', 'empty', 'empty-rotated'])
def test_limits_are_cc3_and_cc2(system, cc2, spin, case):
    no, nv = system['no'], len(system['eps']) - system['no']
    u = _rotation(no, nv, 5) if case == 'empty-rotated' else np.eye(no + nv)
    space = (no, nv) if case == 'all-in' else (0, 0)
    x = ml.MultilevelSpace(*_rotated_system(system, u), no, spin, space, space, numerics=TIGHT)
    _, roots = _solve(x, cc2, u, spin, roots=2)
    assert np.max(np.abs(np.array(roots) - REFERENCE[spin]['cc3' if case == 'all-in' else 'cc2'])) \
        < EE_CC3_ORACLE_GATE_TOL


@pytest.fixture(scope='module')
def spaces(system, cc2):
    """Automatic spaces of partial size (CC2 natural orbitals, both spins' states): CCSD 4/6 of 5/8, triples 4/3."""
    states = [(r1, r2) for spin in ('singlet', 'triplet') for _, r1, r2 in cc2[spin]]
    u, er, info = ml.multilevel_spaces(system['eps'], system['no'], cc2['t2'], states, 2e-2, 1e-1)
    assert (info['ccsd_occ'], info['ccsd_vir'], info['t3_occ'], info['t3_vir']) == (4, 6, 4, 3)
    h1, b = ml.rotated(system['h1'], system['b'], u)
    return dict(u=u, h1=h1, b=b, eps=er, ccsd=(info['ccsd_occ'], info['ccsd_vir']),
                t3=(info['t3_occ'], info['t3_vir']))


@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
def test_reduced_cost_equals_the_masked_equations(system, cc2, spaces, spin):
    """Partial CCSD and triples spaces in the CC2 natural orbitals: the ground-state energy and the lowest root of
    the reduced-cost driver equal those of the full-size masked equations to MASKED_TOL."""
    args = (spaces['h1'], spaces['b'], spaces['eps'], system['no'], spin, spaces['ccsd'], spaces['t3'])
    reduced = _solve(ml.MultilevelSpace(*args, numerics=TIGHT), cc2, spaces['u'], spin)
    masked = _solve(MaskedMultilevel(*args, numerics=TIGHT), cc2, spaces['u'], spin)
    assert abs(reduced[0] - masked[0]) < MASKED_TOL
    assert abs(reduced[1][0] - masked[1][0]) < MASKED_TOL
    # a partial space moves the root off CC2 and off CC3
    assert min(abs(reduced[1][0] - REFERENCE[spin][k][0]) for k in ('cc2', 'cc3')) > 1e-5


@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
def test_rows_and_residual_equal_the_masked_ones(system, spaces, spin):
    """At random amplitudes and vectors: the reduced-cost residual, rows and exact product equal the masked ones."""
    no = system['no']
    args = (spaces['h1'], spaces['b'], spaces['eps'], no, spin, spaces['ccsd'], spaces['t3'])
    x, y = ml.MultilevelSpace(*args, numerics=TIGHT), MaskedMultilevel(*args, numerics=TIGHT)
    rng = np.random.default_rng(11)
    t1, t2 = 0.02 * rng.standard_normal(x.d1.shape), 0.02 * rng.standard_normal(x.d2.shape)
    t2 = 0.5 * (t2 + t2.transpose(1, 0, 3, 2))
    r1 = rng.standard_normal(x.d1.shape)
    r2 = x.unpack(x.pack(r1, [rng.standard_normal(x.d2.shape)] * 2))[1]
    out = []
    for d in (x, y):
        d.set_amplitudes(t1, t2, True, 'mlcc3')
        g1, g2 = d.ground_residual()
        p1, p2 = ml.MLCC3(d).product(r1, r2, 0.4)
        out.append(np.concatenate([g1.ravel(), g2.ravel(), d.pack(p1, p2)]))
    assert np.max(np.abs(out[0] - out[1])) < 1e-9 * np.max(np.abs(out[1]))


def test_rows_are_the_derivative_of_the_residual(system, spaces):
    """A x = (Omega(t + h x) - Omega(t - h x)) / 2h at amplitudes near the multilevel solution for partial spaces
    (Omega is a polynomial in T2 and the triples part is not in the rows: no triples space here)."""
    no = system['no']
    x = ml.MultilevelSpace(spaces['h1'], spaces['b'], spaces['eps'], no, 'singlet', spaces['ccsd'], (0, 0),
                         numerics=TIGHT)
    rng = np.random.default_rng(3)
    t1, t2 = 0.02 * rng.standard_normal(x.d1.shape), 0.02 * rng.standard_normal(x.d2.shape)
    t2 = 0.5 * (t2 + t2.transpose(1, 0, 3, 2))
    dt1, dt2 = rng.standard_normal(t1.shape), rng.standard_normal(t2.shape)
    dt2 = 0.5 * (dt2 + dt2.transpose(1, 0, 3, 2))

    def omega(sign):
        x.set_amplitudes(t1 + sign * 1e-4 * dt1, t2 + sign * 1e-4 * dt2, True, 'mlcc3')
        return x.ground_residual()
    (p1, p2), (m1, m2) = omega(1.0), omega(-1.0)
    x.set_amplitudes(t1, t2, True, 'mlcc3')
    y1, y2 = x.sd_rows(dt1, [dt2 - dt2.transpose(1, 0, 2, 3), dt2])
    y2 = 0.5 * (y2[1] + y2[1].transpose(1, 0, 3, 2))
    f1, f2 = (p1 - m1) / 2e-4, (p2 - m2) / 2e-4
    assert np.max(np.abs(f1 - y1)) < 1e-6 * np.max(np.abs(y1))
    assert np.max(np.abs(f2 - y2)) < 1e-6 * np.max(np.abs(y2))


@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
def test_triples_kernels_on_a_space_equal_shifted_full_kernels(system, cc2, spin):
    """TriplesPass(space=(ot, vt)) (T3 images of the ground state and under [H^, R1], the fold with two Taylor
    orders) equals the full-space pass with the orbital energies outside the space at -+SHIFT; the space of every
    orbital gives the full pass's bits."""
    no, eps = system['no'], system['eps']
    nv = len(eps) - no
    d = EESpace(system['h1'], system['b'], eps, no, spin)
    rng = np.random.default_rng(2)
    d.set_amplitudes(0.02 * rng.standard_normal(d.d1.shape), cc2['t2'], True, 'x')
    r1 = rng.standard_normal(d.d1.shape)
    r2 = d.unpack(d.pack(r1, [rng.standard_normal(d.d2.shape)] * 2))[1]
    hr, t2 = differentiated(d.h1, d.b, d.t1, r1, d.s), d.t2_operand()

    def run(e3, space):
        img = TriplesPass(no, nv, e3, block=2, space=space).run(
            t3=(d.hd, t2, [('B2', hr, 't3')]),
            fold=([(d.hd, d.right_vectors(None, r2)), (hr, t2)], 0.4, d.s, [('B1', d.hd, 'fold'), ('B2', d.hd, 'fold')], 2))
        return np.concatenate([img['t3'][k].ravel() for k in ('aaaa', 'abab')]
                              + [f[k].ravel() for f in img['fold'] for k in ('aa', 'aaaa', 'abab')])
    full = run(eps, None)
    assert np.array_equal(run(eps, (no, nv)), full)
    for ot, vt in ((3, 5), (no, 4), (2, nv), (0, 3)):
        e3 = np.concatenate([np.where(np.arange(no) < ot, eps[:no], -SHIFT),
                             np.where(np.arange(nv) < vt, eps[no:], SHIFT)])
        assert np.max(np.abs(run(eps, (ot, vt)) - run(e3, None))) < 1e-9 * np.max(np.abs(full))


def test_automatic_spaces_keep_the_trace_fraction(system, cc2):
    states = [(r1, r2) for spin in ('singlet', 'triplet') for _, r1, r2 in cc2[spin]]
    u, er, info = ml.multilevel_spaces(system['eps'], system['no'], cc2['t2'], states, 1e-2, 1e-1)
    assert np.allclose(u.T @ u, np.eye(len(u)), atol=1e-12)
    assert info['t3_occ'] == info['ccsd_occ'] and info['t3_vir'] <= info['ccsd_vir'] < info['n_vir']
    do, dv = ml.amplitude_densities(cc2['t2'], states)
    w = np.sort(np.linalg.eigvalsh(dv))[::-1]
    n = ml.kept_count(w, 1e-2)
    assert n == info['ccsd_vir'] and w[:n].sum() >= 0.99 * w.sum() > w[:n - 1].sum()
    # the Fock matrix is diagonal on each group of each block (triples, CCSD only, CC2 only)
    f = u.T @ np.diag(system['eps']) @ u
    no, nv = system['no'], len(system['eps']) - system['no']
    for lo, hi in ((0, info['ccsd_occ']), (info['ccsd_occ'], no), (no, no + info['t3_vir']),
                   (no + info['t3_vir'], no + info['ccsd_vir']), (no + info['ccsd_vir'], no + nv)):
        g = f[lo:hi, lo:hi]
        assert np.max(np.abs(g - np.diag(np.diag(g))), initial=0.0) < 1e-12
    assert np.allclose(np.diag(f), er, atol=1e-12)


def test_driver_is_the_same_on_ranks(system, cc2, spaces):
    """Ground state and lowest triplet root on 1 and 3 simulated ranks (the triples spread over the ranks, the rest
    replicated in lockstep): the same to 1e-12 Ha."""
    no = system['no']

    def rank(comm):
        x = ml.MultilevelSpace(spaces['h1'], spaces['b'], spaces['eps'], no, 'triplet', spaces['ccsd'], spaces['t3'],
                             numerics=TIGHT.derive('one occupied index per triples block', cc3={'occ_block': 1}))
        energy, roots = _solve(x, cc2, spaces['u'], 'triplet')
        return energy, roots[0]
    serial = run_simulated(rank, 1)[0]
    for got in run_simulated(rank, 3):
        assert abs(got[0] - serial[0]) < 1e-12 and abs(got[1] - serial[1]) < 1e-12


def test_excitation_energies_every_orbital_is_cc3_and_resumes(system, tmp_path, monkeypatch):
    """excitation_energies('mlcc3') with both cuts None (every orbital in both spaces, rotated to natural orbitals)
    gives the CC3 increments of both spins to 1e-9 Ha, records the spaces, and a rerun on its checkpoint reads every
    multilevel stage back (no ground-state or root solve) with the same numbers."""
    args = (system['b'], system['eps'], system['no'], ['singlet', 'triplet'], 1)
    every = TIGHT.derive('every orbital in both multilevel spaces', cc3={'mlcc3_cut_ccsd': None, 'mlcc3_cut_t3': None})
    rows = excitation_energies(*args, ('cc3', 'mlcc3'), numerics=every, checkpoint=str(tmp_path))
    for spin in ('singlet', 'triplet'):
        row = rows[spin][0]
        assert abs(row['mlcc3_omega'] - row['cc3_omega']) < 1e-9
        assert (row['mlcc3_ccsd_occ'], row['mlcc3_ccsd_vir'], row['mlcc3_t3_occ'], row['mlcc3_t3_vir']) == (5, 8, 5, 8)
    for stage in ('mlcc3_t3_density_0', 'mlcc3_spaces', 'mlcc3_ground', 'mlcc3_singlet', 'mlcc3_triplet'):
        assert (tmp_path / f'{stage}.pkl').exists()

    def refuse(*a, **k):
        raise AssertionError('a multilevel stage was solved again on resume')
    monkeypatch.setattr(ml.MLCC3, 'ground', refuse)
    monkeypatch.setattr(ml.MLCC3, 'roots', refuse)
    monkeypatch.setattr(ml, 'multilevel_spaces', refuse)
    again = excitation_energies(*args, ('mlcc3',), numerics=every, checkpoint=str(tmp_path))
    for spin in ('singlet', 'triplet'):
        assert again[spin][0]['mlcc3_omega'] == rows[spin][0]['mlcc3_omega']


def test_given_triples_density_picks_the_same_space(system):
    """A triples density handed in (the canonical virtuals, as the runner reads it from a t_cc2 run) gives the
    spaces and frequencies of the density the run computes itself."""
    args = (system['b'], system['eps'], system['no'], ['singlet', 'triplet'], 1)
    num = TIGHT.derive('partial multilevel spaces', cc3={'mlcc3_cut_ccsd': 2e-2, 'mlcc3_cut_t3': 1e-1})
    rows = excitation_energies(*args, ('t_cc2', 'mlcc3'), numerics=num, triples_densities=True)
    dens = rows['singlet'][0]['corrected_triples_densities']
    given = dict(density=ml.triples_virtual_density([dens['ground'], dens['right'], dens['left']]), basis=None,
                 gauge='ao')
    again = excitation_energies(*args, ('mlcc3',), numerics=num, triples_density=given)
    assert again['singlet'][0]['mlcc3_t3_density'] == 'given' and rows['singlet'][0]['mlcc3_t3_density'] == 'computed'
    for spin in ('singlet', 'triplet'):
        a, b = rows[spin][0], again[spin][0]
        assert a['mlcc3_t3_vir'] == b['mlcc3_t3_vir'] < a['mlcc3_ccsd_vir']
        assert abs(a['mlcc3_omega'] - b['mlcc3_omega']) < 1e-10


def test_a_density_in_an_unchecked_gauge_is_not_used():
    """usable_density: a density of another run's canonical orbitals is taken only when both runs' frozen natural
    virtuals agree (the same gauge); a sign flip of one canonical virtual, or no FNO basis to compare, falls back to
    computing it; a density mapped through the AO coefficients is always taken."""
    rng = np.random.default_rng(4)
    u = np.linalg.qr(rng.standard_normal((6, 6)))[0][:, :4]
    dens = rng.standard_normal((4, 4))
    dens = dens @ dens.T
    flip = np.diag([1.0, -1.0, 1, 1, 1, 1]) @ u
    assert ml.usable_density(dict(density=dens, basis=u, gauge='assumed'), u)[1] == 'given'
    assert ml.usable_density(dict(density=dens, basis=flip, gauge='assumed'), u)[0] is None
    assert ml.usable_density(dict(density=dens, basis=u, gauge='assumed'), None)[0] is None
    got, source = ml.usable_density(dict(density=dens, basis=flip, gauge='ao'), u)
    assert source == 'given' and np.allclose(got, u.T @ flip @ dens @ flip.T @ u)


def test_runner_reads_the_densities_of_a_t_cc2_run(tmp_path):
    """run_cc2_triples.py: a t_cc2 run with --triples-densities (frozen natural virtuals) writes the densities with
    its AO coefficients; an mlcc3 run reading them (--t3-densities) maps them to its own orbitals and gives the
    frequencies of an mlcc3 run that computes them, and records the cuts, the spaces and the density's source."""
    import json
    import os
    import subprocess
    import sys
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    xyz = tmp_path / 'water.xyz'
    xyz.write_text('3\n\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n')
    common = ['--xyz', str(xyz), '--basis', '6-31g', '--nroots', '1', '--fno-fraction', '0.9']

    def run(name, *extra):
        out = tmp_path / f'{name}.json'
        subprocess.run([sys.executable, os.path.join(root, 'tools', 'ee_cc3', 'run_cc2_triples.py'), *common,
                        '--out', str(out), *extra], check=True, capture_output=True, cwd=str(tmp_path))
        return json.load(open(out))
    scan = run('scan', '--method', 't_cc2', '--triples-densities')
    npz = tmp_path / 'scan.json.triples_densities.npz'
    assert npz.exists() and 'mo_vir' in np.load(npz).files
    cuts = ['--method', 'mlcc3', '--cut-ccsd', '2e-2', '--cut-t3', '1e-1']
    read = run('read', *cuts, '--t3-densities', str(npz))
    own = run('own', *cuts)
    assert read['mlcc3']['t3_density_gauge'] == 'ao' and own['mlcc3']['t3_densities'] is None
    assert read['states']['singlet'][0]['mlcc3_t3_density'] == 'given'
    assert own['states']['singlet'][0]['mlcc3_t3_density'] == 'computed'
    for spin in ('singlet', 'triplet'):
        a, b = read['states'][spin][0], own['states'][spin][0]
        assert a['mlcc3_t3_vir'] == b['mlcc3_t3_vir'] and a['mlcc3_cut_t3'] == 0.1
        assert abs(a['mlcc3_omega'] - b['mlcc3_omega']) < 1e-8
    assert 'mlcc3_omega' in read['gap_s1_t1_eV'] and scan['states']['singlet'][0]['corrected_omega'] > 0



def test_mlcc3_runner_reads_an_ints_file(tmp_path):
    """run_cc2_triples.py --method mlcc3 with an existing --ints file (no SCF in the run, so no AO coefficients; the
    H100 gate 30206985 stopped here) gives the frequencies of the run that wrote the file."""
    import json
    import os
    import subprocess
    import sys
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    xyz = tmp_path / 'water.xyz'
    xyz.write_text('3\n\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n')
    common = ['--xyz', str(xyz), '--basis', '6-31g', '--nroots', '1', '--fno-fraction', '0.9', '--method', 'mlcc3',
              '--cut-ccsd', '2e-2', '--cut-t3', '1e-1', '--ints', str(tmp_path / 'ints.npz')]

    def run(name):
        out = tmp_path / f'{name}.json'
        subprocess.run([sys.executable, os.path.join(root, 'tools', 'ee_cc3', 'run_cc2_triples.py'), *common,
                        '--out', str(out)], check=True, capture_output=True, cwd=str(tmp_path))
        return json.load(open(out))
    wrote = run('wrote')
    assert (tmp_path / 'ints.npz').exists()
    read = run('read')
    for spin in ('singlet', 'triplet'):
        assert abs(read['states'][spin][0]['mlcc3_omega'] - wrote['states'][spin][0]['mlcc3_omega']) < 1e-10

@pytest.mark.parametrize('space', ['mlcc3_ccsd', 'mlcc3_t3'])
def test_resume_refuses_moved_multilevel_orbitals(system, tmp_path, space):
    """The checkpoint keeps the gauge of the CCSD and of the triples space (Checkpoint.gauge on the rotated factors
    of each space's orbitals) before their stages: a resume whose orbitals of either space differ in sign (here the
    stored image of one orbital flipped) is refused, and with the image intact it reads the stages back."""
    args = (system['b'], system['eps'], system['no'], ['singlet', 'triplet'], 1)
    num = TIGHT.derive('partial multilevel spaces', cc3={'mlcc3_cut_ccsd': 2e-2, 'mlcc3_cut_t3': 1e-1})
    rows = excitation_energies(*args, ('mlcc3',), numerics=num, checkpoint=str(tmp_path))
    f = tmp_path / f'gauge_{space}.npy'
    kept = np.load(f)
    again = excitation_energies(*args, ('mlcc3',), numerics=num, checkpoint=str(tmp_path))
    assert again['singlet'][0]['mlcc3_omega'] == rows['singlet'][0]['mlcc3_omega']
    flipped = kept.copy()
    flipped[0, 1:] *= -1.0
    flipped[1:, 0] *= -1.0
    np.save(f, flipped)
    with pytest.raises(ValueError, match=f'the {space} orbitals differ in sign or rotation'):
        excitation_energies(*args, ('mlcc3',), numerics=num, checkpoint=str(tmp_path))


def test_diis_directory_order(monkeypatch, tmp_path):
    """The spilled DIIS history goes to the cc3 section's diis_dir, else $TMPDIR (node-local), only then PYSCF_TMPDIR
    (which a job may point at a shared file system) or pyscf's default."""
    from pyscf import lib as plib
    from src.Solvers.rows import diis_directory
    monkeypatch.setenv('TMPDIR', str(tmp_path / 'tmp'))
    monkeypatch.setenv('PYSCF_TMPDIR', str(tmp_path / 'pyscf'))
    assert diis_directory(str(tmp_path / 'given')) == str(tmp_path / 'given')
    assert diis_directory(None) == str(tmp_path / 'tmp')
    monkeypatch.delenv('TMPDIR')
    assert diis_directory(None) == str(tmp_path / 'pyscf')
    monkeypatch.delenv('PYSCF_TMPDIR')
    assert diis_directory(None) == plib.param.TMPDIR
    with pytest.raises(ValueError):
        Numerics().derive('empty', cc3={'diis_dir': ''})


def test_diis_history_goes_to_a_file_where_the_host_is_full_and_the_bits_do_not_change(system, monkeypatch, tmp_path):
    """make_diis keeps the 2 x space DIIS vectors in host memory while they fit what the job has free on the host less
    the reserve, else in a mapped file of diis_directory, logged; the CCSD ground state (amplitudes and energy) is
    bitwise the same either way."""
    from src.SingleReference.CC.ccsd import model as ccsd_model
    from src.Solvers import diis as mod, rows
    from src.Base.numerics.numerics import CC3Numerics
    num = CC3Numerics(diis_space=8)
    big = int(5.8e9 / 8)                                            # one CCSD vector at o 33, v 816

    def incore(n, size):
        return mod.make_diis(n, size).store is None
    monkeypatch.setattr(rows, 'host_free_gb', lambda: 1000.0)
    assert incore(num, big)                                         # 93 GB against 970 GB
    monkeypatch.setattr(rows, 'host_free_gb', lambda: 100.0)
    assert not incore(num, big)                                     # 93 GB against 70 GB
    assert incore(CC3Numerics(diis_space=2), big)                   # 23 GB
    monkeypatch.setattr(rows, 'host_free_gb', lambda: None)
    monkeypatch.delenv('PYSCF_MAX_MEMORY', raising=False)
    assert incore(num, big) and not incore(CC3Numerics(diis_space=15), 1000 * big)
    monkeypatch.setenv('PYSCF_MAX_MEMORY', '150000')                # 150 GB less the reserve: 120 GB
    assert incore(num, big) and not incore(num, 2 * big)
    seen, lines = [], []

    def run(free):
        monkeypatch.setattr(rows, 'host_free_gb', lambda: free)
        d = EESpace(system['h1'], system['b'], system['eps'], system['no'], 'singlet',
                    numerics=Numerics().derive('spill', cc3={'ground_conv_tol': 1e-10, 'diis_dir': str(tmp_path)}))
        d.log = lines.append
        orig = ccsd_model.make_diis

        def spy(*a, **k):
            x = orig(*a, **k)
            seen.append(x)
            return x
        monkeypatch.setattr(ccsd_model, 'make_diis', spy)
        e = CCSD(d).ground()
        monkeypatch.setattr(ccsd_model, 'make_diis', orig)
        return e, d.t1.copy(), d.t2ab.copy()

    host = run(1000.0)
    spilled = run(0.0)
    assert seen[0].store is None and isinstance(seen[1]._x.data, np.memmap)
    assert any('in a file of ' + str(tmp_path) in x for x in lines) and any('in memory' in x for x in lines)
    for a, b in zip(host, spilled):
        assert np.array_equal(a, b)


def test_ladder_without_a_pairwise_order_is_blocked_in_an_output_virtual():
    """Zac,Zbd,cdij->abij with every intermediate over the cap (the anthracene aug-cc-pVTZ case: v 816, naux 1944, the
    a b c d block alone is 4.4e11 elements): the evaluator splits the output label b, halves the block until a pairwise
    order exists, and returns the same ladder as the unblocked contraction (to rounding, GEMM shapes differ)."""
    from src.SingleReference.CC.dfbase.hamiltonian import _contract, _naive
    rng = np.random.default_rng(7)
    naux, v, o = 6, 8, 3
    z1, z2, t = rng.normal(size=(naux, v, v)), rng.normal(size=(naux, v, v)), rng.normal(size=(v, v, o, o))
    eq, ops = 'Zac,Zbd,cdij->abij', [z1, z2, t]
    want = np.einsum(eq, *ops, optimize=True)
    cap = 3000
    assert _naive(eq, ops, cap) and not _naive(eq, ops)
    got = _contract(eq, ops, cap)
    assert got.shape == want.shape and np.allclose(got, want, rtol=0, atol=1e-12 * np.abs(want).max())
    assert np.allclose(_contract(eq, ops), want, rtol=0, atol=1e-12 * np.abs(want).max())
    # a cap no block can meet is still refused, not run naively
    with pytest.raises(RuntimeError):
        _contract(eq, ops, 10)


def test_ladder_split_in_two_output_labels_when_one_row_is_still_too_large():
    """A cap under one a-row of the ladder (b c d alone over it) splits the next output label too (the anthracene case:
    one a-row a b c d is 5.4e8 > 2.7e8); the result is the unblocked ladder to rounding."""
    from src.SingleReference.CC.dfbase.hamiltonian import _contract, _naive
    rng = np.random.default_rng(3)
    z1, z2, t = rng.normal(size=(5, 8, 8)), rng.normal(size=(5, 8, 8)), rng.normal(size=(8, 8, 3, 3))
    eq, ops = 'Zac,Zbd,cdij->abij', [z1, z2, t]
    want = np.einsum(eq, *ops, optimize=True)
    cap = 300          # a b c d with one a and one b is 64; with one a and all b it is 512 > 300
    assert _naive(eq, [z1[:, :1], z2, t], cap)      # one a-row, all b: a b c d = 512 > cap, no order
    assert not _naive(eq, [z1[:, :1], z2[:, :4], t], cap)
    got = _contract(eq, ops, cap)
    assert np.allclose(got, want, rtol=0, atol=1e-12 * np.abs(want).max())


@pytest.mark.parametrize('s', [1.0, -1.0])
def test_pair_packer_gathers_and_scatters_bit_for_bit_as_the_transposed_matrix_route(s):
    """PairParityPacker reads and writes the flat (nv, nv, no, no) array directly; the symmetrized pack makes no
    symmetrized copy: the same bits as the pair-matrix route (transpose, reshape, index), on any memory layout."""
    from src.SingleReference.CC.dfbase.packing import PairParityPacker
    no, nv = 3, 5
    pk = PairParityPacker(no, nv, s)
    r = np.random.default_rng(7).standard_normal((nv, nv, no, no))
    n = nv * no
    sym = 0.5 * (r + s * r.transpose(1, 0, 3, 2))
    want = sym.transpose(0, 2, 1, 3).reshape(n, n)[pk.p, pk.q]
    for layout in (r, np.asfortranarray(r)):
        assert np.array_equal(pk.pack_symmetrized(layout), want)
        assert np.array_equal(pk.pack(np.ascontiguousarray(sym)), want)
        assert np.array_equal(pk.pack(np.asfortranarray(sym)), want)
    m = np.zeros((n, n))
    m[pk.p, pk.q] = want
    m[pk.q, pk.p] = s * want
    assert np.array_equal(pk.unpack(want), m.reshape(nv, no, nv, no).transpose(0, 2, 1, 3))


def test_contraction_path_is_searched_once_per_equation_shape_and_cap(monkeypatch):
    """The opt_einsum path of a term is a function of the equation, the operand shapes and the element cap: the search
    runs once per key and the contraction is bit for bit the one on a freshly searched path."""
    from opt_einsum import contract
    import src.SingleReference.CC.dfbase.hamiltonian as ev
    searches = []
    real = ev.contract_path
    monkeypatch.setattr(ev, 'contract_path', lambda *a, **k: searches.append(a[0]) or real(*a, **k))
    monkeypatch.setattr(ev, '_PATHS', {})
    rng = np.random.default_rng(3)
    z1, z2, t = rng.normal(size=(6, 8, 8)), rng.normal(size=(6, 8, 8)), rng.normal(size=(8, 8, 3, 3))
    eq = 'Zac,Zbd,cdij->abij'
    first = ev._contract(eq, [z1, z2, t])
    again = ev._contract(eq, [z1 * 2.0, z2, t])
    assert len(searches) == 1
    assert np.array_equal(first, contract(eq, z1, z2, t, optimize=real(eq, z1, z2, t, optimize='auto',
                                                                       memory_limit=ev.DF_CC_MEMORY_LIMIT)[0]))
    assert np.array_equal(again, 2.0 * first) or np.allclose(again, 2.0 * first, rtol=1e-13, atol=0)
    n = len(searches)
    small = [rng.normal(size=(6, 7, 7)), rng.normal(size=(6, 7, 7)), rng.normal(size=(7, 7, 3, 3))]
    ev._contract(eq, small)                                # another shape is another key
    assert len(searches) == n + 1
    ev._contract(eq, small)
    assert len(searches) == n + 1
    ev._contract(eq, small, 3000)                          # so is another cap
    assert len(searches) > n + 1
