"""Density-fitted closed-shell EE-CC3 (dfbase.hamiltonian, cc3.triples, drivers.ee), singlets and triplets on
H2O/6-31G with the weigend fit.

1. CC2, the triples correction on CC2 states (ground-state amplitudes CC2 + T3[CC2] and CCSD + T3[CCSD]), EOM-CCSD,
   the triples correction on the EOM-CCSD states (CCSDR(3) without its ground-state feedback) and full CC3 roots =
   REFERENCE, recorded with a stored-triples implementation (explicit triples vectors, generated CC3 Jacobian whose
   singles and doubles rows at CCSD amplitudes are EOM-CCSD) on the same integrals.
1a. EOM-CCSD, CCSDR(3) (with the first-order feedback of T3 into the CCSD ground state) and CC3 through
   excitation_energies = a determinant-space oracle (tests/cc3_determinant_oracle.py: second-quantized operators,
   no coupled-cluster algebra) on H2O/STO-3G, singlet and triplet.
2. The CCSD correlation energy and the EOM-CCSD roots = pyscf's DF-CCSD and EOM-EE-CCSD on the same mean field.
3. The batches spread over 1, 2 and 3 (simulated) ranks give the same moments, bit for bit, and the same T3 image;
   the whole driver (correction and CC3) on 2 ranks = serial.
4. Frozen natural virtuals with every virtual kept = the full space; singlet aaaaaa triples = the antisymmetrized
   aabaab ones; the cc3 section of Numerics refuses inconsistent settings; a call naming no method, an unknown
   method or both CC2-state corrections is refused with the choices.
5. CC2 returns every requested root where a state-following finish slid onto S1 (HNO/cc-pVDZ).
6. A checkpointed run resumes without solving again, also on simulated ranks, and refuses another run's directory
   and orbitals of other signs or rotations (in the full space and in the frozen natural virtuals); the runner's
   --ints file round-trips and refuses another setting.
7. tools/ee_cc3/run_cc2_triples.ri_factors gives the same factors when PySCF keeps the AO factors in a file (its
   max_memory below their size) as in memory.
8. The ground-state correlation energies the driver returns are its solves' (CC2, CCSD, CC3), FNO-incremented like
   the frequencies, kept by the checkpoint (or evaluated from a checkpoint's amplitudes that has none); the
   runner's vertical-energy records carry them with the frequencies per state, and its geometry hash is pinned.
"""
import importlib.util
import os
import re

import numpy as np
import pytest
from pyscf import cc, df, gto, lib, scf
from pyscf.cc import eom_rccsd

from src.Base.numerics.constants import EE_CC3_DEGENERACY_HA, EE_CC3_ORACLE_GATE_TOL, EE_CC3_RES_TOL
from src.Base.numerics.numerics import CC3Numerics, Numerics
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.SingleReference.CC.cc3.triples import TriplesCorrection, antisymmetrized
from tests.cc3_reference_triples import TriplesKernel
from src.SingleReference.CC.dfbase.hamiltonian import differentiated, dressed
from src.SingleReference.CC.cc3 import corrections as triples_correction
from src.SingleReference.CC.cc2.model import CC2
from src.SingleReference.CC.cc3.model import CC3
from src.SingleReference.CC.ccsd.model import CCSD
from src.SingleReference.CC.cc3.space import EESpace
from src.SingleReference.CC.dfbase.space import EECC3NotConverged, core_hamiltonian
from src.SingleReference.CC.drivers.ee import METHODS, excitation_energies
from tests import cc3_single_model as single_model
from tests.cc3_single_model import triples_corrected_cc2

WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'
SPINS = ['singlet', 'triplet']
# ground states converged as tightly as the reference's (Ha)
TIGHT = Numerics().derive('reference ground states converged to 1e-10 Ha, small blocks',
                          cc3={'ground_conv_tol': 1e-10, 'vir_block': 3, 'occ_block': 2})
BLOCKED = Numerics().derive('small blocks', cc3={'vir_block': 3, 'occ_block': 2})

# Two lowest roots (Ha) of each spin from the stored-triples reference: CC2; the triples correction on the CC2 state
# at CC2 + T3[CC2] and at CCSD + T3[CCSD] amplitudes; EOM-CCSD; the triples correction on the EOM-CCSD state at
# CCSD + T3[CCSD] (w self-consistent; 'eom_ccsd_corrected': CCSDR(3) without the ground-state T3 feedback); CC3.
REFERENCE = {
    'singlet': {'cc2': [0.3076412936173391, 0.39223931605865847],
                'cc2_corrected_cc2': [0.3136283539461005, 0.39645862400728926],
                'cc2_corrected_ccsd': [0.31512083445876227, 0.39774417148018754],
                'eom_ccsd': [0.3081715389064073, 0.3918368945971705],
                'eom_ccsd_corrected': [0.3109594742380943, 0.39348414501706513],
                'cc3': [0.3114848381277762, 0.3939932666661119]},
    'triplet': {'cc2': [0.2793287197024731, 0.3603857118424246],
                'cc2_corrected_cc2': [0.28543879652658644, 0.36559233144354514],
                'cc2_corrected_ccsd': [0.28695586064908973, 0.36785529043050585],
                'eom_ccsd': [0.2811369063248614, 0.3630741405728793],
                'eom_ccsd_corrected': [0.28406030048496617, 0.36547559332063584],
                'cc3': [0.28460927818949533, 0.36615194082039193]},
}


@pytest.fixture(scope='module')
def system():
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='weigend')
    mf.conv_tol = 1e-12
    mf.run()
    c, no = mf.mo_coeff, mol.nelectron // 2
    b = np.einsum('Qmn,mp,nq->Qpq', lib.unpack_tril(mf.with_df._cderi), c, c, optimize=True)
    h1 = c.T @ mf.get_hcore() @ c
    return dict(h1=h1, b=b, no=no, eps=mf.mo_energy, mf=mf)


def _close(a, b):
    return np.max(np.abs(np.asarray(a) - np.asarray(b))) < EE_CC3_ORACLE_GATE_TOL


def _driver(system, spin):
    return EESpace(system['h1'], system['b'], system['eps'], system['no'], spin, numerics=TIGHT)


@pytest.mark.parametrize('spin', SPINS)
def test_df_cc2_roots_match_reference(system, spin):
    d = _driver(system, spin)
    CC2(d).ground()
    assert _close([r['omega'] for r in CC2(d).roots(2)], REFERENCE[spin]['cc2'])


@pytest.mark.parametrize('spin', SPINS)
@pytest.mark.parametrize('ground', ['cc2', 'ccsd'])
def test_df_triples_corrected_roots_match_reference(system, spin, ground):
    df = triples_corrected_cc2(system['h1'], system['b'], system['eps'], system['no'], spin, 2, ground,
                               numerics=TIGHT)
    assert _close([r['corrected_omega'] for r in df], REFERENCE[spin][f'cc2_corrected_{ground}'])


@pytest.fixture(scope='module')
def pyscf_ccsd(system):
    mycc = cc.CCSD(system['mf'])
    mycc.conv_tol, mycc.conv_tol_normt = 1e-11, 1e-8
    mycc.kernel()
    return mycc


@pytest.mark.parametrize('spin', SPINS)
def test_df_eom_ccsd_and_ccsdr3_match_reference_and_pyscf(system, spin, pyscf_ccsd):
    """EOM-CCSD (right and left) at the CCSD + T3 ground state and the triples correction on its vectors (w
    self-consistent, without the ground-state T3 feedback) = the reference; the CCSD energy and EOM-CCSD roots =
    pyscf; the left vector solves the full (unpacked) left problem, its same-spin doubles included."""
    d = _driver(system, spin)
    CC2(d).ground()
    starts = [(r['omega'], r['r1'], r['r2']) for r in CC2(d).roots(2)]
    e_ccsd = CCSD(d).ground(triples=True)
    assert abs(e_ccsd - pyscf_ccsd.e_corr) < EE_CC3_ORACLE_GATE_TOL
    eom = CCSD(d).roots(starts)
    omegas = [r['omega'] for r in eom]
    assert _close(omegas, REFERENCE[spin]['eom_ccsd'])
    solver = (eom_rccsd.EOMEESinglet if spin == 'singlet' else eom_rccsd.EOMEETriplet)(pyscf_ccsd)
    solver.conv_tol = 1e-10
    # pyscf's Davidson from its own guess can step over a root: more roots, each of ours against the nearest
    theirs = np.atleast_1d(solver.kernel(nroots=5)[0])
    assert _close(omegas, [theirs[np.argmin(np.abs(theirs - w))] for w in omegas])
    y1, y2 = d.left_sd(eom[0]['l1'], eom[0]['l2'])
    w = eom[0]['omega']
    assert max(np.max(np.abs(y1 - w * eom[0]['l1'])),
               *(np.max(np.abs(a - w * b)) for a, b in zip(y2, eom[0]['l2']))) < 1e-5
    assert _close([triples_correction.correct(d, r)['omega'] for r in eom], REFERENCE[spin]['eom_ccsd_corrected'])


def test_ccsdr3_eom_ccsd_and_cc3_match_determinant_oracle():
    """EOM-CCSD, CCSDR(3) and CC3 from excitation_energies (both spins in one triples pass, the ground-state T3
    feedback as one stage) = the determinant-space oracle on the same integrals, H2O/STO-3G all-electron, weigend
    fit; the feedback term itself too. Without the feedback term CCSDR(3) is 2.8e-5 Ha
    (singlet) off: CH2O/cc-pVDZ 0.12 eV below CC3 instead of 0.01 eV."""
    from tests.cc3_determinant_oracle import DeterminantCC
    mol = gto.M(atom=WATER, basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='weigend')
    mf.conv_tol = 1e-12
    mf.run()
    no, eps, c = mol.nelectron // 2, mf.mo_energy, mf.mo_coeff
    b = np.einsum('Qmn,mp,nq->Qpq', lib.unpack_tril(mf.with_df._cderi), c, c, optimize=True)
    oracle = DeterminantCC(core_hamiltonian(eps, b, no), np.einsum('Qpq,Qrs->pqrs', b, b), eps, no)
    ref = oracle.excitation_energies()
    numerics = Numerics().derive('oracle gate: tight ground states and roots',
                                 cc3={'ground_conv_tol': 1e-10, 'root_residual_tol': 1e-9})
    rows = excitation_energies(b, eps, no, SPINS, 1, ('ccsdr3', 'cc3'), numerics=numerics)
    for spin in SPINS:
        row = rows[spin][0]
        assert _close([row['ccsd_omega'], row['ccsdr3_omega'], row['ccsdr3_feedback'], row['cc3_omega']],
                      [ref['eom_ccsd'][spin][0], ref['ccsdr3'][spin][0], ref['ccsdr3_feedback'][spin][0],
                       ref['cc3'][spin][0]])
    # the feedback is a visible part of the check: CCSDR(3) without it is off by far more than the gate
    assert abs(ref['ccsdr3_feedback']['singlet'][0]) > 1e3 * EE_CC3_ORACLE_GATE_TOL


@pytest.mark.parametrize('spin', SPINS)
def test_df_cc3_matches_reference(system, spin):
    """Full CC3 on the DF/batched path (ground state with T3 per batch, folded products) = the stored-triples code."""
    d = _driver(system, spin)
    CC2(d).ground()
    starts = [(r['omega'], r['r1'], r['r2']) for r in CC2(d).roots(2)]
    single_model.solve_ground_cc3(d)
    assert _close([r['omega'] for r in single_model.solve_cc3(d, starts)], REFERENCE[spin]['cc3'])


def test_triples_batches_over_ranks(system):
    """MPI distribution of the batches (simulated ranks): moments bitwise equal at 1, 2, 3 ranks, T3 image equal."""
    d = _driver(system, 'triplet')
    CCSD(d).ground(triples=True)
    rng = np.random.default_rng(6)
    r1, l1 = rng.standard_normal(d.d1.shape), rng.standard_normal(d.d1.shape)
    r2 = [rng.standard_normal(d.d2.shape) for _ in range(2)]
    l2 = [rng.standard_normal(d.d2.shape) for _ in range(2)]
    r2[0], l2[0] = (x - x.transpose(1, 0, 2, 3) for x in (r2[0], l2[0]))
    r2[0], l2[0] = (x - x.transpose(0, 1, 3, 2) for x in (r2[0], l2[0]))
    r2[1], l2[1] = (x - x.transpose(1, 0, 3, 2) for x in (r2[1], l2[1]))   # triplet parity of the abab block
    t2, h1, b, no, nv = d.t2_operand(), d.h1, d.b, d.no, d.nv

    def rank(comm):
        # every rank its own Hamiltonians (their integral caches are per process under MPI)
        hd, hr = dressed(h1, b, d.t1), differentiated(h1, b, d.t1, r1, d.s)
        return TriplesCorrection(no, nv, d.eps, block=2).run(
            [(hd, d.right_vectors(None, r2)), (hr, t2)], (hd, d.left_vectors(l1, l2)), 0.35, ground=(hd, t2, hr), comm=comm)

    results = {size: run_simulated(rank, size) for size in (1, 2, 3)}
    m1, d1 = results[1][0]
    for size, per_rank in results.items():
        for moments, d2 in per_rank:
            assert np.array_equal(moments, m1)
            assert all(_close(d2[k], d1[k]) for k in d1)


def test_correction_and_cc3_on_ranks_equal_serial(system, tmp_path):
    """The whole driver (CC2, triples correction, full CC3) replicated on 2 simulated ranks (inputs locked, batches
    spread, images locked, checkpoint written by rank 0 with rank 0 deciding) = the serial run; a resume on the
    ranks reads the stages back."""
    args = (system['b'], system['eps'], system['no'], ['singlet'], 2)

    def rank(comm, checkpoint=None):
        rows = excitation_energies(*args, ('t_cc2', 'cc3'), numerics=BLOCKED, checkpoint=checkpoint)['singlet']
        return [(r['corrected_omega'], r['cc3_omega']) for r in rows]

    serial = rank(None)
    for per_rank in run_simulated(rank, 2, checkpoint=str(tmp_path)):
        assert _close(per_rank, serial)
    assert (tmp_path / 'cc3_singlet.pkl').exists()
    for per_rank in run_simulated(rank, 2, checkpoint=str(tmp_path)):
        assert _close(per_rank, serial)


def test_fno_keeping_every_virtual_is_the_full_space(system):
    """Frozen natural virtuals with every virtual kept (a rotation, semicanonicalized back): the correction, CCSDR(3)
    and CC3 increments of both spins (one FNO space, ground states shared) reproduce the full-space values, so the
    FNO bookkeeping (truncated factors, root matching, shared ground states) is exact."""
    args = (system['b'], system['eps'], system['no'], SPINS, 2)
    full = excitation_energies(*args, ('t_ccsd', 'ccsdr3', 'cc3'))
    every = Numerics().derive('frozen natural virtuals keeping every virtual', cc3={'fno_fraction': 1.0})
    fno = excitation_energies(*args, ('t_ccsd', 'ccsdr3', 'cc3'), numerics=every)
    for spin in SPINS:
        assert all(r['nv_fno'] == system['b'].shape[1] - system['no'] for r in fno[spin])
        for key in ('omega', 'corrected_omega', 'ccsdr3_omega', 'cc3_omega'):
            assert _close([r[key] for r in fno[spin]], [r[key] for r in full[spin]])
    assert set(fno['ground']) == set(full['ground']) == {'cc2', 'ccsd', 'cc3'}
    for level in full['ground']:
        assert _close(fno['ground'][level], full['ground'][level]), level


def test_singlet_same_spin_triples_from_mixed_spin(system):
    """Singlet-coupled triples (ground-state T3, a singlet R, a singlet L): the aaaaaa block is the antisymmetrized
    aabaab block, which the batched kernels use instead of building it."""
    d = EESpace(system['h1'], system['b'], system['eps'], system['no'], 'singlet')
    CC2(d).ground()
    rng = np.random.default_rng(9)
    r1, ab = rng.standard_normal(d.d1.shape), rng.standard_normal(d.d2.shape)
    ab = ab + ab.transpose(1, 0, 3, 2)
    r2 = [ab - ab.transpose(1, 0, 2, 3), ab]
    hr = differentiated(d.h1, d.b, d.t1, r1, 1.0)
    k, occ = TriplesKernel(d.no, d.nv), (slice(0, d.no),) * 3
    for kind, ham, vec in (('W', d.hd, d.t2_operand()), ('W', d.hd, d.right_vectors(None, r2)), ('W', hr, d.t2_operand()),
                           ('L1', d.hd, d.left_vectors(r1, r2)), ('L2', d.hd, d.left_vectors(r1, r2))):
        assert _close(antisymmetrized(k.build(kind, 'aabaab', ham, vec, occ)), k.build(kind, 'aaaaaa', ham, vec, occ))


@pytest.mark.parametrize('fields, phrase', [
    ({'fno_threshold': 1e-5, 'fno_fraction': 0.5}, 'both set'),
    ({'fno_threshold': 0.0}, 'natural occupation'),
    ({'fno_fraction': 1.5}, 'fraction of the virtuals'),
    ({'ground_conv_tol': -1.0}, 'positive tolerance'),
    ({'ground_max_cycle': 0}, 'positive count'),
    ({'root_residual_tol': 0.0}, 'positive residual'),
])
def test_cc3_numerics_refuses_inconsistent_settings(fields, phrase):
    with pytest.raises(ValueError, match=phrase):
        CC3Numerics(**fields)


@pytest.mark.parametrize('spin', SPINS)
def test_cc2_returns_every_requested_root(spin):
    """HNO/cc-pVDZ (QUEST CC3/aug-cc-pVTZ geometry): the exact finish of each model root starts near a higher root
    and a state-following finish slides onto S1, leaving two roots of three; every model root is finished apart from
    the ones found before it, so three distinct roots come back, each an exact fixed point."""
    mol = gto.M(atom='O 0.11165478 0 1.14017824; N -0.23694895 0 -0.01899356; H 0.62529418 0 -0.62118467',
                basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='cc-pvdz-ri').run(conv_tol=1e-10)
    c, no = mf.mo_coeff[:, 2:], mol.nelectron // 2 - 2
    b = np.einsum('Qmn,mp,nq->Qpq', lib.unpack_tril(mf.with_df._cderi), c, c, optimize=True)
    eps = mf.mo_energy[2:]
    d = EESpace(core_hamiltonian(eps, b, no), b, eps, no, spin)
    CC2(d).ground()
    roots = CC2(d).roots(3)
    w = [r['omega'] for r in roots]
    assert len(w) == 3 and np.all(np.diff(w) > EE_CC3_DEGENERACY_HA)
    for r in roots:
        y1 = CC2(d).right(r['r1'], r['omega'])[0]
        assert np.linalg.norm(y1 - r['omega'] * r['r1']) < EE_CC3_RES_TOL * np.linalg.norm(r['r1'])


@pytest.mark.parametrize('methods, phrase', [(None, 'name the methods'), ((), 'name the methods'),
                                             ('', 'name the methods'), (('cc4',), 'unknown methods'),
                                             (('t_cc2', 't_ccsd'), 'ask for one')])
def test_excitation_energies_refuses_a_call_without_a_known_method(system, methods, phrase):
    """No method is defaulted: none named, an unknown name, or two corrections of the same state are refused before
    any work, and the message lists the choices where a name is missing or unknown."""
    with pytest.raises(ValueError, match=phrase) as err:
        excitation_energies(system['b'], system['eps'], system['no'], ['singlet'], 1, methods)
    if phrase != 'ask for one':
        assert str(METHODS) in str(err.value)


def test_checkpoint_resumes_and_refuses_another_run(system, tmp_path, monkeypatch):
    """A rerun on the checkpoint of a finished run reads every stage (no solver called) and returns the same rows;
    a run with other settings is refused on that directory."""
    args = (system['b'], system['eps'], system['no'], SPINS, 1)
    first = excitation_energies(*args, ('t_cc2', 'ccsdr3'), checkpoint=str(tmp_path))

    def forbidden(*a, **k):
        raise AssertionError('a finished stage was computed again')
    for owner, name in ((CC2, 'ground'), (CC2, 'roots'), (CCSD, 'ground'), (CCSD, 'roots'),
                        (triples_correction, 'correct'), (triples_correction, 'paired_pass')):
        monkeypatch.setattr(owner, name, forbidden)
    again = excitation_energies(*args, ('t_cc2', 'ccsdr3'), checkpoint=str(tmp_path))
    for spin in SPINS:
        for key in ('omega', 'corrected_omega', 'ccsd_omega', 'ccsdr3_omega'):
            assert [r[key] for r in again[spin]] == [r[key] for r in first[spin]]
    assert again['ground'] == first['ground'] and set(first['ground']) == {'cc2', 'ccsd'}
    with pytest.raises(ValueError, match='another run'):
        excitation_energies(system['b'], system['eps'], system['no'], SPINS, 2, ('cc2',), checkpoint=str(tmp_path))


def test_checkpoint_keeps_each_correction_apart_and_refuses_other_factors(system, tmp_path):
    """The two triples corrections on CC2 states are kept under their own stages: a t_ccsd run on the checkpoint of a
    t_cc2 run gives the fresh t_ccsd values, not the stored t_cc2 ones. Factors of another auxiliary basis (here
    scaled) on the same orbital energies are refused."""
    args = (system['b'], system['eps'], system['no'], ['singlet'], 1)
    excitation_energies(*args, ('t_cc2',), checkpoint=str(tmp_path))
    resumed = excitation_energies(*args, ('t_ccsd',), checkpoint=str(tmp_path))
    fresh = excitation_energies(*args, ('t_ccsd',))
    assert _close([r['corrected_omega'] for r in resumed['singlet']], [r['corrected_omega'] for r in fresh['singlet']])
    with pytest.raises(ValueError, match='another molecule'):
        excitation_energies(1.001 * system['b'], system['eps'], system['no'], ['singlet'], 1, ('cc2',),
                            checkpoint=str(tmp_path))


def _regauged(b, p, q=None, angle=0.0):
    """Factors in orbitals with orbital p's sign flipped (q None) or orbitals p, q rotated by `angle`: the same
    orbital energies and auxiliary-factor norms, so the fingerprint cannot tell them apart."""
    u = np.eye(b.shape[1])
    if q is None:
        u[p, p] = -1.0
    else:
        c, s = np.cos(angle), np.sin(angle)
        u[[p, p, q, q], [p, q, p, q]] = c, -s, s, c
    return np.einsum('Qmn,mp,nq->Qpq', b, u, u)


def test_checkpoint_refuses_orbitals_of_other_signs_or_rotations(system, tmp_path, monkeypatch):
    """A resume whose mean field gives the orbitals other signs, or rotates two of them (the freedom inside a
    degenerate shell), is refused: the stored CC2 ground state and roots hold the old signs, and the fingerprint
    (orbital energies, factor norms) cannot see the change. A genuine resume, on the same factors or on factors
    moved at the noise level of another node's SCF, reads every stage and gives the same bits."""
    no, eps, b = system['no'], system['eps'], system['b']
    args = (eps, no, ['singlet'], 1, ('t_cc2',))
    first = excitation_energies(b, *args, checkpoint=str(tmp_path))['singlet']
    noisy = b + 1e-12 * np.random.default_rng(0).standard_normal(b.shape)
    for same in (b, noisy):
        again = excitation_energies(same, *args, checkpoint=str(tmp_path))['singlet']
        assert [(r['omega'], r['corrected_omega']) for r in again] == [(r['omega'], r['corrected_omega'])
                                                                         for r in first]
    for other in (_regauged(b, no - 1), _regauged(b, no + 2), _regauged(b, no, no + 1, 0.3)):
        with pytest.raises(ValueError, match='sign or rotation'):
            excitation_energies(other, *args, checkpoint=str(tmp_path))
    # the check is not idle: a fresh run on the flipped factors gives the same frequency, but resumed past the check
    # (stored CC2 ground state and roots, the triples correction made again) it gives another one
    from src.SingleReference.CC.dfbase import checkpoint
    flipped = _regauged(b, no - 1)
    fresh = excitation_energies(flipped, *args)['singlet']
    assert _close([r['corrected_omega'] for r in fresh], [r['corrected_omega'] for r in first])
    for f in tmp_path.glob('corrected_*'):
        f.unlink()
    monkeypatch.setattr(checkpoint, 'EE_CC3_CHECKPOINT_GAUGE_TOL', np.inf)
    past = excitation_energies(flipped, *args, checkpoint=str(tmp_path))['singlet']
    assert abs(past[0]['corrected_omega'] - first[0]['corrected_omega']) > 1e-4


def test_checkpoint_refuses_natural_virtuals_of_other_signs(system, tmp_path, monkeypatch):
    """The frozen natural virtuals are made again on a resume (an eigenbasis): a resume whose natural virtuals come
    out with another sign is refused before any stage in them is read; the same natural virtuals resume."""
    from src.SingleReference.CC.drivers import ee as ee_cc3_df
    fno = Numerics().derive('frozen natural virtuals', cc3={'fno_threshold': 1e-6})
    args = (system['b'], system['eps'], system['no'], ['singlet'], 1, ('t_cc2',))
    first = excitation_energies(*args, numerics=fno, checkpoint=str(tmp_path))['singlet']
    assert (tmp_path / 'gauge_fno.npy').exists()
    again = excitation_energies(*args, numerics=fno, checkpoint=str(tmp_path))['singlet']
    assert [r['corrected_omega'] for r in again] == [r['corrected_omega'] for r in first]
    made = ee_cc3_df.fno_space

    def flipped(b, eps, no, states, cut):
        bt, et, u, info = made(b, eps, no, states, cut)
        u = u.copy()
        u[:, 0] *= -1.0
        return _regauged(bt, no), et, u, info
    monkeypatch.setattr(ee_cc3_df, 'fno_space', flipped)
    with pytest.raises(ValueError, match='fno orbitals differ in sign or rotation'):
        excitation_energies(*args, numerics=fno, checkpoint=str(tmp_path))


def test_runner_ints_round_trip_and_refuse_another_setting(tmp_path):
    """run_cc2_triples --ints: the SCF written by one run is read back bit for bit by the next (no SCF), and refused
    for another basis, auxiliary basis, frozen core or geometry."""
    rc = _runner()
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    rng = np.random.default_rng(3)
    b, eps = rng.standard_normal((5, 4, 4)), rng.standard_normal(4)
    path = str(tmp_path / 'ints.npz')
    rc.write_ints(path, mol, '6-31g', 'weigend', 1, b, eps, -76.0)
    got = rc.read_ints(path, mol, '6-31g', 'weigend', 1)
    assert np.array_equal(got[0], b) and np.array_equal(got[1], eps) and got[2] == -76.0
    moved = gto.M(atom=WATER.replace('0.1173', '0.1174'), basis='6-31g', verbose=0)
    for other in ((mol, 'cc-pvdz', 'weigend', 1), (mol, '6-31g', 'def2-svp-ri', 1), (mol, '6-31g', 'weigend', 0),
                  (moved, '6-31g', 'weigend', 1)):
        with pytest.raises(ValueError, match='another molecule or setting'):
            rc.read_ints(path, *other)
    # a per-element auxiliary basis matches whatever order its dict was built in (pyscf builds it in set order)
    aux = {'O': 'cc-pvdz-ri', 'H': 'cc-pvdz-ri'}
    rc.write_ints(path, mol, '6-31g', aux, 1, b, eps, -76.0)
    assert np.array_equal(rc.read_ints(path, mol, '6-31g', dict(reversed(list(aux.items()))), 1)[0], b)
    with pytest.raises(ValueError, match='another molecule or setting'):
        rc.read_ints(path, mol, '6-31g', {'O': 'cc-pvdz-ri', 'H': 'cc-pvtz-ri'}, 1)


def _runner():
    """tools/ee_cc3/run_cc2_triples.py as a module."""
    spec = importlib.util.spec_from_file_location('run_cc2_triples', os.path.join(
        os.path.dirname(os.path.abspath(__file__)), '..', 'tools', 'ee_cc3', 'run_cc2_triples.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ri_factors_read_from_a_file(system, monkeypatch):
    """With PySCF's max_memory below the AO factors (the 4000 MB default on a large molecule) df.DF keeps them in a
    file; ri_factors reads them in blocks of auxiliary functions (here several blocks) and gives the in-memory
    factors to 1e-13."""
    path = os.path.join(os.path.dirname(__file__), '..', 'tools', 'ee_cc3', 'run_cc2_triples.py')
    spec = importlib.util.spec_from_file_location('run_cc2_triples_tool', path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    mf = system['mf']
    small = mf.mol.copy()
    small.max_memory = 0.01                      # MB, below these AO factors (~0.05 MB)
    monkeypatch.setattr(df.DF, 'blockdim', 16)
    on_disk = df.DF(small, auxbasis='weigend').build()._cderi
    assert not isinstance(on_disk, np.ndarray)
    with pytest.raises(NotImplementedError, match='unpack_tril'):   # what the unblocked transform met
        lib.unpack_tril(on_disk)
    in_memory = tool.ri_factors(mf.mol, mf, 1, 'weigend')
    on_file = tool.ri_factors(small, mf, 1, 'weigend')
    assert in_memory.shape[0] > 2 * 16 and on_file.shape == in_memory.shape
    assert np.max(np.abs(on_file - in_memory)) < 1e-13


@pytest.mark.parametrize('spins, nstates, relax, phrase', [([], 1, 0, 'spins'), (['quintet'], 1, 0, 'spins'),
                                                           (['singlet', 'singlet'], 1, 0, 'spins'),
                                                           (['singlet'], 0, 0, 'nstates'),
                                                           (['singlet'], 1, -1, 'relax')])
def test_excitation_energies_refuses_bad_inputs_before_any_work(system, tmp_path, spins, nstates, relax, phrase):
    with pytest.raises(ValueError, match=phrase):
        excitation_energies(system['b'], system['eps'], system['no'], spins, nstates, ('cc2',), relax=relax,
                            checkpoint=str(tmp_path / 'ck'))
    assert not (tmp_path / 'ck').exists()


def test_unconverged_ground_state_is_flagged_and_the_run_goes_on(system):
    """Non-convergence is a numerical event: a CC2 ground state cut off after two cycles keeps its last iterate, warns
    EECC3NotConverged, and the run returns its rows with the named flag in 'numerical_flags'."""
    short = Numerics().derive('two ground-state cycles', cc3={'ground_max_cycle': 2})
    with pytest.warns(EECC3NotConverged):
        out = excitation_energies(system['b'], system['eps'], system['no'], ['singlet'], 1, ('cc2',), numerics=short)
    assert len(out['singlet']) == 1 and np.isfinite(out['singlet'][0]['omega'])
    assert 'ee_cc3_ground_not_converged' in {e['flag'] for e in out['numerical_flags']}
    assert excitation_energies(system['b'], system['eps'], system['no'], ['singlet'], 1,
                               ('cc2',))['numerical_flags'] == []


def test_checkpoint_keeps_nothing_after_a_flag_and_keys_every_setting(system, tmp_path):
    """A stage that raised a flag is not kept, nor anything after it (a CC2 ground state cut off after two cycles is
    the first stage, so the directory holds only its identity); a run with other cc3 settings (the cycle cap, the
    triples moments) is refused on the directory instead of reading stages computed under them."""
    args = (system['b'], system['eps'], system['no'], ['singlet'], 1)
    short = Numerics().derive('two ground-state cycles', cc3={'ground_max_cycle': 2})
    with pytest.warns(EECC3NotConverged):
        excitation_energies(*args, ('t_cc2',), numerics=short, checkpoint=str(tmp_path / 'a'))
    assert sorted(p.name for p in (tmp_path / 'a').iterdir()) == ['gauge_scf.npy', 'meta.json']
    with pytest.raises(ValueError, match='another run'):
        excitation_energies(*args, ('t_cc2',), checkpoint=str(tmp_path / 'a'))
    one = Numerics().derive('one triples moment', cc3={'triples_moments': 1})
    excitation_energies(*args, ('t_cc2',), numerics=one, checkpoint=str(tmp_path / 'b'))
    with pytest.raises(ValueError, match='another run'):
        excitation_energies(*args, ('t_cc2',), checkpoint=str(tmp_path / 'b'))


def test_checkpoint_errors_reach_every_rank(system, tmp_path):
    """A meta.json of another format and a truncated stage are refused with the same error on every rank (rank 0
    reads; a rank that raised alone would leave the others waiting in its broadcast)."""
    args = (system['b'], system['eps'], system['no'], ['singlet'], 1, ('cc2',))
    old = tmp_path / 'old'
    old.mkdir()
    (old / 'meta.json').write_text('{"no": 5}')
    cut = tmp_path / 'cut'
    excitation_energies(*args, checkpoint=str(cut))
    (cut / 'cc2_ground.pkl').write_bytes((cut / 'cc2_ground.pkl').read_bytes()[:20])
    for path, phrase in ((old, 'format'), (cut, 'cc2_ground|EOFError|Unpickling')):
        errors = {}

        def rank(comm, path=path):
            try:
                excitation_energies(*args, checkpoint=str(path))
            except ValueError as exc:
                errors[comm.Get_rank()] = str(exc)
        run_simulated(rank, 2)
        assert sorted(errors) == [0, 1] and errors[0] == errors[1], errors
        assert re.search(phrase, errors[0]), errors[0]


def test_cc2_keeps_finishing_while_a_model_root_lies_below_a_found_one(system, monkeypatch):
    """The finish of a model root can slide onto a higher exact root. Simulated here: the lowest model root starts
    from the third one's vector, so its finish lands on the third exact root. Once nstates roots are found, finishing
    stops only at a model root above all of them, so the lowest root is still finished (from the third model root,
    apart from the roots found) and the two lowest exact roots come back."""
    from src.SingleReference.CC.cc2 import model as cc2_model
    original, calls = cc2_model.folded_davidson, []

    def swapped(*args, **kwargs):
        model = original(*args, **kwargs)
        calls.append(1)
        if len(calls) == 1:
            (w0, x0), (w2, x2) = model[0], model[2]
            model[0], model[2] = (w0, x2), (w2, x0)
        return model
    monkeypatch.setattr(cc2_model, 'folded_davidson', swapped)
    d = _driver(system, 'singlet')
    CC2(d).ground()
    assert _close([r['omega'] for r in CC2(d).roots(2)], REFERENCE['singlet']['cc2'])


def test_model_root_restart_without_fold_images(system, monkeypatch):
    """EOM-CCSD's model-root Davidson has no fold images; a restart of a full subspace (here 4 vectors) keeps their
    empty image blocks consistent and the root converges to the reference."""
    d = EESpace(system['h1'], system['b'], system['eps'], system['no'], 'singlet',
                numerics=TIGHT.derive('a full subspace of 4 vectors', cc3={'max_space': 4}))
    CC2(d).ground()
    starts = [(r['omega'], r['r1'], r['r2']) for r in CC2(d).roots(1)]
    CCSD(d).ground(triples=True)
    assert _close([r['omega'] for r in CCSD(d).roots(starts)], REFERENCE['singlet']['eom_ccsd'][:1])


def test_cc2_targets_finish_only_the_matched_roots(system, monkeypatch):
    """With targets each given singles vector picks its own model root and only those are finished, in the targets'
    order (the FNO-space solve; buffer roots in a near-degenerate pair are never finished)."""
    d = _driver(system, 'singlet')
    CC2(d).ground()
    lowest = CC2(d).roots(2)
    finished = []
    original = CC2._root

    def counted(self, side, *args):
        finished.append(side)
        return original(self, side, *args)
    monkeypatch.setattr(CC2, '_root', counted)
    picked = CC2(d).roots(2, targets=[lowest[1]['r1'], lowest[0]['r1']])
    assert _close([r['omega'] for r in picked], [lowest[1]['omega'], lowest[0]['omega']])
    assert finished.count('right') == 2


def test_df_term_without_a_pairwise_path_is_blocked_not_run_naively(system, monkeypatch):
    """A doubles-row term with a three-virtual integral (g akcd t2_cdij r1_bk) needs the o v^3 intermediate (kd|ac);
    above DF_CC_MEMORY_LIMIT opt_einsum has no pairwise order left and would run one naive many-operand einsum (the
    NAH159 stall, o nv^3 > 2^28). With the limit forced between the blocked and the unblocked intermediate, the term
    is evaluated in blocks of a virtual label to the same value; below even the blocked size it is refused."""
    from src.SingleReference.CC.dfbase import hamiltonian as dfe
    from src.SingleReference.CC.ccsd.model import TERMS
    d = _driver(system, 'singlet')
    CC2(d).ground()
    root = CC2(d).roots(1)[0]
    r2 = CC2(d).doubles(root['r1'], root['omega'])
    v = dict(d.t2, **d.right_vectors(root['r1'], r2))
    term = next(t for t in TERMS['R'][(2, 1, 'abab')]['terms']
                if any(f[0] == 'g' and ''.join(f[2]) == 'akcd' for f in t[1]) and t[1][2][0] == 'r1')
    spec = {'out': TERMS['R'][(2, 1, 'abab')]['out'], 'terms': [term]}
    ev = d.ev
    assert ev._block_label(term[1], {}) is None
    assert ev._term_label(term[1], spec['out'], d.hd, v, {}, None) is None
    reference = ev.evaluate(spec, d.hd, v)
    no, nv = d.no, d.nv
    unblocked, blocked = no * nv ** 3, no * ev.vir_block * nv ** 2
    monkeypatch.setattr(dfe, 'DF_CC_MEMORY_LIMIT', (unblocked + blocked) // 2)
    assert ev._term_label(term[1], spec['out'], d.hd, v, {}, None) is not None
    assert np.max(np.abs(ev.evaluate(spec, d.hd, v) - reference)) < 1e-12
    monkeypatch.setattr(dfe, 'DF_CC_MEMORY_LIMIT', 8)
    with pytest.raises(RuntimeError, match='no pairwise'):
        ev.evaluate(spec, d.hd, v)


def test_df_term_with_a_two_virtual_integral_and_no_pairwise_path_is_blocked(system, monkeypatch):
    """A doubles-row term whose integral has only two virtual indices (g akcj t2/r2 -> abij) needs the o^2 v^2
    intermediate (ac|kj) first; above DF_CC_MEMORY_LIMIT it has no pairwise order (o 55, nv 305 on a cyclazine
    with two CF3 groups, side-on), and no three-virtual integral to block in. With the limit forced between the
    blocked and the unblocked intermediate, the term is blocked in a virtual label to the same value."""
    from src.SingleReference.CC.dfbase import hamiltonian as dfe
    from src.SingleReference.CC.ccsd.model import TERMS
    d = _driver(system, 'singlet')
    CC2(d).ground()
    root = CC2(d).roots(1)[0]
    r2 = CC2(d).doubles(root['r1'], root['omega'])
    v = dict(d.t2, **d.right_vectors(root['r1'], r2))
    occ = set('ijklmno')

    def two_virtual_g(t):
        gs = [f for f in t[1] if f[0] == 'g']
        return (len(gs) == 1 and sum(x not in occ for x in gs[0][2]) == 2 and len(t[1]) == 2
                and len(t[1][1][2]) == 4)
    key, term = next((k, t) for k, blk in TERMS['R'].items() if ''.join(blk['out']) == 'abij'
                     for t in blk['terms'] if two_virtual_g(t))
    spec = {'out': TERMS['R'][key]['out'], 'terms': [term]}
    ev = d.ev
    assert ev._block_label(term[1], {}) is None
    assert ev._term_label(term[1], spec['out'], d.hd, v, {}, None, term[2]) is None
    reference = ev.evaluate(spec, d.hd, v)
    no, nv = d.no, d.nv
    unblocked, blocked = no ** 2 * nv ** 2, no ** 2 * ev.vir_block * nv
    monkeypatch.setattr(dfe, 'DF_CC_MEMORY_LIMIT', (unblocked + blocked) // 2)
    assert ev._term_label(term[1], spec['out'], d.hd, v, {}, None, term[2]) is not None
    assert np.max(np.abs(ev.evaluate(spec, d.hd, v) - reference)) < 1e-12


def test_df_term_whose_three_virtual_label_leaves_a_permutation_copy_unblocked_is_blocked_elsewhere(system,
                                                                                                    monkeypatch):
    """A triplet same-spin doubles-row term g(kacd) r1(cj) t2(dbik) -> abij under P(a,b): blocked in a (the first
    virtual label of its three-virtual integral), the P(a,b) copy g(kbcd) r1(cj) t2(daik) still needs the o^2 v^2
    intermediate g(kjbd) whole, which above DF_CC_MEMORY_LIMIT has no pairwise order (o 55, nv 305 on a cyclazine
    with two CF3 groups, side-on, triplet). With the limit forced between the blocked and the unblocked intermediate,
    the term is blocked in another virtual label to the same value."""
    from src.SingleReference.CC.dfbase import hamiltonian as dfe
    from src.SingleReference.CC.ccsd.model import TERMS
    d = _driver(system, 'triplet')
    CC2(d).ground()
    root = CC2(d).roots(1)[0]
    r2 = CC2(d).doubles(root['r1'], root['omega'])
    v = dict(d.t2, **d.right_vectors(root['r1'], r2))
    occ = set('ijklmno')

    def g_r1_t2(t):
        kinds = sorted(f[0] for f in t[1])
        g = next((f for f in t[1] if f[0] == 'g'), None)
        return (kinds == ['g', 'r1', 't2'] and sum(x not in occ for x in g[2]) == 3 and t[2]
                and all(x in g[2] for pq in t[2] for x in pq[:1]) and not all(x in g[2] for pq in t[2] for x in pq))
    key = (2, 1, 'aaaa')
    term = next(t for t in TERMS['R'][key]['terms'] if g_r1_t2(t))
    spec = {'out': TERMS['R'][key]['out'], 'terms': [term]}
    ev = d.ev
    assert ev._term_label(term[1], spec['out'], d.hd, v, {}, None, term[2]) is None
    reference = ev.evaluate(spec, d.hd, v)
    no, nv = d.no, d.nv
    unblocked, blocked = no ** 2 * nv ** 2, no ** 2 * ev.vir_block * nv
    monkeypatch.setattr(dfe, 'DF_CC_MEMORY_LIMIT', (unblocked + blocked) // 2)
    g = next(f for f in term[1] if f[0] == 'g')
    first_virtual = next(x for x in g[2] if x not in occ)
    label = ev._term_label(term[1], spec['out'], d.hd, v, {}, None, term[2])
    assert label is not None and label != first_virtual
    assert np.max(np.abs(ev.evaluate(spec, d.hd, v) - reference)) < 1e-12


def test_ground_energies_are_the_solves(system):
    """excitation_energies' 'ground' holds the correlation energy of each level it solved: CC2, CCSD and CC3
    (multimodel) as a fresh driver's solve_ground returns them, to the gate (two solves agree to their convergence)."""
    args = (system['b'], system['eps'], system['no'], SPINS, 1)
    out = excitation_energies(*args, ('t_cc2', 'cc3'))
    assert set(out['ground']) == {'cc2', 'ccsd', 'cc3'}
    d = EESpace(system['h1'], system['b'], system['eps'], system['no'], 'singlet')
    for level, model in (('cc2', CC2), ('ccsd', CCSD), ('cc3', CC3)):
        assert abs(out['ground'][level] - model(d).ground()) < EE_CC3_ORACLE_GATE_TOL, level
    assert set(excitation_energies(*args, ('t_cc2',))['ground']) == {'cc2'}


def test_a_checkpoint_without_ground_energies_evaluates_its_amplitudes(system, tmp_path, monkeypatch):
    """A checkpoint written before the energies were kept (no *_energy stage) resumes without solving: the energy is
    that of the stored amplitudes, equal to the solve's."""
    args = (system['b'], system['eps'], system['no'], SPINS, 1)
    first = excitation_energies(*args, ('t_ccsd',), checkpoint=str(tmp_path))
    for name in ('cc2_ground_energy.pkl', 'ccsd_ground_energy.pkl'):
        os.remove(tmp_path / name)

    def forbidden(*a, **k):
        raise AssertionError('a finished stage was computed again')
    monkeypatch.setattr(CC2, 'ground', forbidden)
    monkeypatch.setattr(CCSD, 'ground', forbidden)
    again = excitation_energies(*args, ('t_ccsd',), checkpoint=str(tmp_path))
    for level in ('cc2', 'ccsd'):
        assert abs(again['ground'][level] - first['ground'][level]) < 1e-12, level


def test_runner_records_for_the_vertical_layer():
    """The runner's vertical-energy records: one per method beyond CC2, frequencies per state label in Hartree,
    E_0 = E_SCF + E_c of CC2 and of the method's ground level (left out where the run has none: CCSD(T) for
    ccsdr3), the geometry and its hash; the hash of a fixed geometry is pinned (the rate layer pins the same)."""
    run = _runner()
    assert run.geometry_sha256([8, 1, 1], [[0, 0, 0.2], [0, 1.4, -0.9], [0, -1.4, -0.9]]) == (
        'fec8f97e5ff2a5a791b1ab1149278c66b7e71dc3185dc3f5f8be6478b6976452')
    mol = gto.M(atom=WATER, basis='sto-3g', verbose=0)
    result = {'singlet': [dict(omega=0.30, corrected_omega=0.31, ccsdr3_omega=0.305, cc3_omega=0.303),
                          dict(omega=0.40, corrected_omega=0.41, ccsdr3_omega=0.405, cc3_omega=0.403)],
              'triplet': [dict(omega=0.25, corrected_omega=0.26, ccsdr3_omega=0.255, cc3_omega=0.253)],
              'ground': {'cc2': -0.20, 'ccsd': -0.21, 'cc3': -0.215}, 'numerical_flags': []}
    setting = dict(basis='sto-3g', auxbasis='weigend', ncore=1, charge=0, nroots=2, relax=0, fno=None,
                   fno_size=None, numerics={}, commit='abc', host='h', ranks=1, e_scf=-75.0, time_total_s=1.0)
    recs = run.vertical_records(result, SPINS, {'cc2', 't_cc2', 'ccsdr3', 'cc3'}, 'S1', mol, setting)
    assert set(recs) == {'t_cc2', 'ccsdr3', 'cc3'}
    t, r3, c3 = recs['t_cc2'], recs['ccsdr3'], recs['cc3']
    assert t['schema'] == run.RECORD_SCHEMA and t['point'] == 'S1' and t['atoms'] == [8, 1, 1]
    assert t['omega']['cc2'] == {'S1': 0.30, 'S2': 0.40, 'T1': 0.25}
    assert t['omega']['method'] == {'S1': 0.31, 'S2': 0.41, 'T1': 0.26}
    assert t['e0'] == {'cc2': -75.20} and t['ground_level'] == 'cc2'
    assert r3['e0'] == {'cc2': -75.20} and r3['ground_level'] == 'ccsd(t)', 'no CCSD(T) here: left out'
    assert c3['e0'] == {'cc2': -75.20, 'method': -75.215} and c3['omega']['method']['T1'] == 0.253
    assert t['geometry_sha256'] == run.geometry_sha256(t['atoms'], t['coords_bohr'])
    assert np.array_equal(np.asarray(t['coords_bohr']), mol.atom_coords())
