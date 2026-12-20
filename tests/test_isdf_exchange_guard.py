"""The exchange guard of an ISDF-K mean field (`isdf_exchange_guard`).

A variational SCF on a fitted exchange operator can converge to a state the
fit alone holds: on selenoformaldehyde/def2-TZVPP the ISDF-K SCF fills two
near-null overlap directions where its K is 11x the density-fitted one and
lands up to 200 Ha low, sometimes reported converged. The guard compares the
converged density's exchange energy with density-fitted K on the same
auxiliary set, and the density's population in near-null overlap directions
with the first cycle's.

On the tests' formaldehyde run (PBE0, cc-pVDZ, ISDF-K on GH):
  - a healthy SCF passes: |dE_x| far under the warning bar, no flag, and the
    stage record carries the guard's values ('isdf_exchange');
  - a planted overestimated K (every ISDF K scaled by 1 + x, which puts the
    fitted tr(DK) x above the density-fitted one) is warned about and flagged
    'isdf_exchange_offset' at x = 4.5%, under the refusal bar
    ISDF_EXCHANGE_OVERSHOOT_REFUSE (5%), and fails the SCF with
    `ISDFExchangeCollapse`, a `StepFailed`, at x = 6%;
  - a density that filled a near-null overlap direction is measured as such
    and refused.
Hartree-Fock and a pure functional on ISDF-K (water, cc-pVDZ): the guard
reads Hartree-Fock as all exchange, unscreened, and records a pure
functional's exchange as none, with no overshoot.
Over 2 simulated ranks (water, cc-pVDZ, PBE0, ISDF-K converged by
`converged_factory` through `distributed_mean_field`): the guard runs on the
ranks' SCF with the density-fitted trace divided over them, every rank
holds rank 0's record, and a planted overestimated K in the distributed handle
fails the SCF on every rank.
The density-fitted side (`df_exchange_trace`, formaldehyde aug-cc-pVDZ,
LRC-wPBEh): tr(D K_DF) is pyscf's DF K to round-off, on the -ri and -jkfit
sets, full-range and erf-attenuated; over 1, 2 and 3 simulated ranks it is
the same to round-off (every rank the same bits); and its working set is one integral block, the
occupied block and the metric, where pyscf's DF K holds the dense
(naux, nao, nao) tensor.
"""
import tracemalloc
import warnings

import numpy as np
import pytest
from pyscf import df, dft, gto

from src.Base.factorization import isdf_exchange_guard as guard
from src.Base.factorization.isdf_jk import ISDFJK
from src.Base.factorization.distributed_isdf_jk import DistributedISDFJK
from src.Base.factorization.separable_ri import resolve_isdf_grid
from src.Base.numerics.numerics import Numerics
from src.Base.pyscf.scf_convergence import SCFHistory
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.gradients.isdf_mean_field import isdf_jk_with_force
from src.gradients.reference_mean_field import converged_factory
from tests.molecules import WATER_DISTORTED
from src.Base.numerics.constants import (ISDF_EXCHANGE_OFFSET_WARN,
                                         ISDF_EXCHANGE_OVERSHOOT_REFUSE)
from src.Base.step_failed import StepFailed
from src.photophysics import stages
from tests.photophysics_cases import run_of


def scaled_k(monkeypatch, scale, handle=ISDFJK):
    """Every exchange matrix of `handle` multiplied by `scale`: a fit whose
    K is too large in every direction."""
    plain = handle.get_jk

    def planted(self, dm, *args, **kwargs):
        vj, vk = plain(self, dm, *args, **kwargs)
        return vj, (None if vk is None else scale * vk)
    monkeypatch.setattr(handle, 'get_jk', planted)


def water_isdf(mol):
    """Water's PBE0 ISDF-K mean field, built and not run, its history
    attached: under ranks `converged_factory` converges it."""
    from pyscf import dft
    counts, n_start = resolve_isdf_grid('G1', 'cc-pvdz', ['H', 'O'],
                                        auxbasis='cc-pvdz-ri')
    mf = isdf_jk_with_force(dft.RKS(mol, xc='pbe0'), auxbasis='cc-pvdz-ri',
                            counts=counts, n_start=n_start)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-10, 1e-7, 100
    SCFHistory().attach(mf)
    return mf


def serial_isdf(mol, mf):
    """`mf` on an ISDF-K handle (water's G1 grid), converged serially."""
    counts, n_start = resolve_isdf_grid('G1', 'cc-pvdz', ['H', 'O'],
                                        auxbasis='cc-pvdz-ri')
    mf = isdf_jk_with_force(mf, auxbasis='cc-pvdz-ri', counts=counts,
                            n_start=n_start)
    mf.conv_tol = 1e-10
    mf.kernel()
    assert mf.converged
    return mf


def over_ranks(size):
    """Each rank's guard record of water's ISDF-K SCF converged over
    `size` simulated ranks."""
    def one_rank(comm):
        mol = gto.M(atom=WATER_DISTORTED, basis='cc-pvdz', verbose=0)
        mf = converged_factory(water_isdf, Numerics())(mol)
        return dict(mf.callback.isdf_exchange)
    return run_simulated(one_rank, size)


def stage_of(run):
    """A stage that builds one mean field of the run's factory at R0."""
    factory = run.mean_field_factory(run.declaration.numerics)

    def stage(run_):
        factory(run_.mol_in)
        run_.write('s0', {'coords_bohr': run_.mol_in.atom_coords(),
                          'numerical_flags': {}})
        return run_.read('s0')
    return stage


def healthy_record(run):
    """The guard's record of the run's healthy ISDF-K SCF."""
    stages.flag_scfs(run, 's0', stage_of(run))
    return run.histories[-1].isdf_exchange


def test_a_healthy_isdf_scf_passes_and_is_recorded(tmp_path):
    run = run_of(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter('error', guard.ISDFExchangeOffset)
        record = stages.flag_scfs(run, 's0', stage_of(run))
    held = record['isdf_exchange']
    assert held['scfs'] == 1
    assert held['max_abs_dE_x'] < 0.1 * ISDF_EXCHANGE_OFFSET_WARN
    assert held['max_null_population'] < 1e-2
    assert record['numerical_flags'] == {}


@pytest.mark.parametrize('overshoot', [0.045, 0.06])
def test_an_overestimated_k_is_warned_under_the_bar_refused_over_it(
        tmp_path, overshoot, monkeypatch):
    scaled_k(monkeypatch, 1 + overshoot)
    run = run_of(tmp_path)
    if overshoot < ISDF_EXCHANGE_OVERSHOOT_REFUSE:
        with pytest.warns(guard.ISDFExchangeOffset, match='mHa from the'):
            record = stages.flag_scfs(run, 's0', stage_of(run))
        assert set(record['numerical_flags']) == {'isdf_exchange_offset'}
        assert record['isdf_exchange']['max_abs_dE_x'] \
            > ISDF_EXCHANGE_OFFSET_WARN
        held = run.histories[-1].isdf_exchange
        assert held['overshoot'] == pytest.approx(overshoot, abs=1e-3)
    else:
        with pytest.raises(guard.ISDFExchangeCollapse,
                           match='unphysical state'):
            run.mean_field_factory(run.declaration.numerics)(run.mol_in)
    assert issubclass(guard.ISDFExchangeCollapse, StepFailed)


def test_a_filled_near_null_direction_is_measured_and_flagged(tmp_path,
                                                              monkeypatch):
    mol = gto.M(atom='He 0 0 0; He 0 0 0.3', basis='cc-pvdz', verbose=0)
    s, u = np.linalg.eigh(mol.intor_symmetric('int1e_ovlp'))
    # two electrons in the smallest overlap direction, normalized
    c = u[:, 0] / np.sqrt(s[0])
    filled = 2 * np.outer(c, c)
    cut = 1.5 * s[0]
    assert guard.null_population(mol, filled, cut=cut) == pytest.approx(2.0)
    assert guard.null_population(mol, np.zeros_like(filled), cut=cut) == 0.0
    assert guard.null_population(mol, filled, cut=0.5 * s[0]) == 0.0
    # through the guard: the run's healthy SCF, its final density replaced
    run = run_of(tmp_path)
    rec = healthy_record(run)
    mf_mol = run.mol_in
    s, u = np.linalg.eigh(mf_mol.intor_symmetric('int1e_ovlp'))
    monkeypatch.setattr(guard, 'ISDF_NULL_OVERLAP_CUT', 1.5 * s[0])
    monkeypatch.setattr(guard, 'exchange_offset',
                        lambda mf, dm, reference=None: dict(
                            rec, dE_x=0.0, seconds=0.0))

    class Stub:
        mol = mf_mol
        with_df = ISDFJK.__new__(ISDFJK)

        @staticmethod
        def make_rdm1():
            c = u[:, 0] / np.sqrt(s[0])
            return 2 * np.outer(c, c)
    with pytest.raises(guard.ISDFExchangeCollapse,
                       match='near-null overlap population 2.00e\\+00'):
        guard.guard_exchange(Stub, first_dm=np.zeros_like(Stub.make_rdm1()))


def test_the_guard_reads_hartree_fock_as_all_exchange():
    from pyscf import scf
    mol = gto.M(atom=WATER_DISTORTED, basis='cc-pvdz', verbose=0)
    mf = serial_isdf(mol, scf.RHF(mol))
    record = guard.guard_exchange(mf)
    assert record['trDK_df'] > 0.0 and record['trDK_isdf'] > 0.0
    assert record['overshoot'] < ISDF_EXCHANGE_OVERSHOOT_REFUSE
    assert record['dE_x'] == pytest.approx(
        -0.25 * (record['trDK_isdf'] - record['trDK_df']), abs=0.0)


def test_a_pure_functional_has_no_exchange_to_guard():
    from pyscf import dft
    mol = gto.M(atom=WATER_DISTORTED, basis='cc-pvdz', verbose=0)
    mf = serial_isdf(mol, dft.RKS(mol, xc='pbe'))
    record = guard.guard_exchange(mf)
    assert (record['trDK_isdf'], record['trDK_df'], record['dE_x'],
            record['overshoot']) == (0.0, 0.0, 0.0, 0.0)


def test_the_guard_runs_on_the_ranks_scf():
    out = over_ranks(2)
    assert out[0] == out[1], 'every rank holds rank 0\'s record'
    assert out[0]['ranks'] == 2 and out[0]['df_on'] == 'every rank'
    assert abs(out[0]['dE_x']) < 0.1 * ISDF_EXCHANGE_OFFSET_WARN


def test_an_overestimated_k_over_ranks_fails_every_rank(monkeypatch):
    scaled_k(monkeypatch, 1.5, handle=DistributedISDFJK)
    with pytest.raises(guard.ISDFExchangeCollapse, match='unphysical state'):
        over_ranks(2)


#: relative agreement of two sums of one trace in other orders
TRACE_ROUND_OFF = 1e-13


@pytest.fixture(scope='module')
def formaldehyde_density():
    mol = gto.M(atom='C 0 0 -0.6; O 0 0 0.6; H 0 0.93 -1.18; '
                     'H 0 -0.93 -1.18', basis='aug-cc-pvdz', verbose=0)
    mf = dft.RKS(mol, xc='lrc-wpbeh').density_fit()
    mf.kernel()
    return mol, mf.make_rdm1()


def traced_peak(call):
    """(result, peak bytes numpy allocated during `call`)."""
    tracemalloc.start()
    try:
        out = call()
        return out, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize('aux', ['aug-cc-pvdz-ri', 'aug-cc-pvdz-jkfit'])
@pytest.mark.parametrize('omega', [None, 0.3])
def test_the_density_fitted_trace_is_pyscfs(formaldehyde_density, aux, omega):
    mol, dm = formaldehyde_density
    k = df.DF(mol, auxbasis=aux).get_jk(dm, hermi=1, with_j=False,
                                        omega=omega)[1]
    want = float(np.einsum('ij,ji->', dm, k))
    got = guard.df_exchange_trace(mol, aux, dm, omega=omega, block_gb=0.002)
    assert abs(got - want) <= TRACE_ROUND_OFF * abs(want)


def test_the_trace_over_ranks_is_the_serial_one(formaldehyde_density):
    mol, dm = formaldehyde_density
    serial = guard.df_exchange_trace(mol, 'aug-cc-pvdz-ri', dm, omega=0.3)
    for size in (2, 3):
        got = run_simulated(lambda comm: guard.df_exchange_trace(
            mol, 'aug-cc-pvdz-ri', dm, omega=0.3, comm=comm), size)
        assert all(g == got[0] for g in got)
        assert abs(got[0] - serial) <= TRACE_ROUND_OFF * abs(serial)


def test_its_working_set_is_one_block_and_the_occupied_block(
        formaldehyde_density, monkeypatch):
    """The trace's numpy peak stays under the working set it is built from:
    an integral block and its copies on the way to (P|ab) (three blocks),
    the occupied block (naux, nocc, nocc) once (the metric's solve
    overwrites it), the metric and its factor; pyscf's DF K, which the guard
    used, does not (it holds the dense (naux, nao, nao)).

    The auxiliary molecule is built before the traced window and handed to
    both calls: pyscf parses the basis file each time it builds one, a fixed
    transient of the file (16.9 MB for -jkfit on Python 3.11, against the
    bound's 7 MB) that does not grow with the system and is not the working
    set measured here."""
    mol, dm = formaldehyde_density
    aux = 'aug-cc-pvdz-jkfit'
    block_gb = 0.002
    auxmol = df.make_auxmol(mol, aux)
    build = df.addons.make_auxmol

    def prebuilt(m, auxbasis=None, *a, **kw):
        if m is mol and auxbasis == aux and not a and not kw:
            return auxmol
        return build(m, auxbasis, *a, **kw)
    monkeypatch.setattr(df.addons, 'make_auxmol', prebuilt)
    naux = auxmol.nao_nr()
    nao, nocc = mol.nao_nr(), mol.nelectron // 2
    bound = (3 * block_gb * 1e9 + 8 * naux * nocc * nocc
             + 2 * 8 * naux * naux)
    _, peak = traced_peak(lambda: guard.df_exchange_trace(
        mol, aux, dm, block_gb=block_gb))
    assert peak < bound, (peak, bound)
    _, old = traced_peak(lambda: df.DF(mol, auxbasis=aux).get_jk(
        dm, hermi=1, with_j=False)[1])
    assert old > bound > 8 * naux * nocc * nocc
