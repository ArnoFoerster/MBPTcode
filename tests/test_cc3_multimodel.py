"""Multimodel CC3 solvers (cc3.model): the quasi-Newton ground state on the CCSD-form Jacobian and the two-level
Davidson for the roots converge to the stored-triples reference (the same numbers as test_ee_cc3_df's), singlets and
triplets, in fewer triples passes than the single-model solvers of drivers.ee; the CCSD-form Jacobian they use is the
derivative of the CCSD residual (the ground-state step is a Newton step up to the triples' response), also on a
triplet driver, whose ground state is singlet-coupled.
"""
import numpy as np
import pytest
from pyscf import gto, lib, scf

from src.Base.numerics.constants import EE_CC3_MAX_SPACE, EE_CC3_ORACLE_GATE_TOL
from src.Base.numerics.numerics import Numerics
from src.SingleReference.CC.cc3 import model as mm
from src.SingleReference.CC.cc2.model import CC2
from src.SingleReference.CC.ccsd.model import CCSD
from src.SingleReference.CC.cc3.space import EESpace
from src.SingleReference.CC.ccsd.model import TERMS
from src.Solvers import diis as diis_module, gmres as gmres_module
from src.Solvers.gmres import gmres, gmres_cycles
from tests import cc3_single_model as single_model

WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'
TIGHT = Numerics().derive('reference ground states converged to 1e-10 Ha, small blocks',
                          cc3={'ground_conv_tol': 1e-10, 'vir_block': 3, 'occ_block': 2})
# test_ee_cc3_df.REFERENCE: CC3 ground state and the two lowest CC3 roots of each spin from the stored-triples code
CC3_ROOTS = {'singlet': [0.3114848381277762, 0.3939932666661119],
             'triplet': [0.28460927818949533, 0.36615194082039193]}


@pytest.fixture(scope='module')
def system():
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='weigend')
    mf.conv_tol = 1e-12
    mf.run()
    c, no = mf.mo_coeff, mol.nelectron // 2
    b = np.einsum('Qmn,mp,nq->Qpq', lib.unpack_tril(mf.with_df._cderi), c, c, optimize=True)
    return dict(h1=c.T @ mf.get_hcore() @ c, b=b, no=no, eps=mf.mo_energy)


def _driver(system, spin):
    return EESpace(system['h1'], system['b'], system['eps'], system['no'], spin, numerics=TIGHT)


@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
def test_ccsd_form_jacobian_is_the_residual_derivative(system, spin):
    """A0 dt = (Omega(t + h dt) - Omega(t - h dt)) / 2h of the CCSD residual, at singlet parity (the ground-state Jacobian)."""
    d = _driver(system, spin)
    CCSD(d).ground(start=True)
    t1, t2 = d.t1.copy(), d.t2ab.copy()
    dt1, dt2 = d.unpack(1e-3 * np.random.default_rng(1).standard_normal(d.packed_diagonal(1).size), 1)

    def omega(sign):
        d.set_amplitudes(t1 + sign * 1e-3 * dt1, t2 + sign * 1e-3 * dt2[1], False, 'ccsd')
        r2 = d.evaluate(TERMS['GS'][(2, 'abab')], d.hd, d.t2)
        r2 = 0.5 * (r2 + r2.transpose(1, 0, 3, 2))
        return d.evaluate(TERMS['GS'][(1, 'aa')], d.hd, d.t2), r2
    (p1, p2), (m1, m2) = omega(1), omega(-1)
    f2 = (p2 - m2) / 2e-3
    fd = d.pack((p1 - m1) / 2e-3, [f2 - f2.transpose(1, 0, 2, 3), f2], 1)
    d.set_amplitudes(t1, t2, False, 'ccsd')
    an = d.pack(*d.sd_rows(dt1, dt2, 1), 1)
    assert np.linalg.norm(fd - an) < 1e-9 * np.linalg.norm(an)


def test_gmres_solves_a_nonsymmetric_system():
    rng = np.random.default_rng(3)
    diag = np.linspace(1.0, 3.0, 40)
    a = np.diag(diag) + 0.05 * rng.standard_normal((40, 40))
    rhs = rng.standard_normal(40)
    x, n = gmres(lambda v: a @ v, rhs, diag, 1e-10, 40)
    assert np.linalg.norm(a @ x - rhs) <= 1e-9 * np.linalg.norm(rhs) and n < 40


def test_gmres_cycles_follow_solver_host_gb_and_the_free_memory_decides_where(system, monkeypatch):
    """The ground state's GMRES is sized like the root solver's subspaces: at most the asked cycles while its 2 x
    cycles + 1 Krylov vectors and what its caller holds beside them (held_gb, a DIIS history) fit the cc3 section's
    solver_host_gb, whatever memory the job has free; that memory (host_budget_gb) decides only whether they are in
    host memory or in a mapped file (the same bits); the figures compared are logged. The CC3 ground state's steps
    count its DIIS history."""
    n = 40
    vec = 8.0 * n / 1e9
    num = Numerics().derive('a solver budget of 21 vectors', cc3={'solver_host_gb': 21 * vec})
    assert gmres_cycles(60, n, num) == 10 and gmres_cycles(4, n, num) == 4
    assert gmres_cycles(60, n, num, held_gb=10 * vec) == 5 and gmres_cycles(60, n, num, held_gb=30 * vec) == 1
    rng = np.random.default_rng(3)
    diag = np.linspace(1.0, 3.0, n)
    a = np.diag(diag) + 0.05 * rng.standard_normal((n, n))
    rhs = rng.standard_normal(n)
    lines, got = [], []
    for budget in (1.0, 1e-12):
        monkeypatch.setattr(gmres_module, 'host_budget_gb', lambda budget=budget: budget)
        got.append(gmres(lambda v: a @ v, rhs, diag, 1e-14, 60, num, log=lines.append))
    assert got[0][1] == got[1][1] == 10 and np.array_equal(got[0][0], got[1][0])
    assert lines[0].startswith('GMRES: 10 of 60 cycles, 21 vectors') and lines[0].endswith('in memory')
    assert 'in a file of' in lines[1]
    held, step = [], mm.gmres

    def spy(*args, **kwargs):
        held.append(kwargs['held_gb'])
        return step(*args, **kwargs)
    monkeypatch.setattr(mm, 'gmres', spy)
    # the DIIS history in host memory whatever the machine has free (it is then counted as held)
    for module in (gmres_module, diis_module):
        monkeypatch.setattr(module, 'host_budget_gb', lambda: 1.0)
    d = _driver(system, 'singlet')
    CC2(d).ground()
    CCSD(d).ground(start=True)
    mm.CC3(d).ground()
    size = d.t1.size + d.t2ab.size
    assert held and all(x == 2.0 * TIGHT.cc3.diis_space * 8.0 * size / 1e9 for x in held)


@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
def test_multimodel_cc3_equals_reference_in_fewer_passes(system, spin):
    """Ground state (on a driver of either spin) and the two lowest roots = the single-model solvers and the
    stored-triples reference; fewer triples passes for both."""
    d = _driver(system, spin)
    CC2(d).ground()
    starts = [(r['omega'], r['r1'], r['r2']) for r in CC2(d).roots(2)]
    CCSD(d).ground(start=True)
    t1, t2 = d.t1.copy(), d.t2ab.copy()
    single = mm.SolverStats()
    d.count_passes(single)
    e_single = single_model.solve_ground_cc3(d)
    ground_single = single.passes
    roots_single = [r['omega'] for r in single_model.solve_cc3(d, starts)]
    new = mm.SolverStats()
    m = _driver(system, spin)
    m.count_passes(new)
    m.set_amplitudes(t1, t2, False, 'ccsd')
    e_new = mm.CC3(m, new).ground()
    ground_passes = new.passes
    roots_new = [r['omega'] for r in mm.CC3(m, new).roots(starts)]
    assert abs(e_new - e_single) < EE_CC3_ORACLE_GATE_TOL
    assert np.max(np.abs(np.array(roots_new) - CC3_ROOTS[spin])) < EE_CC3_ORACLE_GATE_TOL
    assert np.max(np.abs(np.array(roots_single) - CC3_ROOTS[spin])) < EE_CC3_ORACLE_GATE_TOL
    assert ground_passes < ground_single and new.passes - ground_passes < single.passes - ground_single


def test_solver_spaces_sizes_follow_the_fixed_budget_and_the_free_memory_decides_where(monkeypatch):
    """The CC3 root solver keeps EE_CC3_MAX_SPACE outer and MM_INNER_MAX_SPACE inner vectors while their rows (2 +
    EE_CC3_FOLD_ORDERS per outer vector, 2 per inner one) and the work vectors fit EE_CC3_SOLVER_HOST_GB; past that
    smaller spaces within it (MM_INNER_PER_OUTER inner per outer vector, at least MM_OUTER_MIN_SPACE outer and 3 more
    inner than outer ones), and below that the smallest spaces. The sizes do not depend on the memory the job has free
    (they would then differ from node to node); that memory, host_budget_gb, decides only whether the chosen spaces
    are in host memory or in a mapped file, and a budget at or below zero is a file."""
    from src.Base.numerics.constants import (EE_CC3_FOLD_ORDERS, EE_CC3_MAX_SPACE, EE_CC3_SOLVER_HOST_GB,
                                             MM_INNER_MAX_SPACE, MM_OUTER_MIN_SPACE, MM_SOLVER_WORK_VECTORS)
    assert mm.outer_rows() == 2 + EE_CC3_FOLD_ORDERS
    for budget, where in ((EE_CC3_SOLVER_HOST_GB, None), (400.0, None), (1e-9, 'file'), (-22.0, 'file')):
        monkeypatch.setattr(mm, 'host_budget_gb', lambda budget=budget: budget)
        outer, inner, store = mm.solver_spaces(10 ** 6)
        assert (outer, inner) == (EE_CC3_MAX_SPACE, MM_INNER_MAX_SPACE) and (store is None) == (where is None)
    # a vector of 0.8 GB: the reduced sizes of the fixed 140 GB
    size = 10 ** 8
    sizes = set()
    for budget in (400.0, EE_CC3_SOLVER_HOST_GB, 5.0, -22.0):
        monkeypatch.setattr(mm, 'host_budget_gb', lambda budget=budget: budget)
        outer, inner, store = mm.solver_spaces(size)
        sizes.add((outer, inner))
        assert MM_OUTER_MIN_SPACE <= outer < EE_CC3_MAX_SPACE and inner >= outer + 3
        rows = mm.outer_rows() * (outer + 1) + 2 * (inner + 2) + MM_SOLVER_WORK_VECTORS
        assert rows * 8.0 * size <= EE_CC3_SOLVER_HOST_GB * 1e9
        assert (store is None) == (rows * 8.0 * size <= max(budget, 0.0) * 1e9)
    assert len(sizes) == 1
    monkeypatch.setattr(mm, 'host_budget_gb', lambda: EE_CC3_SOLVER_HOST_GB)
    outer, inner, store = mm.solver_spaces(10 ** 11)
    assert (outer, inner) == (MM_OUTER_MIN_SPACE, MM_OUTER_MIN_SPACE + 3) and store is not None


@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
def test_capped_subspaces_give_the_same_roots(system, spin, monkeypatch):
    """With the smallest subspaces (MM_OUTER_MIN_SPACE outer vectors, thick restarts, a compressed inner space of 3 more
    vectors) the CC3 roots are the uncapped ones (stored-triples reference) within the root tolerance's reach."""
    from src.Base.numerics.constants import MM_OUTER_MIN_SPACE
    d = _driver(system, spin)
    CC2(d).ground()
    starts = [(r['omega'], r['r1'], r['r2']) for r in CC2(d).roots(2)]
    CCSD(d).ground(start=True)
    t1, t2 = d.t1.copy(), d.t2ab.copy()
    out = []
    for capped in (False, True):
        if capped:
            monkeypatch.setattr(mm, 'solver_spaces', lambda size, numerics=None: (MM_OUTER_MIN_SPACE, MM_OUTER_MIN_SPACE + 3, None))
        m = _driver(system, spin)
        m.set_amplitudes(t1, t2, False, 'ccsd')
        stats = mm.SolverStats()
        mm.CC3(m, stats).ground()
        out.append(([r['omega'] for r in mm.CC3(m, stats).roots(starts)], stats))
    (full, s_full), (small, s_small) = out
    assert s_small.spaces == (MM_OUTER_MIN_SPACE, MM_OUTER_MIN_SPACE + 3, False)
    assert np.max(np.abs(np.array(small) - full)) < 1e-9
    assert np.max(np.abs(np.array(small) - CC3_ROOTS[spin])) < EE_CC3_ORACLE_GATE_TOL


def test_rows_in_a_file_hold_the_same_values(tmp_path):
    """Rows with a store directory: a memory-mapped file there, the same values as in host memory through append
    (past the first capacity), rows[i], view and replace."""
    from src.Solvers.rows import Rows
    rng = np.random.default_rng(5)
    xs = rng.standard_normal((7, 3, 11))
    mem, disk = Rows(2), Rows(2, str(tmp_path))
    for x in xs:
        mem.append(x)
        disk.append(x)
    assert isinstance(disk.data, np.memmap) and not isinstance(mem.data, np.memmap)
    assert len(disk) == 7 and np.array_equal(disk.view(), xs) and np.array_equal(disk[3], xs[3])
    assert np.array_equal(disk[-1], xs[-1])
    with pytest.raises(IndexError):
        disk[7]
    disk.replace(xs[:4][::-1].copy())
    assert len(disk) == 4 and np.array_equal(disk.view(), xs[:4][::-1])


@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
def test_solver_subspaces_in_a_file_give_the_same_states(system, spin, monkeypatch):
    """With the host budget below one subspace every solver keeps its subspace in a mapped file (the CC3 ground
    state's GMRES, the CC3 root solver with its smallest spaces, the EOM-CCSD Davidson): the same CC3 ground state
    and roots (stored-triples reference; the roots against the same spaces in host memory) and EOM-CCSD roots as in
    host memory."""
    from src.Base.numerics.constants import MM_OUTER_MIN_SPACE
    from src.SingleReference.CC.ccsd import kernel as ccsd_kernel
    from src.Solvers import diis, folded_davidson, gmres as krylov, rows
    d = _driver(system, spin)
    CC2(d).ground()
    starts = [(r['omega'], r['r1'], r['r2']) for r in CC2(d).roots(2)]
    CCSD(d).ground(start=True)
    t1, t2 = d.t1.copy(), d.t2ab.copy()
    eom_mem = [r['omega'] for r in CCSD(d).roots(starts)]
    m = _driver(system, spin)
    m.set_amplitudes(t1, t2, False, 'ccsd')
    e_mem = mm.CC3(m, mm.SolverStats()).ground()
    monkeypatch.setattr(mm, 'solver_spaces', lambda size, numerics=None: (MM_OUTER_MIN_SPACE, MM_OUTER_MIN_SPACE + 3, None))
    roots_mem = [r['omega'] for r in mm.CC3(m, mm.SolverStats()).roots(starts)]
    # the same smallest spaces, now in a mapped file: a budget of 1e-9 GB sends the subspaces to a file
    monkeypatch.setattr(mm, 'solver_spaces', lambda size, numerics=None: (MM_OUTER_MIN_SPACE, MM_OUTER_MIN_SPACE + 3,
                                                                          rows.diis_directory()))
    # the test sets its own budget: every module that reads host_budget_gb sees 1e-9 GB, whatever PYSCF_MAX_MEMORY or
    # the node's free memory is
    for module in (mm, folded_davidson, krylov, diis, ccsd_kernel):
        monkeypatch.setattr(module, 'host_budget_gb', lambda: 1e-9)
    files = []
    array = rows.Rows._array
    monkeypatch.setattr(rows.Rows, '_array',
                        lambda self, n, shape: files.append(self.store) or array(self, n, shape))
    d.set_amplitudes(t1, t2, False, 'ccsd')
    eom_disk = [r['omega'] for r in CCSD(d).roots(starts)]
    m = _driver(system, spin)
    m.set_amplitudes(t1, t2, False, 'ccsd')
    e_disk = mm.CC3(m, mm.SolverStats()).ground()
    roots_disk = [r['omega'] for r in mm.CC3(m, mm.SolverStats()).roots(starts)]
    assert files and all(f is not None for f in files)
    assert np.max(np.abs(np.array(eom_disk) - eom_mem)) < 1e-10
    assert abs(e_disk - e_mem) < 1e-10
    assert np.max(np.abs(np.array(roots_disk) - roots_mem)) < 1e-10
    assert np.max(np.abs(np.array(roots_disk) - CC3_ROOTS[spin])) < EE_CC3_ORACLE_GATE_TOL


def test_add_all_keeps_the_inner_space_the_loop_of_adds_makes():
    """InnerSpace.add_all (vectors already in the space skipped after one product with U) gives the span and the A0
    images of the loop of add calls, for vectors in, partly in and outside the space."""
    rng = np.random.default_rng(7)
    n = 40
    a0 = rng.standard_normal((n, n))
    first = rng.standard_normal((5, n))
    vectors = np.vstack([first[:3], first[1] * 2.0 + first[4] * 0.5, rng.standard_normal((2, n)), first[0] - first[2]])
    images = vectors @ a0.T
    spaces = []
    for batched in (False, True):
        space = mm.InnerSpace(lambda v: a0 @ v, max_space=30, outer=EE_CC3_MAX_SPACE)
        for v in first:
            space.add(v)
        if batched:
            space.add_all(vectors, images)
        else:
            for v, a in zip(vectors, images):
                space.add(v, a)
        spaces.append(space)
    loop, fast = spaces
    assert len(loop.u) == len(fast.u) == 7
    u, au = fast.u.view(), fast.au.view()
    assert np.max(np.abs(u @ u.T - np.eye(len(u)))) < 1e-12
    assert np.max(np.abs(au - u @ a0.T)) < 1e-12
    assert np.max(np.abs(loop.u.view() - u)) < 1e-12


def test_inner_model_root_threads_give_the_same_bits(monkeypatch):
    """The inner model root's element-wise vector steps (and InnerSpace.add's) split over 1 and 3 threads, every vector
    above the threshold, give the same bits: the root, the step and the inner space it leaves."""
    from src.SingleReference.CC.dfbase import hamiltonian as df_cc_evaluator
    monkeypatch.setattr(df_cc_evaluator, 'DF_CC_THREADED_ELEMENTS', 1)
    rng = np.random.default_rng(2)
    n, m = 600, 5
    diag = 1.0 + rng.random(n)
    coupling = 1e-2 * rng.standard_normal((n, n))

    def apply(v):
        return diag * v + coupling @ v
    vm = np.linalg.qr(rng.standard_normal((n, m)))[0].T.copy()
    am = np.array([apply(v) for v in vm])
    sm = am + 1e-2 * rng.standard_normal((m, n))
    fm = 1e-3 * rng.standard_normal((m, 2, n))
    x = vm[0] + 0.1 * vm[1]
    starts = rng.standard_normal((4, n))
    out = {}
    for threads in (1, 3):
        monkeypatch.setattr(df_cc_evaluator, 'budget', lambda threads=threads: threads)
        inner = mm.InnerSpace(apply, max_space=12, outer=EE_CC3_MAX_SPACE)
        for v in starts:
            inner.add(v)
        w, xm = mm._inner_model_root(inner, 1, vm, sm, fm, am, 0.5, 0.5, x / np.linalg.norm(x), diag, [], 1e-10,
                                     mm.SolverStats(), Numerics().cc3)
        out[threads] = (np.array([w]), xm, inner.u.view().copy(), inner.au.view().copy(), inner.h0.copy())
    assert all(np.array_equal(a, b) for a, b in zip(out[1], out[3]))


CH2O = 'C 0 0 -0.6; O 0 0 0.6; H 0 0.93 -1.18; H 0 -0.93 -1.18'


@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
def test_a_smaller_solver_host_gb_gives_smaller_spaces_and_the_same_roots(spin, monkeypatch):
    """The cc3 section's solver_host_gb sizes the root solver's subspaces (the default is EE_CC3_SOLVER_HOST_GB):
    a smaller one gives smaller outer and inner spaces, in host memory when the job has the room, and the same CH2O CC3 ground
    state and roots (within 1e-8 eV; the roots are accepted on the CC3 residual), the default's spaces being the
    section's max_space and inner_max_space."""
    from src.Base.numerics.constants import EE_CC3_SOLVER_HOST_GB, MM_OUTER_MIN_SPACE
    from src.Base.numerics.constants import HARTREE_TO_EV
    mol = gto.M(atom=CH2O, basis='6-31g', verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='weigend')
    mf.conv_tol = 1e-12
    mf.run()
    c, no = mf.mo_coeff, mol.nelectron // 2
    b = np.einsum('Qmn,mp,nq->Qpq', lib.unpack_tril(mf.with_df._cderi), c, c, optimize=True)
    h1 = c.T @ mf.get_hcore() @ c
    assert Numerics().cc3.solver_host_gb == EE_CC3_SOLVER_HOST_GB
    # the job's free memory (what places the spaces, host memory or a file) is the test's own: ample
    monkeypatch.setattr(mm, 'host_budget_gb', lambda: EE_CC3_SOLVER_HOST_GB)
    out = {}
    for gb in (EE_CC3_SOLVER_HOST_GB, 0.012):
        num = TIGHT if gb == EE_CC3_SOLVER_HOST_GB else TIGHT.derive('a solver host budget', cc3={'solver_host_gb': gb})
        d = EESpace(h1, b, mf.mo_energy, no, spin, numerics=num)
        CC2(d).ground()
        starts = [(r['omega'], r['r1'], r['r2']) for r in CC2(d).roots(2)]
        CCSD(d).ground(start=True)
        t1, t2 = d.t1.copy(), d.t2ab.copy()
        m = EESpace(h1, b, mf.mo_energy, no, spin, numerics=num)
        m.set_amplitudes(t1, t2, False, 'ccsd')
        stats = mm.SolverStats()
        e = mm.CC3(m, stats).ground()
        out[gb] = (e, [r['omega'] for r in mm.CC3(m, stats).roots(starts)], stats.spaces)
    (e_full, w_full, s_full), (e_small, w_small, s_small) = out[EE_CC3_SOLVER_HOST_GB], out[0.012]
    assert s_full[:2] == (Numerics().cc3.max_space, Numerics().cc3.inner_max_space)
    assert MM_OUTER_MIN_SPACE <= s_small[0] < s_full[0] and s_small[1] < s_full[1] and not s_small[2]
    assert abs(e_small - e_full) * HARTREE_TO_EV < 1e-8
    assert np.max(np.abs(np.array(w_small) - w_full)) * HARTREE_TO_EV < 1e-8
