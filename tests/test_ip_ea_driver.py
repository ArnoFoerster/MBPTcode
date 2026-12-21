"""The IP/EA driver (SingleReference.CC.drivers.ip_ea) gives the bits of the classes it drives, built by hand.

H2O/STO-3G, all electrons: IP- and EA-EOM-CCSDT on the host (restricted ground state and sector, EOMCC's eigenvector
following); the device route on numpy in place of CuPy, one rank (pyscf's RCCSDT, the device sector and the
distributed Davidson), its EA sector sliced too, and the whole EA sector refused when the device cannot hold it;
IP-UCC2 and IP-UCC3. Then the orbitals the driver picks, the sectors and methods it refuses, and the device route
against the host route (the same roots up to the ground-state tolerances). The UCC3 terms are generated here (pure
Python, about a minute). Driver and hand-built runs agree bit for bit at one thread; above it they agree to
EOM_ROOT_THREADED_SUM_TOL, since pyscf's threaded sums already move the integrals (`same_numbers`).
"""
import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerics.constants import EOM_ROOT_THREADED_SUM_TOL
from src.Base.numerics.numerics import CCSDTNumerics, Numerics
from src.Base.utils.parallel.threads import blas_threads, openmp_threads
from src.Base.utils.record_compat import IDENTITY_AT_DEFAULT_OMITTED
from src.CodeGeneration.ucc.generate import GenerateUCC
from src.SingleReference.CC.ccsdt.eom.ea_sliced import SlicedEASector
from src.SingleReference.CC.ccsdt.eom.eom import EOMCC
from src.SingleReference.CC.ccsdt.eom.ip_ea_device import DeviceEOMSector
from src.SingleReference.CC.ccsdt.eom.ip_ea_restricted import RestrictedGroundState
from src.SingleReference.CC.ccsdt.ground import device as rd
from src.SingleReference.CC.ccsdt.ground.device import DeviceRCCSDTGroundState
from src.SingleReference.CC.drivers import ip_ea
from src.SingleReference.CC.ucc.cache import UCCSpec
from src.SingleReference.CC.ucc.presets import ip_ucc_preset
from src.Solvers.distributed_davidson import DistributedDavidson
from src.Base.utils.parallel.collectives import collectives

#: device route vs host route, the same root (Ha): the two ground states stop at different tolerances
ROUTE_BAR = 1e-6
DEVICE = Numerics(ccsdt=CCSDTNumerics(device='gpu'))
SLICED = Numerics(ccsdt=CCSDTNumerics(device='gpu', ea_sliced=True))


@pytest.fixture(scope='module')
def water():
    return scf.RHF(gto.M(atom='O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587', basis='sto-3g', verbose=0)).run(
        conv_tol=1e-12)


@pytest.fixture
def stand_in(monkeypatch):
    """numpy in place of CuPy, with room for every sector."""
    if rd.MISSING_ROUTINES: pytest.skip('pyscf lacks rccsdt routines of the device route')  # noqa: E701
    monkeypatch.setattr(ip_ea, 'array_module', lambda device: np)
    monkeypatch.setattr(ip_ea, 'free_bytes', lambda xp: float('inf'))


def energies(record):
    return [r['energy'] for r in record['roots']]


def same_numbers(a, b):
    """Two runs of the same calls in one process: the same bits at one BLAS and OpenMP thread; above it within
    EOM_ROOT_THREADED_SUM_TOL, since pyscf adds threaded partial sums in the order the threads finish (H2O/STO-3G:
    the integrals already a few 1e-15 apart, the roots up to 2.6e-11 Ha at 4 threads)."""
    a, b = np.atleast_1d(np.asarray(a, float)), np.atleast_1d(np.asarray(b, float))
    if blas_threads() == 1 and openmp_threads() == 1:
        return np.array_equal(a, b)
    return a.shape == b.shape and float(np.max(np.abs(a - b))) <= EOM_ROOT_THREADED_SUM_TOL


@pytest.mark.parametrize('sector', ['ip', 'ea'])
def test_eom_ccsdt_on_the_host_is_the_hand_built_one(water, sector):
    run = ip_ea.ionization_energies if sector == 'ip' else ip_ea.electron_affinities
    record = run(water, 2, 'eom_ccsdt')
    gs = RestrictedGroundState.from_mf(water)
    eom = EOMCC(water, ground_state=gs)
    no = gs.ham.no
    targets = [no - 1, no - 2] if sector == 'ip' else [0, 1]
    sign = 1.0 if sector == 'ip' else -1.0
    hand = [sign * float(eom.kernel(sector, targets=[t]).omega[0]) for t in targets]
    assert same_numbers(energies(record), hand)
    assert [r['orbital'] for r in record['roots']] == ([no - 1, no - 2] if sector == 'ip' else [no, no + 1])
    assert same_numbers(record['e_ground'], gs.e_tot) and all(r['converged'] for r in record['roots'])
    assert all(r['weight_lead'] > 0.8 for r in record['roots'])


def device_hand(mf, sector, numerics, targets):
    gs = DeviceRCCSDTGroundState.from_mf(mf, numerics, xp=np)
    h = gs.ham
    t1, t2ab = gs.restricted_t1_t2ab()
    coll = collectives(xp=np)
    args = (h.f, h.g_abab, h.no, t1, t2ab, gs.t3_source(), gs.e_cc)
    out = []
    for t in targets:
        if numerics.ccsdt.ea_sliced:
            op = SlicedEASector(*args, xp=np, coll=coll)
            solver = DistributedDavidson(coll, op.layout.dim, local=op.local_rows())
        else:
            op = DeviceEOMSector(sector, *args, xp=np, coll=coll)
            solver = DistributedDavidson(coll, op.dim, matvec=op.matvec, diag=op.diagonal())
        e = float(solver.follow(t).e)
        out.append(e if sector == 'ip' else -e)
    return out, gs.e_tot


@pytest.mark.parametrize('sector, numerics', [('ip', DEVICE), ('ea', DEVICE), ('ea', SLICED)],
                         ids=['ip', 'ea', 'ea_sliced'])
def test_eom_ccsdt_on_the_device_is_the_hand_built_one(water, stand_in, sector, numerics):
    run = ip_ea.ionization_energies if sector == 'ip' else ip_ea.electron_affinities
    record = run(water, 2, 'eom_ccsdt', numerics=numerics)
    no = int(np.count_nonzero(water.mo_occ > 0))
    hand, e_ground = device_hand(water, sector, numerics, [no - 1, no - 2] if sector == 'ip' else [0, 1])
    assert same_numbers(energies(record), hand) and same_numbers(record['e_ground'], e_ground)
    assert record['settings']['device'] == 'gpu' and record['settings']['ea_sliced'] is numerics.ccsdt.ea_sliced


@pytest.mark.parametrize('sector', ['ip', 'ea'])
def test_the_device_route_finds_the_host_roots(water, stand_in, sector):
    run = ip_ea.ionization_energies if sector == 'ip' else ip_ea.electron_affinities
    host, device = run(water, 2, 'eom_ccsdt'), run(water, 2, 'eom_ccsdt', numerics=DEVICE)
    assert max(abs(a - b) for a, b in zip(energies(host), energies(device))) < ROUTE_BAR


def test_a_whole_ea_sector_the_device_cannot_hold_is_refused(water, monkeypatch):
    monkeypatch.setattr(ip_ea, 'array_module', lambda device: np)
    monkeypatch.setattr(ip_ea, 'free_bytes', lambda xp: 0.0)
    with pytest.raises(MemoryError, match='ea_sliced'):
        ip_ea.electron_affinities(water, 1, 'eom_ccsdt', numerics=DEVICE)


@pytest.mark.parametrize('name', ['ucc2', 'ucc3'])
def test_ip_ucc_is_the_hand_built_one(water, name):
    if name == 'ucc3':
        GenerateUCC(UCCSpec(rank=3, bch=4, kmax=3, spin='restricted', truncation='ucc3'), log=None)
    record = ip_ea.ionization_energies(water, 2, f'ip_{name}')
    solver = ip_ucc_preset(water, name)
    e_ground = solver.solve_ground()
    hand = [solver.principal_ip(h)[0] for h in (solver.homo(), solver.homo() - 1)]
    assert same_numbers(energies(record), hand) and same_numbers(record['e_ground'], e_ground)
    assert [r['orbital'] for r in record['roots']] == [solver.homo(), solver.homo() - 1]
    assert all(r['weight_orbital'] is None for r in record['roots'])


def test_named_orbitals_come_in_the_order_asked(water):
    record = ip_ea.ionization_energies(water, None, 'eom_ccsdt', orbitals=[2, 4])
    assert [r['orbital'] for r in record['roots']] == [2, 4]


@pytest.mark.parametrize('call, match', [
    (lambda mf: ip_ea.electron_affinities(mf, 1, 'ip_ucc2'), 'no EA sector'),
    (lambda mf: ip_ea.ionization_energies(mf, 1, 'eom_ccsd'), 'one of'),
    (lambda mf: ip_ea.ionization_energies(mf, 6, 'eom_ccsdt'), 'occupied'),
    (lambda mf: ip_ea.ionization_energies(mf, None, 'eom_ccsdt', orbitals=[5]), 'occupied'),
    (lambda mf: ip_ea.electron_affinities(mf, None, 'eom_ccsdt', orbitals=[4]), 'virtual'),
])
def test_what_the_driver_refuses(water, call, match):
    with pytest.raises(ValueError, match=match):
        call(water)


def test_the_sliced_sector_is_the_device_routes():
    with pytest.raises(ValueError, match="device='gpu'"):
        CCSDTNumerics(ea_sliced=True)
    with pytest.raises(ValueError, match='device'):
        CCSDTNumerics(device='tpu')


def test_the_defaults_leave_the_identity_as_it_was():
    """device and ea_sliced enter an identity only away from their defaults, so records written before them keep
    theirs."""
    assert {('ccsdt', 'device'), ('ccsdt', 'ea_sliced')} <= set(IDENTITY_AT_DEFAULT_OMITTED)
    assert DEVICE.identity() != Numerics().identity() != SLICED.identity() != DEVICE.identity()
