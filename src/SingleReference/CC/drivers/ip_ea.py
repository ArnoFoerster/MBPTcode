"""Ionization energies and electron affinities of a closed-shell molecule by coupled cluster: the driver of
IP/EA-EOM-CCSDT and of IP-UCC2 and IP-UCC3 (ionization_energies, electron_affinities).

Every method runs the same steps: its own integrals and ground state, its IP or EA sector, then one root per
orbital, the principal root of that orbital (the root of largest weight on its 1h or 1p determinant, by eigenvector
following), and a record. With no orbitals named, the orbitals are the `nstates` highest occupied ones (IP) or the
`nstates` lowest virtual ones (EA), so every method answers for the same orbitals and the numbers compare.

The methods:
  - 'eom_ccsdt': closed-shell IP- or EA-EOM-CCSDT on spin blocks, where Numerics.ccsdt.device says:
    'cpu' the restricted CCSDT ground state and sector (ccsdt.eom.ip_ea_restricted, through ccsdt.eom.eom.EOMCC);
    'gpu' pyscf's RCCSDT on CuPy (ccsdt.ground.device) and the device sector (ccsdt.eom.ip_ea_device), its roots by
    the distributed Davidson (Solvers.distributed_davidson) over the ranks of `comm`; with Numerics.ccsdt.ea_sliced
    the EA sector holds its 3p2h block sliced over the ranks (ccsdt.eom.ea_sliced). A whole EA sector that does not
    fit the device is refused, never switched to the sliced one, so the bits do not depend on the machine;
  - 'ip_ucc2', 'ip_ucc3': IP-UCC2 and IP-UCC3 (ucc.presets); IP only: electron_affinities refuses them.

Each method takes its settings from `numerics` (ccsdt for the device ground state, ucc for IP-UCC), the solvers
their own defaults otherwise. All electrons are correlated.

    from pyscf import gto, scf
    from src.SingleReference.CC.drivers.ip_ea import ionization_energies
    mf = scf.RHF(gto.M(atom='O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587', basis='sto-3g')).run()
    record = ionization_energies(mf, 2, 'eom_ccsdt')
    print(record['roots'][0]['energy_ev'])          # the first IP, eV
"""
from dataclasses import asdict

import numpy as np

from src.Base.numerical_flags import collecting, gathered
from src.Base.numerics.constants import EOM_DEVICE_EA_DENSE_BLOCKS, HARTREE_TO_EV
from src.Base.numerics.numerics import numerics_or_default
from src.Base.utils.parallel.collectives import collectives
from src.SingleReference.CC.ccsdt.eom.ea_sliced import SlicedEASector
from src.SingleReference.CC.ccsdt.eom.eom import EOMCC
from src.SingleReference.CC.ccsdt.eom.ip_ea_device import DeviceEOMSector
from src.SingleReference.CC.ccsdt.eom.ip_ea_restricted import RestrictedGroundState
from src.SingleReference.CC.ccsdt.ground.device import DeviceRCCSDTGroundState
from src.SingleReference.CC.dfbase.checkpoint import Checkpoint
from src.SingleReference.CC.dfbase.device import array_module, free_bytes
from src.SingleReference.CC.ucc.presets import ip_ucc_preset
from src.Solvers.distributed_davidson import DistributedDavidson

SECTORS = ('ip', 'ea')
# the methods of each sector
METHODS = {'ip': ('eom_ccsdt', 'ip_ucc2', 'ip_ucc3'), 'ea': ('eom_ccsdt',)}


def ionization_energies(mf, nstates, method, orbitals=None, numerics=None, checkpoint=None, comm=None):
    """IP = E(N-1) - E(N) of the principal root of each orbital (module docstring): `orbitals`, occupied orbital
    indices of the mean field, else the `nstates` highest occupied ones, highest first. method: one of
    METHODS['ip']. comm: an mpi4py communicator over which the device route ('eom_ccsdt' on device 'gpu') spreads
    (one rank per device; every rank calls this together); the other routes run on one rank. checkpoint: a directory
    where every finished root is kept, so a stopped run solves its ground state again and resumes after its last
    finished root. Returns the record (sector_record)."""
    return _run('ip', mf, nstates, method, orbitals, numerics, checkpoint, comm)


def electron_affinities(mf, nstates, method, orbitals=None, numerics=None, checkpoint=None, comm=None):
    """EA = E(N) - E(N+1) of the principal root of each orbital: `orbitals`, virtual orbital indices of the mean
    field (counted from 0, so the lowest virtual is the number of occupied orbitals), else the `nstates` lowest
    virtual ones, lowest first. method: one of METHODS['ea']; arguments and record as ionization_energies."""
    return _run('ea', mf, nstates, method, orbitals, numerics, checkpoint, comm)


def sector_record(sector, method, roots, e_ground, settings, flags):
    """{'sector', 'method', 'e_ground' (the ground state's total energy, Ha), 'settings', 'numerical_flags', 'roots'}:
    one row per orbital, in the order asked, with 'orbital' (its index in the mean field), 'energy' (the IP or EA, Ha;
    positive for a bound ion), 'energy_ev', 'weight_lead' (on the 1h or 1p space), 'weight_orbital' (on the orbital's
    own determinant; None where the method does not give it) and 'converged'."""
    return dict(sector=sector, method=method, e_ground=float(e_ground), settings=settings, numerical_flags=flags,
                roots=[dict(r, energy_ev=r['energy'] * HARTREE_TO_EV) for r in roots])


def default_orbitals(sector, nocc, nmo, nstates):
    """The `nstates` highest occupied (IP, highest first) or lowest virtual (EA, lowest first) orbitals, refused when
    the mean field has fewer."""
    count = nocc if sector == 'ip' else nmo - nocc
    if not 0 < nstates <= count:
        kind = 'occupied' if sector == 'ip' else 'virtual'
        raise ValueError(f'nstates={nstates!r}: between 1 and the {count} {kind} orbitals')
    return list(range(nocc - 1, nocc - 1 - nstates, -1)) if sector == 'ip' else list(range(nocc, nocc + nstates))


def _run(sector, mf, nstates, method, orbitals, numerics, checkpoint, comm):
    if method not in METHODS[sector]:
        raise ValueError(f'{sector.upper()} method {method!r}: one of {METHODS[sector]}'
                         + ('; IP-UCC has no EA sector' if sector == 'ea' and method in METHODS['ip'] else ''))
    numerics = numerics_or_default(numerics)
    nocc, nvir = _correlated(mf)
    nmo = nocc + nvir
    if orbitals is None:
        orbitals = default_orbitals(sector, nocc, nmo, nstates)
    orbitals = [int(p) for p in orbitals]
    lo, hi = (0, nocc) if sector == 'ip' else (nocc, nmo)
    bad = [p for p in orbitals if not lo <= p < hi]
    if bad:
        raise ValueError(f"orbitals {bad} are not {'occupied' if sector == 'ip' else 'virtual'} orbitals "
                         f'({lo} .. {hi - 1})')
    device = method == 'eom_ccsdt' and numerics.ccsdt.device == 'gpu'
    if not device and comm is not None and comm.Get_size() > 1:
        raise ValueError(f'{method} on device {numerics.ccsdt.device!r} runs on one rank; comm spreads the device '
                         "route only (Numerics.ccsdt.device='gpu')")
    ckpt = Checkpoint(checkpoint, dict(sector=sector, method=method, nocc=nocc, nmo=nmo, settings=_settings(
        method, numerics)), np.append(mf.mo_energy, mf.e_tot))
    flags = []
    with collecting(flags):
        if method == 'eom_ccsdt':
            run = _DeviceEOMCCSDT(mf, sector, numerics, comm) if device else _RestrictedEOMCCSDT(mf, sector, numerics)
        else:
            run = _IPUCC(mf, method[3:], numerics)
        roots = [ckpt.stage(f'{sector}_{method}_{p}', lambda p=p: run.root(p - lo)) for p in orbitals]
        for p, r in zip(orbitals, roots):
            r['orbital'] = p
    return sector_record(sector, method, roots, run.e_ground, _settings(method, numerics), gathered(flags))


def _settings(method, numerics):
    """The numerics section the method reads, as a dict."""
    return asdict(numerics.ccsdt if method == 'eom_ccsdt' else numerics.ucc)


def _row(sector, omega, converged, weight_lead, weight_orbital):
    """A root row: the sector's eigenvalue omega = E(N-1) - E(N) (IP) or E(N+1) - E(N) (EA) as the IP or EA."""
    return dict(energy=float(omega if sector == 'ip' else -omega), converged=bool(converged),
                weight_lead=float(weight_lead),
                weight_orbital=None if weight_orbital is None else float(weight_orbital))


class _RestrictedEOMCCSDT:
    """IP/EA-EOM-CCSDT on the host: the restricted ground state and sector, roots by EOMCC's eigenvector following."""

    def __init__(self, mf, sector, numerics):
        self.sector, self.gs = sector, RestrictedGroundState.from_mf(mf, numerics)
        self.eom, self.e_ground = EOMCC(mf, ground_state=self.gs, numerics=numerics), self.gs.e_tot

    def root(self, target):
        res = self.eom.kernel(self.sector, targets=[target])
        return _row(self.sector, res.omega[0], res.conv[0], res.weight_lead[0], res.weight_target[0])


class _DeviceEOMCCSDT:
    """IP/EA-EOM-CCSDT on the device: pyscf's RCCSDT on the array module of Numerics.ccsdt.device, the device sector
    (or the sliced EA sector), roots by the distributed Davidson over the ranks of comm."""

    def __init__(self, mf, sector, numerics, comm):
        xp = array_module(numerics.ccsdt.device)
        self.sector, self.sliced = sector, sector == 'ea' and numerics.ccsdt.ea_sliced
        self.coll = collectives(comm, xp=xp)
        no, nv = _correlated(mf)
        if sector == 'ea' and not self.sliced:
            need = EOM_DEVICE_EA_DENSE_BLOCKS * nv ** 3 * no ** 2 * 8
            room = free_bytes(xp)
            if need > room:
                raise MemoryError(f'the whole EA-EOM-CCSDT sector holds {EOM_DEVICE_EA_DENSE_BLOCKS} unpacked 3p2h '
                                  f'blocks, {need / 1e9:.1f} GB, and the device can give {room / 1e9:.1f} GB: set '
                                  'Numerics.ccsdt.ea_sliced=True to slice the 3p2h block over the ranks')
        gs = DeviceRCCSDTGroundState.from_mf(mf, numerics, xp=xp, comm=comm)
        h = gs.ham
        t1, t2ab = gs.restricted_t1_t2ab()
        args = (h.f, h.g_abab, h.no, t1, t2ab, gs.t3_source(), gs.e_cc)
        if self.sliced:
            self.op = SlicedEASector(*args, xp=xp, coll=self.coll)
        else:
            self.op = DeviceEOMSector(sector, *args, xp=xp, coll=self.coll)
        self.e_ground = gs.e_tot

    def root(self, target):
        if self.sliced:
            solver = DistributedDavidson(self.coll, self.op.layout.dim, local=self.op.local_rows())
        else:
            solver = DistributedDavidson(self.coll, self.op.dim, matvec=self.op.matvec, diag=self.op.diagonal())
        found = solver.follow(target)
        lead, own = solver.weights(found.x, target, self.op.n1)
        return _row(self.sector, found.e, found.converged, lead, own)


class _IPUCC:
    """IP-UCC2 or IP-UCC3 (ucc.presets): the ground state, then the principal root of each hole."""

    def __init__(self, mf, name, numerics):
        self.solver = ip_ucc_preset(mf, name, numerics=numerics)
        self.e_ground = self.solver.solve_ground()

    def root(self, hole):
        ip, _, z = self.solver.principal_ip(hole)
        return _row('ip', ip, self.solver.roots[hole]['converged'], z, None)


def _correlated(mf):
    """(occupied, virtual) orbitals of the mean field."""
    no = int(np.count_nonzero(mf.mo_occ > 0))
    return no, len(mf.mo_occ) - no
