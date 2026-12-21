"""CC2 excitation energies and, on top, CCSDR(3), CC3 or other named methods for one molecule (density-fitted,
frozen core).

The correlation treatment uses an RI auxiliary basis (default: the basis' MP2-fit set) for every two-electron
integral and the SCF orbital energies for the Fock operator: the bare core Hamiltonian is h = diag(eps) - G_RI, so
the zeroth-order Fock matrix is exactly the canonical SCF one (as in RI-CC2). Frozen core: the 1s shells of Li-Ne and
the 1s-2p shells of Na-Ar, all-electron when --frozen-core none.

CC2 always runs in the full virtual space. With --fno the methods beyond CC2 are increments from frozen
natural virtuals: w = w_CC2(full) + [w(FNO) - w_CC2(FNO)]. A large-basis CC2 plus a small-basis increment (CC3 in
cc-pVDZ, say) combines two records by state.

With --mpi (under srun/mpirun) the triples batches are spread over the ranks; everything else is replicated and
rank 0 alone prints and writes. One rank per NUMA domain with its BLAS threads filling the domain is the intended
layout (each rank holds the DF factors, the doubles and, for CC3, the Davidson subspace). With --device gpu the
triples passes, CCSD and EOM-CCSD run on a CUDA device through CuPy, one device per rank (srun --gpus-per-task=1) or
several ranks per device under CUDA MPS.

With --record the run also writes, per method beyond CC2, the vertical-energy record of one point of a CC2 rate
table (--point R0, S1 or T1; schema RECORD_SCHEMA, read by the rate layer's photophysics.vertical_layer): the
geometry run (atomic numbers, Bohr, its sha256), the setting, the CC2 and the method's frequencies per state
('S1', 'T1', ...) and E_0 = E_SCF + E_c per level, all in Hartree. E_0 of a method is that of the ground state its
frequencies pair with (RECORD_GROUND: none beyond CC2 for t_cc2 and t_ccsd, CCSD for eom_ccsd, CCSD(T) for ccsdr3,
CC3 for cc3); a level the run has not solved (CCSD(T): none here) is left out, and the rate layer refuses such a
record. --record takes the methods of RECORD_GROUND (not mlcc3). Without --record the output is unchanged.

Example (from any directory):
    python tools/ee_cc3/run_cc2_triples.py --xyz benzene.xyz --basis cc-pvdz --nroots 2 --method ccsdr3,cc3 \\
        --fno 1e-5 --out b.json
    python tools/ee_cc3/run_cc2_triples.py --xyz S1.xyz --basis aug-cc-pvdz --nroots 3 --method t_cc2,cc3 \\
        --out s1.json --record 's1.{method}.record.json' --point S1
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np
from pyscf import df, gto, lib, scf

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT)

from src.Base.numerics.constants import (EE_CC3_RES_TOL, EE_CC3_ROOT_RES_TOL, FNO_OCCUPATION_THRESHOLD,  # noqa: E402
                                         HARTREE_TO_EV, MLCC3_CUT_CCSD, MLCC3_CUT_T3)
from src.Base.numerics.numerics import Numerics  # noqa: E402
from src.Base.utils.parallel.mpi_grid import abort_on_exception, distributed, grid_comm, lockstep  # noqa: E402
from src.Base.utils.record_io import code_id  # noqa: E402
from src.SingleReference.CC.mlcc.multilevel import triples_virtual_density  # noqa: E402
from src.SingleReference.CC.drivers.ee import METHODS, excitation_energies, refuse_methods  # noqa: E402

CORE_ORBITALS = {0: 0, 1: 1, 2: 5}  # by row index of the element: H-He none, Li-Ne 1s, Na-Ar 1s2s2p


def method_list(text):
    """--method: comma-separated names of METHODS; a missing or unknown name is refused with the choices."""
    try:
        return refuse_methods([m.strip() for m in text.split(',') if m.strip()])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def trace_cut(text):
    """--cut-ccsd / --cut-t3: a fraction of a density trace between 0 and 1, or 'none' (every orbital)."""
    if text.strip().lower() == 'none':
        return None
    value = float(text)
    if not 0.0 < value < 1.0:
        raise argparse.ArgumentTypeError(f'{text}: a fraction between 0 and 1, or none')
    return value


def frozen_core(mol):
    rows = [0 if z <= 2 else 1 if z <= 10 else 2 for z in mol.atom_charges()]
    return sum(CORE_ORBITALS[r] for r in rows)


def ri_factors(mol, mf, ncore, auxbasis):
    """Active-space MO DF factors B[Q,p,q] = (pq|Q) J^-1/2 of the RI basis. PySCF keeps the AO factors in memory or,
    when they exceed its max_memory (mol.max_memory, PYSCF_MAX_MEMORY; 4000 MB by default), in a file: those are
    read and transformed in blocks of auxiliary functions (the in-memory case transforms them at once, as before)."""
    aux = df.DF(mol, auxbasis=auxbasis).build()
    c = mf.mo_coeff[:, ncore:]
    if isinstance(aux._cderi, np.ndarray):
        return np.einsum('Qmn,mp,nq->Qpq', lib.unpack_tril(aux._cderi), c, c, optimize=True)
    b = np.empty((aux.get_naoaux(), c.shape[1], c.shape[1]))
    q0 = 0
    for block in aux.loop():
        q1 = q0 + block.shape[0]
        b[q0:q1] = np.einsum('Qmn,mp,nq->Qpq', lib.unpack_tril(block), c, c, optimize=True)
        q0 = q1
    if q0 != b.shape[0]:
        raise RuntimeError(f'ri_factors: read {q0} of {b.shape[0]} auxiliary functions from '
                           f'{getattr(aux._cderi, "name", aux._cderi)}')
    return b


RECORD_SCHEMA = 'mbptcode.vertical_energy_record/1'
#: method -> (its frequency key in a row, the ground level its frequencies pair with; None: CC2's, no increment)
RECORD_GROUND = {'t_cc2': ('corrected_omega', None), 't_ccsd': ('corrected_omega', None),
                 'eom_ccsd': ('ccsd_omega', 'ccsd'), 'ccsdr3': ('ccsdr3_omega', 'ccsd(t)'),
                 'cc3': ('cc3_omega', 'cc3')}
#: decimals of a Bohr the geometry hash rounds to (VERTICAL_LAYER_HASH_DECIMALS of the rate layer)
RECORD_HASH_DECIMALS = 8


def geometry_sha256(atoms, coords_bohr):
    """sha256 of the atomic numbers (int64) and the coordinates (Bohr, float64, rounded to RECORD_HASH_DECIMALS):
    the same digest as photophysics.vertical_layer.geometry_sha256."""
    z = np.asarray(atoms, dtype=np.int64)
    x = np.round(np.asarray(coords_bohr, dtype=np.float64), RECORD_HASH_DECIMALS) + 0.0
    return hashlib.sha256(z.tobytes() + x.tobytes()).hexdigest()


def vertical_records(result, spins, methods, point, mol, setting):
    """{method: record} of the vertical layer for every method beyond CC2 in `methods` (module docstring), from
    excitation_energies' `result`; `setting` holds basis, auxbasis, ncore, charge, nroots, relax, fno, fno_size,
    numerics, commit, e_scf and the run's host, ranks and time."""
    letter = {'singlet': 'S', 'triplet': 'T'}
    atoms, coords = [int(z) for z in mol.atom_charges()], mol.atom_coords()
    e_scf, ground = setting['e_scf'], result['ground']
    cc2 = {f'{letter[s]}{n + 1}': float(r['omega']) for s in spins for n, r in enumerate(result[s])}
    out = {}
    for method in sorted(set(methods) - {'cc2'}):
        key, level = RECORD_GROUND[method]
        e0 = {'cc2': e_scf + ground['cc2']}
        if level is not None and level in ground:
            e0['method'] = e_scf + ground[level]
        out[method] = dict(
            schema=RECORD_SCHEMA, method=method, point=point, atoms=atoms, coords_bohr=coords.tolist(),
            geometry_sha256=geometry_sha256(atoms, coords), spins=list(spins), e0=e0, ground_level=level or 'cc2',
            omega={'cc2': cc2, 'method': {f'{letter[s]}{n + 1}': float(r[key]) for s in spins
                                          for n, r in enumerate(result[s])}},
            numerical_flags=result['numerical_flags'], **setting)
    return out


def code_commit():
    """The code's commit (`record_io.code_id`, with the digest of an edited tree), else the COMMIT file a job
    writes next to an extracted `git archive`."""
    code = code_id(ROOT)
    if code != 'unknown':
        return code
    path = os.path.join(ROOT, 'COMMIT')
    return open(path).read().strip() if os.path.exists(path) else 'unknown'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--xyz', required=True, help='xyz file (Angstrom)')
    ap.add_argument('--basis', default='cc-pvdz')
    ap.add_argument('--auxbasis', default=None, help='RI basis of the correlation integrals (default MP2-fit)')
    ap.add_argument('--charge', type=int, default=0)
    ap.add_argument('--frozen-core', default='standard', choices=('standard', 'none'))
    ap.add_argument('--nroots', type=int, default=2)
    ap.add_argument('--spins', default='singlet,triplet')
    ap.add_argument('--method', required=True, type=method_list, metavar=','.join(METHODS),
                    help='methods on top of CC2, comma-separated: cc2 (CC2 alone), eom_ccsd, cc3, and the '
                         'approximations to CC3 ccsdr3 (CCSDR(3)), mlcc3 (multilevel CC3-in-CCSD-in-CC2, spaces '
                         'set by --cut-ccsd and --cut-t3) and t_cc2 or t_ccsd (triples correction on the CC2 states '
                         'at those ground-state amplitudes)')
    ap.add_argument('--cut-ccsd', type=trace_cut, default=MLCC3_CUT_CCSD,
                    help=f'mlcc3: the CCSD space keeps the CC2 natural orbitals holding 1 - cut of their density '
                         f'trace (default {MLCC3_CUT_CCSD}; none: every orbital)')
    ap.add_argument('--cut-t3', type=trace_cut, default=MLCC3_CUT_T3,
                    help=f'mlcc3: the triples space keeps the virtuals of the T(CC2) triples density holding 1 - cut '
                         f'of its trace inside the CCSD space, and every occupied orbital of it (default '
                         f'{MLCC3_CUT_T3}; none: every CCSD virtual)')
    ap.add_argument('--t3-densities', default=None,
                    help='mlcc3: the <out>.triples_densities.npz of a t_cc2 run of the same molecule, basis and '
                         'frozen core (its singlet T(CC2) densities pick the triples virtuals); absent or not '
                         'usable (another orbital gauge, see cc3_multilevel.usable_density): computed by a T(CC2) '
                         'pass of this run')
    ap.add_argument('--relax', type=int, default=0,
                    help='approximation: Jacobi steps of the CC2 doubles in the CCSD-form doubles rows before '
                         't_cc2 / t_ccsd')
    ap.add_argument('--vir-block', type=int, default=None)
    ap.add_argument('--occ-block', type=int, default=None)
    ap.add_argument('--device', default='cpu', choices=('cpu', 'gpu'),
                    help='where the triples passes, CCSD and EOM-CCSD run (gpu: CuPy on a CUDA device, one device per MPI '
                         'rank or several ranks per device under CUDA MPS; the CC2 products run there too while their '
                         'arrays fit, the SCF stays on the host)')
    ap.add_argument('--fno', type=float, default=None,
                    help=f'approximation: frozen natural virtuals for the increments beyond CC2: occupation cut (e.g. '
                         f'{FNO_OCCUPATION_THRESHOLD}); default: full virtual space')
    ap.add_argument('--fno-fraction', type=float, default=None,
                    help='approximation: or the kept fraction of the virtuals')
    ap.add_argument('--root-residual', type=float, default=EE_CC3_RES_TOL,
                    help=f'residual norm at which EOM-CCSD and CC3 roots are accepted (default {EE_CC3_RES_TOL}); '
                         f'{EE_CC3_ROOT_RES_TOL} saves about a quarter of the CC3 triples passes and moves the roots '
                         'by up to about 1e-7 Ha, an approximation')
    ap.add_argument('--mpi', action='store_true', help='spread the triples batches over MPI ranks')
    ap.add_argument('--ranks', type=int, default=None,
                    help='refuse to run unless MPI reports exactly this many ranks (srun without the right --mpi '
                         'plugin starts independent serial copies)')
    ap.add_argument('--checkpoint', default=None,
                    help='directory for finished stages; a rerun with the same directory resumes after the last one')
    ap.add_argument('--device-doubles', default='auto', choices=('auto', 'device', 'host'),
                    help="with --device gpu: keep the doubles on the device, in host memory (slices copied as the "
                         "triples read them), or 'auto' (host when they would not fit)")
    ap.add_argument('--ints', default=None,
                    help='npz of the SCF (orbital energies, MO DF factors, SCF energy): read if it exists (no SCF '
                         'here; the molecule, basis, auxiliary basis and frozen core must match), else written after '
                         'the SCF. A CPU run and a later GPU run that resume one --checkpoint share it (another SCF '
                         'has other orbital phases, which the checkpoint refuses)')
    ap.add_argument('--triples-densities', action='store_true',
                    help='also write the singlet states\' triples densities of their triples corrections '
                         '(ground-state T3, right and left triples; for picking a triples space) to '
                         '<out>.triples_densities.npz; the frequencies are the same to the last bit')
    ap.add_argument('--out', required=True)
    ap.add_argument('--record', default=None,
                    help='also write the vertical-energy record of each method beyond CC2 to this path (with '
                         '{method} in it when more than one method is asked)')
    ap.add_argument('--point', default=None, choices=('R0', 'S1', 'T1'),
                    help='the CC2 rate-table point this geometry is (required with --record)')
    args = ap.parse_args()
    if args.record is not None:
        beyond = sorted(set(args.method) - {'cc2'})
        if args.point is None:
            ap.error('--record needs --point R0, S1 or T1')
        if not beyond:
            ap.error('--record needs a method beyond cc2')
        if set(beyond) - set(RECORD_GROUND):
            ap.error(f'--record takes {sorted(RECORD_GROUND)}, not {sorted(set(beyond) - set(RECORD_GROUND))}')
        if len(beyond) > 1 and '{method}' not in args.record:
            ap.error(f'--record must hold {{method}} for the methods {beyond}')
    elif args.point is not None:
        ap.error('--point belongs to --record')

    comm, rank, size = grid_comm() if args.mpi else (None, 0, 1)
    if args.ranks is not None and size != args.ranks:
        sys.exit(f'run_cc2_triples: MPI reports {size} ranks, --ranks asks for {args.ranks}; not running')
    say = print if rank == 0 else (lambda *a, **k: None)
    t0 = time.time()
    mol = gto.M(atom=args.xyz, basis=args.basis, charge=args.charge, verbose=0)
    auxbasis = args.auxbasis or df.make_auxbasis(mol, mp2fit=True)
    ncore = frozen_core(mol) if args.frozen_core == 'standard' else 0
    no = mol.nelectron // 2 - ncore
    if args.ints and os.path.exists(args.ints):
        b, eps, e_scf = read_ints(args.ints, mol, args.basis, auxbasis, ncore)
        mo_vir = None   # no SCF here: no AO coefficients (density files are then read in gauge 'assumed')
    else:
        mf = scf.RHF(mol).density_fit().run(conv_tol=1e-10)
        eps, e_scf = mf.mo_energy[ncore:], float(mf.e_tot)
        b = ri_factors(mol, mf, ncore, auxbasis)
        mo_vir = mf.mo_coeff[:, ncore + no:ncore + len(eps)]
    # each rank ran its own SCF: rank 0's orbitals (energies and DF factors) on every rank
    b, eps = lockstep((b, eps), comm)
    if args.ints and not os.path.exists(args.ints) and rank == 0:
        write_ints(args.ints, mol, args.basis, auxbasis, ncore, b, eps, e_scf)
    t_setup = time.time() - t0
    say(f'{args.xyz}: {args.basis}, {no} active occ, {len(eps) - no} vir, naux {b.shape[0]} '
          f'(setup {t_setup:.0f} s)', flush=True)
    rec = dict(xyz=os.path.abspath(args.xyz), basis=args.basis, auxbasis=str(auxbasis), ncore=ncore, no=no,
               nv=len(eps) - no, naux=int(b.shape[0]), methods=sorted(args.method),
               e_scf=e_scf, ints=None if args.ints is None else os.path.abspath(args.ints),
               commit=code_commit(),
               host=platform.node(), fno=args.fno, fno_fraction=args.fno_fraction, relax=args.relax,
               ranks=1 if comm is None else comm.Get_size(), states={})
    numerics = Numerics(cc3={'fno_threshold': args.fno, 'fno_fraction': args.fno_fraction,
                             'root_residual_tol': args.root_residual, 'vir_block': args.vir_block,
                             'occ_block': args.occ_block, 'device': args.device,
                             'device_doubles': args.device_doubles, 'mlcc3_cut_ccsd': args.cut_ccsd,
                             'mlcc3_cut_t3': args.cut_t3})
    rec['numerics'] = numerics.to_record()
    if args.device == 'gpu':
        # every rank's device (one per rank under srun --gpus-per-task=1): the record shows which ranks shared one
        from src.SingleReference.CC.dfbase.device import device_identity   # noqa: PLC0415 -- needs CuPy
        mine = dict(rank=rank, host=platform.node(), **device_identity())
        rec['devices'] = comm.allgather(mine) if comm is not None else [mine]
        for entry in rec['devices']:
            say('  device: ' + '  '.join(f'{k} {v}' for k, v in entry.items()), flush=True)
    # every rank runs the drivers; the triples kernel spreads its batches over the region's communicator
    with distributed(comm), abort_on_exception(comm):
        spins = args.spins.split(',')
        given = None
        if 'mlcc3' in args.method:
            nv = len(eps) - no
            given = read_triples_density(args.t3_densities, eps, no, mo_vir,
                                         mol.intor('int1e_ovlp'))
            # each rank's own SCF orbitals map the file's: rank 0's map on every rank
            given = lockstep(given, comm)
            rec['mlcc3'] = dict(cut_ccsd=args.cut_ccsd, cut_t3=args.cut_t3, t3_densities=None if given is None
                                else os.path.abspath(args.t3_densities), t3_density_gauge=None if given is None
                                else given['gauge'])
        result = excitation_energies(b, eps, no, spins, args.nroots, args.method, relax=args.relax,
                                     triples_density=given, verbose=rank == 0, numerics=numerics, checkpoint=args.checkpoint,
                                     triples_densities=args.triples_densities)
        dens = pop_triples_densities(result, spins) if args.triples_densities else None
        rec['numerical_flags'] = result['numerical_flags']
        for entry in result['numerical_flags']:
            say(f"  FLAG {entry['flag']}: {entry['message']}", flush=True)
        for spin in spins:
            # frequencies, the triples part of the corrections and CCSDR(3)'s ground-state T3 feedback in eV,
            # times in s
            rec['states'][spin] = [{k: v * HARTREE_TO_EV if k.endswith(('omega', '_triples', '_feedback')) else v
                                    for k, v in r.items()} for r in result[spin]]
            for r in rec['states'][spin]:
                say(f"  {spin}: " + '  '.join(f'{k} {v:.4f} eV' for k, v in r.items() if k.endswith('omega')),
                    flush=True)
        if {'singlet', 'triplet'} <= set(spins):
            s1, t1 = rec['states']['singlet'][0], rec['states']['triplet'][0]
            rec['gap_s1_t1_eV'] = {k: s1[k] - t1[k] for k in s1 if k.endswith('omega')}
            say('  S1 - T1: ' + '  '.join(f'{k} {v:.4f} eV' for k, v in rec['gap_s1_t1_eV'].items()), flush=True)
    rec['time_total_s'] = time.time() - t0
    if rank == 0:
        if dens is not None:
            rec['triples_densities'] = write_triples_densities(args.out, dens, eps, no, mo_vir)
        with open(args.out, 'w') as fh:
            json.dump(rec, fh, indent=1)
        if args.record is not None:
            fno = (None if args.fno is None and args.fno_fraction is None
                   else {'fno_threshold': args.fno, 'fno_fraction': args.fno_fraction})
            setting = dict(basis=args.basis, auxbasis=str(auxbasis), ncore=ncore, charge=args.charge,
                           nroots=args.nroots, relax=args.relax, fno=fno,
                           fno_size=result[spins[0]][0].get('nv_fno'), numerics=rec['numerics'],
                           commit=rec['commit'], host=rec['host'], ranks=rec['ranks'], e_scf=rec['e_scf'],
                           time_total_s=rec['time_total_s'])
            for method, record in vertical_records(result, spins, args.method, args.point, mol, setting).items():
                with open(args.record.replace('{method}', method), 'w') as fh:
                    json.dump(record, fh, indent=1)


def _ints_identity(mol, basis, auxbasis, ncore):
    """What an --ints file must match; a per-element basis dict by sorted element (pyscf's make_auxbasis builds it
    in set order, which differs between processes)."""
    def text(x):
        return json.dumps(dict(sorted(x.items())) if isinstance(x, dict) else x, default=str)
    return dict(basis=text(basis), auxbasis=text(auxbasis), ncore=int(ncore), charge=int(mol.charge),
                elements=' '.join(mol.atom_symbol(i) for i in range(mol.natm)))


def write_ints(path, mol, basis, auxbasis, ncore, b, eps, e_scf):
    """The SCF of a run (--ints): MO DF factors b, orbital energies, SCF energy, the coordinates (Bohr) and what
    identifies the molecule and basis; through a temporary file, so a reader sees the whole file or none."""
    tmp = path + '.tmp.npz'
    np.savez(tmp, b=b, eps=np.asarray(eps), e_scf=e_scf, coords=mol.atom_coords(),
             identity=json.dumps(_ints_identity(mol, basis, auxbasis, ncore)))
    os.replace(tmp, path)


def read_ints(path, mol, basis, auxbasis, ncore):
    """(b, eps, e_scf) of a file write_ints wrote, refused when its molecule, basis, auxiliary basis or frozen core
    differ from this run's (coordinates to 1e-8 Bohr)."""
    z = np.load(path, allow_pickle=False)
    kept, here = json.loads(str(z['identity'])), _ints_identity(mol, basis, auxbasis, ncore)
    if kept != here or z['coords'].shape != mol.atom_coords().shape or \
            np.max(np.abs(z['coords'] - mol.atom_coords())) > 1e-8:
        raise ValueError(f'--ints {path}: written for another molecule or setting ({kept}), this run is {here}')
    return z['b'], z['eps'], float(z['e_scf'])


def pop_triples_densities(result, spins):
    """{array name: array} of the triples densities in the rows (taken out of them, so the rows stay JSON): per
    state '<spin>_<n>_<method>_<part>' (part ground, right, left) and 'basis', the virtuals of their basis in the
    canonical ones (absent: canonical)."""
    out = {}
    basis = result.pop('triples_density_basis', None)
    if basis is not None:
        out['basis'] = basis
    for spin in spins:
        for n, row in enumerate(result[spin]):
            for key in [k for k in row if k.endswith('_triples_densities')]:
                for part, x in row.pop(key).items():
                    out[f'{spin}_{n}_{key[:-len("_triples_densities")]}_{part}'] = x
    return out


def write_triples_densities(out, dens, eps, no, mo_vir):
    """Write the densities (pop_triples_densities), the orbital energies and the AO coefficients of the active
    canonical virtuals ('mo_vir': another run maps the densities to its own orbitals through them, whatever their
    signs) to <out>.triples_densities.npz; returns the record entry (file name and the array names)."""
    path = out + '.triples_densities.npz'
    coeffs = {} if mo_vir is None else {'mo_vir': np.asarray(mo_vir)}   # None: a run that read --ints
    np.savez(path, eps=np.asarray(eps), no=no, **coeffs, **dens)
    return dict(file=os.path.basename(path), arrays=sorted(dens))


def read_triples_density(path, eps, no, mo_vir, ovlp):
    """The T(CC2) triples density of a t_cc2 run's --triples-densities file for mlcc3 (excitation_energies'
    triples_density), None when there is no file: the ground-state part once and each singlet state's right and
    left parts (method 'corrected'), each scaled to unit trace (mlcc.multilevel.triples_virtual_density), in the
    file's virtual basis ('basis': its frozen natural virtuals, else its canonical virtuals); that basis in this
    run's canonical virtuals through both runs' AO coefficients (gauge 'ao') when the file holds them ('mo_vir'),
    else taken as the file's own canonical virtuals (gauge 'assumed', checked against this run's frozen natural
    virtuals before use). A file of other orbital energies or another occupied count is refused."""
    if path is None or not os.path.exists(path):
        return None
    with np.load(path) as f:
        if int(f['no']) != no or f['eps'].shape != np.shape(eps) or np.max(np.abs(f['eps'] - eps)) > 1e-6:
            raise ValueError(f'{path}: its orbital energies or occupied count are not this run\'s (another molecule, '
                             'basis or frozen core)')
        states = sorted({int(k.split('_')[1]) for k in f.files if k.startswith('singlet_') and '_corrected_' in k})
        if not states:
            raise ValueError(f'{path}: no singlet T(CC2) triples densities (singlet_<n>_corrected_<part>)')
        parts = [f[f'singlet_{states[0]}_corrected_ground']] + [f[f'singlet_{n}_corrected_{part}'] for n in states
                                                                  for part in ('right', 'left')]
        basis = f['basis'] if 'basis' in f.files else None
        gauge = 'assumed'
        if 'mo_vir' in f.files and mo_vir is not None:   # None: this run read --ints (no AO coefficients)
            # the file's canonical virtuals in this run's: C_mine^T S C_file
            t = np.asarray(mo_vir).T @ ovlp @ f['mo_vir']
            basis, gauge = (t if basis is None else t @ basis), 'ao'
    return dict(density=triples_virtual_density(parts), basis=basis, gauge=gauge)


if __name__ == '__main__':
    main()
