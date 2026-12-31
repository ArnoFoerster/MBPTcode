"""The checkpoint store of a photophysics run: one directory, one record per
stage.

    <root>/<system>/<environment>/
        s0, hess, vert, s1, t1, rate          the stage records
        s1_walked, s1_progress, ...           inside a stage (`stages`)
        s0.xyz, s1.xyz, t1.xyz                the minima, for a reader

Each record is written atomically (`record_io.write_record`: a JSON tree
beside an .npz of its arrays, read back to the bit) and carries

    stamp        what the record is a function of: the declaration's fields
                 that stage reads, the grids by name AND content, the span
                 (`stages.Stamps`), and their sha256 under 'identity'
    provenance   the commit of the checkout, the BLAS and its threads, the
                 host, the ranks, the time
    medium       the continuum the environment names, resolved: both
                 dielectric constants and the cavity convention
                 (`src.environments.medium`), None in the gas phase; the
                 environment in the stamp already fixes it

A record is READ only under the stamp it was written with: another stamp
refuses the run (`StoreRefused`), since every later stage would build on a
record of another surface. A stamp whose scf sections still name the retired
fields at the values they always held is that stamp without them
(`stamp_as_read`). The provenance is recorded and not compared: a
resume on another commit or BLAS is allowed and visible.

Under ranks the store reads the communicator of the enclosing
`distributed(comm)` block: rank 0 alone touches the disk, to write and to read
or look, and what it finds or raises is broadcast: every rank holds the same
record whatever its view of the filesystem, no rank reads a file that rank 0
is replacing, and a write that fails on rank 0 (a full disk, a quota) raises on
every rank instead of leaving the others waiting. Every call of `has`, `names`, `held`,
`read`, `reusable`, `update`, `write`, `write_xyz`, `set_aside` and `workdir`
is therefore collective: every rank makes it. The stages themselves hold no
communicator.
"""
import datetime
import functools
import json
import os
import pathlib
import pickle
import platform

import numpy as np

from src.Base.numerics.constants import BOHR_TO_ANGSTROM
from src.Base.utils.record_compat import (S0_MINIMUM, retired_dropped, s0_minimum_absent,
                                          saddle_check_dropped,
                                          span_by_pyscf)
from src.Base.utils.record_io import git_commit, read_record, record_hash, write_record
from src.Base.utils.parallel.mpi_grid import broadcast, current_comm, is_root, n_ranks
from src.Base.utils.parallel.threads import blas_libraries
from src.environments.medium import parse as parse_medium


class StoreRefused(RuntimeError):
    """A record written under another stamp than the reader's."""


@functools.lru_cache(maxsize=1)
def commit():
    """The checkout's commit (`git_commit`), asked once per process."""
    return git_commit()


def provenance():
    """Where and on what a record was computed: not part of the stamp."""
    return {'commit': commit(), 'blas': blas_libraries(),
            'host': platform.node(), 'ranks': n_ranks(),
            'slurm_job': os.environ.get('SLURM_JOB_ID'),
            'written': datetime.datetime.now().isoformat(timespec='seconds')}


def stamp_as_read(stamp):
    """The held `stamp` as the current code writes it: the retired fields
    (`record_compat.NUMERICS_RETIRED`) at the values they always held left out,
    a span counted at pyscf's own cut read as MBPTcode's
    (`record_compat.span_by_pyscf`), and its identity hashed again; a retired
    field at another value refuses. A stamp that names neither is returned as
    it is."""
    bare = {k: v for k, v in stamp.items() if k != 'identity'}
    try:
        now = span_by_pyscf(retired_dropped(bare))
    except ValueError as exc:
        raise StoreRefused(str(exc)) from exc
    if now == bare:
        return stamp
    return dict(now, identity=record_hash(now))


def _sync(path):
    """Force the file or directory `path` to stable storage."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _sync_record(path):
    """The record at `path` and the arrays file it names, then their
    directory, forced to stable storage."""
    path = pathlib.Path(path)
    for name in (path.name, json.loads(path.read_text())['arrays']):
        _sync(path.with_name(name))
    _sync(path.parent)


def on_root(act):
    """`act()` made on rank 0 alone of the enclosing distribution, and its
    value, or the exception it raised, on every rank: what the disk shows is
    one fact, however each rank's view of the filesystem is cached or
    delayed, and a write that fails there fails everywhere. The broadcast is
    the synchronization: no rank returns before rank 0 has finished."""
    comm = current_comm()
    if comm is None:
        return act()
    verdict = raised = None
    if is_root():
        try:
            verdict = ('value', act())
        except Exception as exc:
            raised = exc
            verdict = ('raised', _sendable(exc))
    kind, got = broadcast(verdict, comm)
    if raised is not None:
        raise raised
    if kind == 'raised':
        raise got
    return got


class Store:
    """One run's records (module docstring). `root` is the directory the
    caller names; the run's own directory is root/<system>/<environment>
    (`Store.at`: a directory of its own)."""

    def __init__(self, root, declaration):
        medium = None if declaration.gas else parse_medium(declaration.environment)
        self._open(pathlib.Path(root) / declaration.system.name
                   / declaration.environment_dir,
                   None if medium is None else medium.record())

    @classmethod
    def at(cls, directory, medium=None):
        """A store whose records are in `directory` itself, outside a
        declaration's layout (the solvated driver's walk progress), each
        carrying `medium` (a medium's record, or None)."""
        store = cls.__new__(cls)
        store._open(pathlib.Path(directory), medium)
        return store

    def _open(self, directory, medium):
        """Hold `directory` (made by rank 0) and the `medium` every record
        carries."""
        self.dir = directory.resolve()
        self.medium = medium
        self.on_root(lambda: self.dir.mkdir(parents=True, exist_ok=True))

    # ------------------------------------------------------------ ranks
    @property
    def root_rank(self):
        """Whether this rank writes (rank 0, or no distribution)."""
        return is_root()

    @staticmethod
    def barrier():
        """Wait for every rank of the distribution."""
        comm = current_comm()
        if comm is None:
            return
        if hasattr(comm, 'Barrier'):
            comm.Barrier()
        else:                   # a simulated communicator has no Barrier
            comm.allgather(None)

    # ------------------------------------------------------------- paths
    def path(self, name):
        """The file of record `name` (a stage record is name.json)."""
        return self.dir / (name if '.' in name else f'{name}.json')

    @staticmethod
    def on_root(act):
        """`on_root(act)`, the module's."""
        return on_root(act)

    def has(self, name):
        """Whether record `name` is in the store."""
        return self.on_root(lambda: self.path(name).exists())

    def names(self):
        """Every file in the run's directory, sorted."""
        return self.on_root(lambda: sorted(p.name for p in self.dir.iterdir())
                            if self.dir.is_dir() else [])

    # ----------------------------------------------------------- records
    def s0_minimum(self):
        """The identity of the S0 minimum this store holds: the hash of its s0
        record's geometry (`coords_bohr`), what every later stage is computed
        from; None before the s0 stage has written it."""
        if not self.has('s0'):
            return None
        record = self.held('s0')['record']
        if 'coords_bohr' not in record:
            # an s0 record that keeps no geometry: the record itself
            return record_hash(record)
        return record_hash(np.asarray(record['coords_bohr'], float))

    def resolved(self, stamp):
        """`stamp` with every `s0_minimum` that names this store's S0 minimum
        (`record_compat.S0_MINIMUM`) set to its identity (`s0_minimum`)."""
        found = []

        def walk(tree):
            if not isinstance(tree, dict):
                return tree
            out = {}
            for key, value in tree.items():
                if key == 's0_minimum' and value == S0_MINIMUM:
                    if not found:
                        found.append(self.s0_minimum())
                    out[key] = found[0]
                else:
                    out[key] = walk(value)
            return out
        return walk(stamp)

    def write(self, name, record, stamp):
        """`record` under `name`, stamped with `stamp` and the provenance;
        rank 0 writes, every rank waits for it."""
        stamp = self.resolved(stamp)

        def act():
            write_record(self.path(name), {
                'stamp': dict(stamp, identity=record_hash(stamp)),
                'provenance': provenance(), 'medium': self.medium,
                'record': record})
            _sync_record(self.path(name))
        self.on_root(act)

    def held(self, name):
        """The whole stored tree of `name`: stamp, provenance, record."""
        return self.on_root(lambda: read_record(self.path(name)))

    def read(self, name, stamp):
        """The record `name` written under `stamp`; another stamp refuses."""
        held = self.held(name)
        stamp = self.resolved(stamp)
        want = dict(stamp, identity=record_hash(stamp))
        try:
            was = stamp_as_read(held['stamp'])
        except StoreRefused as exc:
            raise StoreRefused(f'{self.path(name)}: {exc}') from exc
        # a stamp written before stages named their S0 minimum reads as the
        # store's own (record_compat.s0_minimum_absent); an S1 walk record
        # stamped with the saddle check reads without it
        # (record_compat.saddle_check_dropped)
        bare = {k: v for k, v in was.items() if k != 'identity'}
        filled = saddle_check_dropped(s0_minimum_absent(bare, stamp), stamp)
        if filled != bare:
            was = dict(filled, identity=record_hash(filled))
        if was != want:
            differ = sorted(k for k in set(was) | set(want)
                            if was.get(k) != want.get(k)
                            and k != 'identity')
            raise StoreRefused(
                f'{self.path(name)} was computed under another declaration '
                f'(differs in {differ}): it belongs to another surface. Point '
                f'the store at a fresh directory, or declare what it used '
                f'(a walk takes the walk recipe unless it names another: a '
                f'store written without it resumes under --recipe none and '
                f'the options it was written with).')
        return held['record']

    def reusable(self, name, stamp):
        """Whether `name` is on disk for THIS declaration; on disk under
        another stamp refuses (`read`)."""
        if not self.has(name):
            return False
        self.read(name, stamp)
        return True

    def update(self, name, stamp, **fields):
        """Record `name` with `fields` set, written again under its stamp."""
        record = dict(self.read(name, stamp), **fields)
        self.write(name, record, stamp)
        return record

    # ------------------------------------------------------------ others
    def write_xyz(self, name, mol, comment):
        """`mol` as an xyz file in Angstrom, for a reader."""
        def act():
            lines = [str(mol.natm), comment]
            for ia, c in enumerate(mol.atom_coords() * BOHR_TO_ANGSTROM):
                lines.append(f'{mol.atom_pure_symbol(ia):2s} {c[0]:20.14f} '
                             f'{c[1]:20.14f} {c[2]:20.14f}')
            path = self.path(name)
            tmp = path.with_name(path.name + '.tmp')
            tmp.write_text('\n'.join(lines) + '\n')
            _sync(tmp)
            os.replace(tmp, path)
            _sync(path.parent)
        self.on_root(act)

    def set_aside(self, names, under):
        """Move the files and directories `names` of the run's directory
        into its subdirectory `under` (made by rank 0, every rank waits),
        where the store no longer finds them: nothing is deleted. A name
        given twice (a saddle check's 'hess_s1' belongs to the walk's stage
        and to the Hessian's) is moved once. Returns the names moved."""
        def act():
            moved = [n for n in dict.fromkeys(names) if (self.dir / n).exists()]
            if moved:
                target = self.dir / under
                target.mkdir(parents=True, exist_ok=True)
                for n in moved:
                    os.replace(self.dir / n, target / n)
                _sync(self.dir)
            return moved
        return self.on_root(act)

    def drop(self, names):
        """Remove the files `names` of the run's directory (rank 0, every
        rank waits): working files a record replaced, such as the
        checkpoints of a stage's loops once its record is written
        (`stages.Run.loop_checkpoints`). Returns the names removed."""
        def act():
            gone = [n for n in names if (self.dir / n).is_file()]
            for n in gone:
                (self.dir / n).unlink()
            if gone:
                _sync(self.dir)
            return gone
        return self.on_root(act)

    def workdir(self, name):
        """A subdirectory for a program's own files (geomeTRIC's, a force
        cache), made by rank 0; its path on every rank."""
        path = self.dir / name
        self.on_root(lambda: path.mkdir(exist_ok=True))
        return path


def _sendable(exc):
    """`exc` itself if it can be sent to the other ranks, else a RuntimeError
    that names it: an exception that cannot be pickled would fail the
    broadcast on rank 0 and leave the others waiting."""
    try:
        pickle.dumps(exc)
    except Exception:
        return RuntimeError(f'rank 0 raised {type(exc).__name__}: {exc}')
    return exc
