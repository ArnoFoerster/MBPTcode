"""Finished stages of the DF EE-CC3 driver (drivers.ee.excitation_energies) kept in a directory, so a run stopped by
the wall clock resumes after its last finished stage (Checkpoint), with the run's identity and the orbital gauge of
each space checked before any stage is read back."""
import json
import os
import pickle

import numpy as np

from src.Base.numerical_flags import collecting, gathered
from src.Base.numerics.constants import (EE_CC3_CHECKPOINT_GAUGE_SEED, EE_CC3_CHECKPOINT_GAUGE_TOL,
                                         EE_CC3_CHECKPOINT_MATCH_TOL)
from src.Base.utils.parallel.mpi_grid import broadcast, current_comm


class Checkpoint:
    """Finished stages of excitation_energies as pickles in a directory (None: no checkpoint).

    The directory holds the run's identity in meta.json: a key (sizes, the auxiliary basis size, spins, roots,
    relaxation, every cc3 setting but the layout) that must be equal, and a fingerprint (the orbital energies and
    the norm of each auxiliary function's factor block, both unchanged by orbital sign flips) that must agree to
    EE_CC3_CHECKPOINT_MATCH_TOL. A directory of another run, or a meta.json of another format (one written before
    the gauge check below among them), is refused. The stored amplitudes and vectors hold the signs of the orbitals
    and their rotation inside degenerate shells, which another node's mean field may change without moving the
    fingerprint: gauge(space, b) keeps the image of each orbital space's factors (orbital_gauge, in
    gauge_<space>.npy, before any stage of that space) and refuses the directory when a resume's orbitals differ in
    sign or rotation.
    A CPU run and a later GPU run that share a directory therefore share one SCF (run_cc2_triples.py --ints).

    Ranks: rank 0 reads, compares and writes (through a temporary file and os.replace); its verdict, the stages it
    reads and any failure to write reach every rank by broadcast, so every rank reads or computes the same stage
    (a rank that read while others compute would leave their collectives). The directory need only exist on
    rank 0. Once a stage raises a numerical flag, neither it nor any later stage is kept (they may start from its
    last iterate), so a resume solves them again and flags them again."""

    def __init__(self, path, key, fingerprint):
        self.path, self.comm, self.flagged = path, current_comm(), False
        self.rank = self.comm.Get_rank() if self.comm is not None else 0
        if path is None:
            return
        # numpy scalars in the settings are written as the Python numbers they hold
        key = json.loads(json.dumps(key, default=lambda x: x.item()))
        self._agree(self._open, key, [float(x) for x in fingerprint])

    def _agree(self, fn, *args):
        """fn(*args) on rank 0; its result, or its error as the same ValueError, on every rank."""
        out = None
        if self.rank == 0:
            try:
                out = ('ok', fn(*args))
            except Exception as exc:                 # noqa: BLE001 -- every rank raises it below
                out = ('error', f'checkpoint {self.path}: {type(exc).__name__}: {exc}')
        status, value = broadcast(out, self.comm)
        if status == 'error':
            raise ValueError(value)
        return value

    def _open(self, key, fingerprint):
        meta_file = os.path.join(self.path, 'meta.json')
        if os.path.exists(meta_file):
            with open(meta_file) as fh:
                kept = json.load(fh)
            if not isinstance(kept, dict) or set(kept) != {'key', 'fingerprint', 'gauge'} or kept['gauge'] != GAUGE:
                raise ValueError('meta.json is not a checkpoint identity of this format (a key, a fingerprint and '
                                 'the orbital gauge check); a directory written before that check cannot be '
                                 'resumed: start a fresh one')
            if kept['key'] != key:
                raise ValueError(f'belongs to another run: {kept["key"]} != {key}')
            if (len(kept['fingerprint']) != len(fingerprint) or
                    max(abs(a - b) for a, b in zip(kept['fingerprint'], fingerprint)) > EE_CC3_CHECKPOINT_MATCH_TOL):
                raise ValueError('belongs to another molecule, basis or mean field: its orbital energies or '
                                 f'factors differ by more than {EE_CC3_CHECKPOINT_MATCH_TOL}')
            return None
        os.makedirs(self.path, exist_ok=True)
        self._write(meta_file, lambda fh: json.dump(dict(key=key, fingerprint=fingerprint, gauge=GAUGE), fh), 'w')
        return None

    def gauge(self, space, b):
        """Refuse the directory when the orbitals of `space` (DF factors b[Q, p, q]) differ in sign or in rotation
        from those its stages were stored in; a space seen for the first time has its image kept."""
        if self.path is not None:
            self._agree(self._gauge, space, b)

    def _gauge(self, space, b):
        image, f = orbital_gauge(b), os.path.join(self.path, f'gauge_{space}.npy')
        if not os.path.exists(f):
            self._write(f, lambda fh: np.save(fh, image), 'wb')
            return None
        kept = np.load(f)
        if kept.shape != image.shape:
            raise ValueError(f'the {space} orbitals have {image.shape[0]} functions, the stored ones {kept.shape[0]}')
        moved = gauge_change(kept, image)
        if moved > EE_CC3_CHECKPOINT_GAUGE_TOL:
            raise ValueError(f'the {space} orbitals differ in sign or rotation from those the stages were stored in '
                             f'(an off-diagonal row of the factor image moved by {moved:.2e} of its size, above '
                             f'{EE_CC3_CHECKPOINT_GAUGE_TOL}): the stored amplitudes do not belong to these orbitals; '
                             'start a fresh checkpoint directory, or resume with the SCF of the run that wrote it '
                             '(run_cc2_triples.py --ints)')
        return None

    def _write(self, path, dump, mode):
        with open(path + '.tmp', mode) as fh:
            dump(fh)
        os.replace(path + '.tmp', path)

    def _read(self, f):
        if not os.path.exists(f):
            return (False, None)
        with open(f, 'rb') as fh:
            return (True, pickle.load(fh))

    def stage(self, key, compute):
        """The stage `key` read back, or compute() on every rank and kept by rank 0."""
        if self.path is None:
            return compute()
        f = os.path.join(self.path, f'{key}.pkl')
        if self.flagged:
            return compute()
        found, value = self._agree(self._read, f)
        if found:
            return value
        flags = []
        with collecting(flags):
            value = compute()
        # a stage that raised a flag is not kept, nor any stage after it (they may start from its last iterate):
        # a resume solves them again and flags them again
        if gathered(flags, self.comm):
            self.flagged = True
        else:
            self._agree(self._write, f, lambda fh: pickle.dump(value, fh), 'wb')
        return value


# the format of the orbital image kept by Checkpoint.gauge (meta.json names it; another format is refused)
GAUGE = 'factor image sum_Q w_Q b[Q, p, q], off-diagonal rows'


def orbital_gauge(b):
    """M[p, q] = sum_Q w_Q b[Q, p, q] with fixed pseudo-random w (EE_CC3_CHECKPOINT_GAUGE_SEED): a sign flip of
    orbital p flips row and column p off the diagonal, a rotation of orbitals mixes their rows; random w also
    breaks the point-group symmetry, so orbitals of different irreducible representations couple."""
    w = np.random.default_rng(EE_CC3_CHECKPOINT_GAUGE_SEED).standard_normal(b.shape[0])
    return np.tensordot(w, np.asarray(b), axes=1)


def gauge_change(kept, image):
    """Largest change of an off-diagonal row of the orbital image as a fraction of that row's largest stored entry
    (0 for a single orbital)."""
    if kept.shape[0] < 2:
        return 0.0
    off = ~np.eye(kept.shape[0], dtype=bool)
    moved = np.where(off, np.abs(image - kept), 0.0).max(axis=1)
    size = np.where(off, np.abs(kept), 0.0).max(axis=1)
    return float(np.max(moved / np.maximum(size, np.finfo(float).tiny)))


def fingerprint(eps, b):
    """Orbital energies and the Frobenius norm of each auxiliary function's block b[Q] (unchanged by orbital sign
    flips): what a checkpoint compares to tell another molecule, basis, auxiliary basis or mean field."""
    return np.concatenate([np.asarray(eps, dtype=float), np.sqrt(np.einsum('Qpq,Qpq->Q', b, b))])
