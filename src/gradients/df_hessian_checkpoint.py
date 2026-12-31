"""Checkpoint of pyscf's analytic Hessian.

`mf.Hessian().kernel()` is one call that takes a day or more for an emitter of
a thousand orbitals. `checkpointed_hessian` keeps its parts in a directory as
they finish, and a later call on the same problem reads them back:

    mean_field   the orbitals, their energies and occupations: a second SCF
                 may converge to another basis inside a degenerate level, and
                 the parts below are only consistent with the first one's
    partial      the second derivatives of the energy at fixed orbitals
    h1           the first-order Fock matrices, one per atom and direction
    cphf_plan    the number of atoms in each block of the CPHF solve
    cphf_<k>     the first-order orbitals of block k

pyscf's CPHF solve of many directions at once can stop short of its tolerance
(residual 5e-4 for the nine directions of water with a hybrid functional,
whatever `conv_tol_cpscf` says), so each block's residual is measured and the
solution corrected until it is below HESSIAN_CPHF_RESIDUAL.

A resumed Hessian equals the uninterrupted one bit for bit where the run is
repeatable to the bit at all (one thread). A call that stops inside a part
computes that part again.

Every file carries the problem it belongs to (the caller's `identity`, the
geometry, the charges and the basis size). A file of another problem is
refused, as is a mean field whose energy differs from the stored one.
"""
import json
import os
import pathlib

import numpy as np
from pyscf import lib
from pyscf.hessian.rhf import gen_vind
from pyscf.scf import cphf

from src.Base import numerical_flags
from src.Base.numerics import constants


class ForeignHessianCheckpoint(RuntimeError):
    """A file in the checkpoint directory belongs to another Hessian."""


class CPHFUnconverged(RuntimeWarning):
    """A block of the analytic Hessian's CPHF solve stayed above its residual
    bar after the corrections."""


def _first_order(mf, h1ao, atoms):
    """The first-order Fock and overlap matrices of the directions of `atoms`,
    MO x occupied, (3 len(atoms), nmo, nocc)."""
    mol, C = mf.mol, mf.mo_coeff
    mocc = C[:, mf.mo_occ > 0]
    s1a = -mol.intor('int1e_ipovlp', comp=3)
    slices = mol.aoslice_by_atom()
    h1, s1 = [], []
    for ia in atoms:
        p0, p1 = slices[ia][2:]
        s1ao = np.zeros_like(s1a)
        s1ao[:, p0:p1] += s1a[:, p0:p1]
        s1ao[:, :, p0:p1] += s1a[:, p0:p1].transpose(0, 2, 1)
        h1 += [C.T @ m @ mocc for m in h1ao[ia]]
        s1 += [C.T @ m @ mocc for m in s1ao]
    return np.asarray(h1), np.asarray(s1)


def within_cycles(solve):
    """`solve()`, or None where pyscf's Krylov solver ran out of cycles: it
    raises there and hands back no iterate."""
    try:
        return solve()
    except RuntimeError as exc:
        if 'Krylov solver failed to converge' not in str(exc):
            raise
        return None


def converged_cphf(hessian, fx, mo1, h1ao, atoms):
    """(mo1, mo_e1, residual) of `atoms`, (3, nao, nocc) and (3, nocc, nocc)
    per atom, with the CPHF residual brought below HESSIAN_CPHF_RESIDUAL,
    starting from the first-order orbitals `mo1` of pyscf's `solve_mo1`, or
    from the overlap's part alone (None: that solve ran out of cycles). A
    correction out of cycles is tried once more with
    HESSIAN_CPHF_MORE_CYCLES times as many; after that the solution it
    started from is kept.
    `hessian` is pyscf's object, whose solver settings the corrections take;
    residual: the largest element left, above the bar where the corrections
    did not reach it."""
    mf = hessian.base
    C, energy, occupied = mf.mo_coeff, mf.mo_energy, mf.mo_occ > 0
    e_i, e_a = energy[occupied], energy[~occupied]
    nmo, nocc = C.shape[1], e_i.size
    h1, s1 = _first_order(mf, h1ao, atoms)
    SC = mf.get_ovlp() @ C
    if mo1 is None:
        x = np.zeros_like(h1)
        x[:, occupied] = -0.5 * s1[:, occupied]
    else:
        x = np.asarray([SC.T @ m for block in mo1 for m in block])

    def virtual_response(dx_vir):
        dx = np.zeros((dx_vir.size // ((nmo - nocc) * nocc), nmo, nocc))
        dx[:, ~occupied] = dx_vir.reshape(-1, nmo - nocc, nocc)
        return fx(dx).reshape(dx.shape)[:, ~occupied]

    for correction in range(constants.HESSIAN_CPHF_CORRECTIONS + 1):
        # the first-order Fock matrix less the overlap's energy-weighted part
        fock = h1 - s1 * e_i + fx(x.copy()).reshape(x.shape)
        residual = (e_a[:, None] - e_i) * x[:, ~occupied] + fock[:, ~occupied]
        largest = float(np.abs(residual).max())
        if (largest <= constants.HESSIAN_CPHF_RESIDUAL
                or correction == constants.HESSIAN_CPHF_CORRECTIONS):
            break
        # solved for a right-hand side of order one: the Krylov solver's
        # linear-dependence floor is absolute
        for cycles in (hessian.max_cycle,
                       constants.HESSIAN_CPHF_MORE_CYCLES * hessian.max_cycle):
            solved = within_cycles(lambda: cphf.solve(
                virtual_response, energy, mf.mo_occ, residual / largest, None,
                max_cycle=cycles, tol=mf.conv_tol_cpscf,
                level_shift=hessian.level_shift))
            if solved is not None:
                break
        else:
            break
        x[:, ~occupied] += largest * solved[0].reshape(residual.shape)
    e1 = fock[:, occupied] + x[:, occupied] * (e_i[:, None] - e_i)
    first = np.asarray([C @ m for m in x])
    return (first.reshape(len(atoms), 3, C.shape[0], nocc),
            e1.reshape(len(atoms), 3, nocc, nocc), largest)


class _Parts:
    """The parts of one Hessian on disk, one .npz per part."""

    def __init__(self, directory, problem):
        self.directory = pathlib.Path(directory)
        self.problem = json.dumps(problem, sort_keys=True)
        self.directory.mkdir(parents=True, exist_ok=True)

    def kept(self, name, compute):
        """The arrays of part `name`, computed and written first where the
        directory has none. They are read back from the file in both cases,
        so a computed part and a resumed one reach the caller alike."""
        path = self.directory / f'{name}.npz'
        if not path.exists():
            tmp = path.with_name(path.name + '.tmp')
            with open(tmp, 'wb') as handle:
                np.savez(handle, problem=np.array(self.problem), **compute())
            os.replace(tmp, path)
        with np.load(path, allow_pickle=False) as held:
            if str(held['problem']) != self.problem:
                raise ForeignHessianCheckpoint(
                    f'{path} is a part of another Hessian: move the directory '
                    'aside')
            return {k: np.array(held[k]) for k in held.files if k != 'problem'}


def checkpointed_hessian(mf, directory, identity):
    """`mf.Hessian().kernel()` of a converged closed-shell mean field, its
    parts kept in `directory`. `identity` is a string naming what the mean
    field is (functional, basis, fit, medium); the arrays here cannot."""
    mol = mf.mol
    parts = _Parts(directory, {
        'identity': identity, 'coords': mol.atom_coords().tolist(),
        'charges': mol.atom_charges().tolist(), 'nao': int(mol.nao_nr())})
    energy = float(mf.e_tot)
    held = parts.kept('mean_field', lambda: {
        'mo_coeff': mf.mo_coeff, 'mo_energy': mf.mo_energy,
        'mo_occ': mf.mo_occ, 'e_tot': energy})
    if abs(float(held['e_tot']) - energy) > constants.HESSIAN_RESUME_ENERGY_TOL:
        raise ForeignHessianCheckpoint(
            f'the mean field of {directory} has energy {float(held["e_tot"]):.10f}'
            f' Ha, this one {energy:.10f} Ha: move the directory aside')
    mf.mo_coeff, mf.mo_energy, mf.mo_occ = (
        held['mo_coeff'], held['mo_energy'], held['mo_occ'])
    mf.e_tot = float(held['e_tot'])

    hessian = mf.Hessian()
    partial, make_h1, solve = (hessian.partial_hess_elec, hessian.make_h1,
                               hessian.solve_mo1)

    def partial_kept(*args, **kwargs):
        return parts.kept('partial', lambda: {
            'de2': partial(*args, **kwargs)})['de2']

    def h1_kept(*args, **kwargs):
        stored = parts.kept('h1', lambda: {
            'h1': np.asarray(make_h1(*args, **kwargs))})['h1']
        return [block.copy() for block in stored]

    def solve_kept(mo_energy, mo_coeff, mo_occ, h1ao, fx=None, atmlst=None,
                   max_memory=4000, verbose=None):
        """pyscf's `solve_mo1` one block of atoms at a time, at most
        HESSIAN_CPHF_BLOCK_ATOMS each. pyscf's own blocks follow the free
        memory, so the block size is chosen once and kept."""
        atoms = list(range(mol.natm) if atmlst is None else atmlst)
        nmo, nocc = mo_coeff.shape[1], int((mo_occ > 0).sum())

        def plan():
            free = max(2000, max_memory * 0.9 - lib.current_memory()[0])
            fits = max(2, int(free * 1e6 / 8 / (nmo * nocc * 3 * 6)))
            return {'size': min(fits, constants.HESSIAN_CPHF_BLOCK_ATOMS)}

        size = int(parts.kept('cphf_plan', plan)['size'])
        response = gen_vind(mf, mo_coeff, mo_occ) if fx is None else fx
        mo1, e1 = [None] * mol.natm, [None] * mol.natm
        for k, (start, stop) in enumerate(lib.prange(0, len(atoms), size)):
            block = atoms[start:stop]

            def compute():
                # the memory bound only splits the block, which is the unit
                # kept here
                solved = within_cycles(lambda: solve(
                    mo_energy, mo_coeff, mo_occ, h1ao, response, block, 1e12,
                    verbose))
                first, e, residual = converged_cphf(
                    hessian, response,
                    None if solved is None else [solved[0][ia]
                                                 for ia in block],
                    h1ao, block)
                return {'mo1': first, 'e1': e, 'residual': residual}

            done = parts.kept(f'cphf_{k}', compute)
            if done['residual'] > constants.HESSIAN_CPHF_RESIDUAL:
                numerical_flags.flag(
                    'hessian_cphf_unconverged',
                    f'CPHF residual {float(done["residual"]):.1e} of atoms '
                    f'{block} after at most '
                    f'{constants.HESSIAN_CPHF_CORRECTIONS} corrections '
                    f'(bar {constants.HESSIAN_CPHF_RESIDUAL:.0e})',
                    CPHFUnconverged)
            for n, ia in enumerate(block):
                mo1[ia], e1[ia] = done['mo1'][n], done['e1'][n]
        return mo1, e1

    hessian.partial_hess_elec = partial_kept
    hessian.make_h1 = h1_kept
    hessian.solve_mo1 = solve_kept
    return np.asarray(hessian.kernel())
