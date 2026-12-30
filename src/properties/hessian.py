"""Nuclear Hessian of a surface: its own analytic one where it provides one
(`surface_hessian(route='analytic')`), or central differences of its force.

Two reasons the central differences exist next to pyscf's analytic
Hessian.

PYSCF HAS NO HESSIAN OF THE INTERPOLATED ROUTE. It differentiates the
fitted interaction twice and knows nothing of the interpolation points, so on
an ISDF mean field its force constants belong to a different functional -- the
same defect `refuse_isdf_jk_gradient` exists for, one derivative further, and
silent because nothing raises. The ISDF FORCE is exact
(`isdf_mean_field_gradient`), so differencing it gives the Hessian of the
energy the SCF actually reported.

IT PARALLELIZES WHERE THE ANALYTIC ONE DOES NOT. pyscf's Hessian is one task
holding a whole allocation, and it dominates a surface scan at the cost of
tens of SCFs. The 6N displaced gradients here are independent, so 6N/w of
them run at a time and the wall time falls with the worker count even though
the total work rises.

The cost ratio is 6N (SCF + gradient) against one analytic Hessian; the wall
time is that divided by the workers.

WHAT IT IS WORTH, measured on formaldehyde/cc-pVDZ/B3LYP with density-fitted
exchange at NUCLEAR_FD_STEP: frequencies within 0.68 cm^-1 of pyscf's analytic
Hessian, and an acoustic sum rule of 5.6e-08 against pyscf's 5.1e-04. Both
diagnostics fall as h^2, which is the finite difference's own truncation and
says there is nothing else left in them.

ON THE INTERPOLATED ROUTE THE GRID DECIDES. The force is the exact derivative
of the ISDF energy at every grid, but that energy depends on the orientation
of each atom's interpolation cloud. On a coarse grid the surface is rough on
a 1e-3 Bohr scale: the step falls outside its Taylor radius, the asymmetry
grows with h, and even the h -> 0 force constants are wrong (formaldehyde at
148 points per atom: a 1421 cm^-1 mode at 2646). Below `ISDF_HESSIAN_MIN_GRID`
the Hessian is refused.

AND THE FRAMES ARE FROZEN AT THE REFERENCE. The covariant atomic frames turn
each cloud with its atom's environment, at 1/gap of the neighbour tensor's
eigenvalues, and an sp2 atom with three similar neighbours turns its cloud
fast even on the floor grid: formaldehyde's carbon at 18.9 rad/Bohr, DMABN's
planar amine nitrogen at 16.2. Turning the orientation dependence that fast
puts it into the curvature: formaldehyde LRC-wPBEh/cc-pVDZ on GH, h = 1e-3
Bohr, is asymmetric by 2.85e-2 Ha/Bohr^2 (2.7 percent, 2.3 percent 0.02 Bohr
off the symmetric geometry: it is the tensor gap, not the symmetry), planar
DMABN by 3.46 percent. Every displaced mean field therefore places its clouds
on the reference geometry's frames turned with the whole molecule
(`isdf_jk.frozen_frames`, `FrozenFrames`), the way it fits on the
reference's pair layout: the same Hessian is then asymmetric by 2.4e-7, the
force noise, and its frequencies are within 4.1 cm^-1 of density fitting's,
where the turning frames' put an imaginary 1610 cm^-1 mode. At the reference
the points are the turning frames' bit for bit; the force constants are
those of the energy with the frames held, not of the orientation artifact's
turning.

EVERY DISPLACED MEAN FIELD FITS ON THE REFERENCE GEOMETRY'S PAIR LAYOUT. The
ISDF-K fit screens its AO pairs against `pair_tol`, a discrete choice. If
each displaced SCF screened its own pairs, a pair crossing the threshold
between R0 - h and R0 + h would make the two forces of one central difference
forces of two different energies, and their difference over 2h an O(1/h)
error in that column of the Hessian. `numerical_hessian` therefore takes the
layout of the factory's mean field at R0 (`reference_pair_layout`) and builds
every displaced mean field inside `frozen_pair_layout`, the way a walk does.

A SURFACE'S HESSIAN IS TAKEN ON ITS REFERENCE AT R0. A surface freezes its
discrete conventions -- the sum-over-poles pole sets among them -- at the
first geometry it is evaluated at. `surface_hessian` evaluates it at R0
before any displacement, so no displaced geometry becomes the reference, and
with a cache it keeps that reference's record beside the forces
(`REFERENCE_SURFACE`): a relaunch rebuilds the surface from it instead of
fitting a new reference, whose pole sets could differ in a discrete step from
the first run's, and every cached force carries the hash of the surface it
is a force of, taken after the reference froze. A surface that writes its
record only once it has been evaluated (a solvated surface: its loop's
charges and the chain it moves) is evaluated at R0 all the same.

A SOLVATED SURFACE'S FORCES ARE TAKEN WITH EVERY LOOP CONVERGED. A loop tied
to the gradient stops once its estimated force error is a fraction of the
last force, and a displaced force at a minimum is of the order of that bar:
the difference of two such forces over 2h is then that error, not a force
constant. `surface_hessian` takes its forces on the surface's untied twin
(`force_surface`), every loop to its full tolerances.

EVERY DISPLACED FORCE IS ON ONE ROOT AND ONE POLE PATTERN. The root a surface
follows and the poles its sum-over-poles model keeps are decisions taken
geometry by geometry, and one displaced force on another root or another
pole set corrupts a whole column. Each force is kept with the root it
followed and its pole counts, and a Hessian whose forces disagree on either
is flagged 'hessian_mixed_forces' (`check_force_patterns`).
"""
import copy
import json
import os
import pathlib

import numpy as np

from src.Base.numerical_flags import collecting, flag, gathered
from src.Base.numerics.constants import (BOHR_TO_ANGSTROM, FD_LADDER_RATIO_FLOOR,
                                         HESSIAN_ASYMMETRY_WORST,
                                         HESSIAN_FD_ASYMMETRY_TOL,
                                         HESSIAN_FD_NOISE_REL,
                                         HESSIAN_FD_STEP_RATIO,
                                         ISDF_HESSIAN_MIN_GRID)
from src.Base.factorization.distributed_isdf_jk import scf_pair_layout
from src.Base.factorization.isdf_jk import (FrozenFrames, frozen_frames,
                                            frozen_pair_layout, interpolated_exchange)
from src.Base.pyscf.scf_convergence import SCFHistory, current_histories
from src.Base.utils.finite_difference import central_difference
from src.Base.utils.record_io import read_record, record_hash, write_record
from src.Base.geometry.geometry import displaced, grid_key
from src.Base.factorization.separable_ri import (SHELL_ORDER, frame_turning_record,
                                                 shell_tuple, validated_levels)
from src.Base.utils.parallel.mpi_grid import current_comm, lockstep
from src.Base.numerics.numerics import (numerics_identity, numerics_or_default,
                                        surface_numerics)
from src.gradients.surface_identity import force_identity
from src.properties.optimize import (cartesian_hessian, restored_surface,
                                     surface_record)
from src.gradients.gwbse.diagnostics import qp_bookkeeping
from src.gradients.mean_field_surface import mean_field_force
from src.gradients.surface import evaluate, followed_entry, provides, require

#: What a kept force's `root` holds for a surface that follows no root.
NO_ROOT = -1

#: The record of the surface a cached Hessian's forces are forces of, in its
#: cache directory, written once the surface froze its reference at R0.
REFERENCE_SURFACE = 'reference_surface.json'

#: `surface_hessian`'s routes: central differences of the surface's force,
#: or the surface's own analytic Hessian (`surface.INGREDIENT_DOCS`).
NUMERICAL, ANALYTIC = 'numerical', 'analytic'
SURFACE_ROUTES = (NUMERICAL, ANALYTIC)

#: `numerical_hessian`'s default `pair_layout`: the layout of the factory's
#: mean field at the reference geometry (`reference_pair_layout`).
REFERENCE_LAYOUT = 'reference'

#: `numerical_hessian`'s and `surface_hessian`'s default `frames`: every
#: displaced ISDF-K mean field places its points on the atomic frames of the
#: reference geometry, turned with the molecule (`isdf_jk.FrozenFrames`).
REFERENCE_FRAMES = 'reference'

#: Why a finite-difference Hessian of an ISDF-K mean field has a grid floor.
ROUGH_GRID = ('the ISDF energy depends on the orientation of each atom\'s '
              'interpolation cloud, so on a coarse grid the surface is rough on '
              'the step\'s scale and its force constants are wrong even though '
              'the force is exact (formaldehyde/cc-pVDZ/B3LYP on frames turning '
              'with each geometry: 1362 cm^-1 off at 148 points per atom, 405 '
              'at (16, 10, 6, 2), 11 at (32, 20, 12, 4), 1.6 there on frames '
              'frozen at the reference)')


def fd_hessian_stamp(numerics=None):
    """What a finite-difference Hessian froze, the one stamp every checkpoint
    of one writes and compares: the pair layout and the frames of the
    reference, and -- for a Hessian of a surface -- the identity of the
    `Numerics` it was taken on."""
    stamp = {'pair_layout': REFERENCE_LAYOUT, 'frames': REFERENCE_FRAMES}
    if numerics is not None:
        stamp['numerics'] = numerics.identity()
    return stamp


def stencil_frames(mol, frames):
    """The `FrozenFrames` of a stencil about `mol` for `frames`
    (`REFERENCE_FRAMES`, a `FrozenFrames`, or None for each geometry's own
    covariant frames)."""
    if isinstance(frames, str):
        if frames != REFERENCE_FRAMES:
            raise ValueError(f'frames={frames!r}: pass {REFERENCE_FRAMES!r}, '
                             f'a FrozenFrames or None')
        return FrozenFrames(mol)
    return frames


class ForeignForceCache(RuntimeError):
    """A force cache holds the forces or the reference of another Hessian:
    another geometry, step, frames or frozen conventions (pole sets and
    their pattern included). Raised instead of mixing the two."""


class ForceEvents:
    """What happened while a displaced force was computed: the numerical
    flags raised, over every rank that worked on it, and how the SCFs ended
    that the enclosing stage counts (`scf_convergence.kept_in`). Kept beside
    the force, so that a Hessian that reads it back reports what the one that
    computed it did."""

    def __init__(self):
        histories = current_histories()
        self.histories = [] if histories is None else histories

    def of(self, compute):
        """(compute(), its events as text)."""
        since, raised = len(self.histories), []
        with collecting(raised):
            out = compute()
        return out, json.dumps({'flags': gathered(raised), 'scf': [
            h.outcome() for h in self.histories[since:]]}, default=float)

    def add_scfs(self, text):
        """Append the histories of a force this rank did not compute."""
        if text:
            self.histories.extend(SCFHistory.from_outcome(o)
                                  for o in json.loads(text)['scf'])

    def replay(self, text):
        """Raise the flags of a kept force again and append its histories."""
        if text:
            for entry in json.loads(text)['flags']:
                flag(entry['flag'], entry['message'], RuntimeWarning)
        self.add_scfs(text)


class ForceCache:
    """The displaced forces of one finite-difference Hessian on disk, one
    file per displacement, each carrying what it is a force of: the
    geometry the Hessian is taken at (Bohr), the step and the hash of the
    surface's conventions (`surface_identity.force_identity`). A file whose header
    differs is refused, not overwritten: it is a force of another Hessian.
    identity: beside a surface, the caller's own name of the Hessian, for what
    the surface's conventions leave out (`surface_hessian`)."""

    def __init__(self, directory, mol, step, surface, frames=None,
                 identity=None, numerics=None):
        self.dir = pathlib.Path(directory)
        if surface is not None:
            record = force_identity(surface)
            if identity is not None:
                record = {'surface': record, 'identity': identity}
        elif identity is None:
            record = None
        else:
            # a factory of mean fields: what it builds, on which Numerics
            record = {'mean_field': identity, 'numerics': (
                None if numerics is None else numerics.identity())}
        self.header = {'coords': np.array(mol.atom_coords(), float),
                       'step': np.array(float(step)),
                       'conventions': np.array(
                           '' if record is None else record_hash(record)),
                       # a force on the turning frames is a force of another
                       # surface, and a file written before frames were frozen
                       # carries no such key
                       'frames': np.array(
                           'turning' if frames is None
                           else frames.to_record()['convention'])}
        if writes():
            self.dir.mkdir(parents=True, exist_ok=True)

    def path(self, ia, x, sign):
        return self.dir / f'{ia}_{"xyz"[x]}_{"+" if sign > 0 else "-"}.npz'

    def get(self, ia, x, sign):
        """The force kept for this displacement, or None."""
        path = self.path(ia, x, sign)
        # rank 0 decides, so every rank computes or reads the same forces
        if not lockstep(np.array([path.exists()]))[0]:
            return None
        with np.load(path) as held:
            for key, want in self.header.items():
                if key not in held or not np.array_equal(held[key], want):
                    raise ForeignForceCache(
                        f'{path} holds a force of another Hessian (its {key} '
                        f'differs from this one\'s): move the directory '
                        f'aside or point the cache elsewhere')
            return np.array(held['gradient'])

    def events(self, ia, x, sign):
        """The events kept with this displacement's force (`ForceEvents`),
        '' in a file written before they were."""
        with np.load(self.path(ia, x, sign)) as held:
            return str(held['events']) if 'events' in held else ''

    def put(self, ia, x, sign, gradient, every_rank=False, pole_counts=None,
            root=None, events=''):
        """Keep one force, atomically, from rank 0, or from the calling rank
        where `every_rank` (the displacements were spread over the ranks and
        each file has one writer). pole_counts: {orbital: poles} of the
        sum-over-poles model the force was taken on (`sop_pole_counts`),
        kept beside it; None or empty for a surface without one. root: the
        root the surface followed there (`displaced_root`), None for a
        surface that follows none. events: `ForceEvents.of`'s text."""
        if not (every_rank or writes()):
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.path(ia, x, sign)
        tmp = path.with_name(path.name + '.tmp')
        counts = dict(sorted((pole_counts or {}).items()))
        with open(tmp, 'wb') as handle:
            np.savez(handle, gradient=np.asarray(gradient, float),
                     pole_orbitals=np.array(list(counts), int),
                     pole_counts=np.array(list(counts.values()), int),
                     root=np.array(NO_ROOT if root is None else int(root)),
                     events=np.array(events),
                     **self.header)
        os.replace(tmp, path)

    def pole_counts(self, ia, x, sign):
        """{orbital: poles} kept with this displacement's force, {} where it
        carries none (a surface without a pole model, or an older file);
        None where no force is kept."""
        path = self.path(ia, x, sign)
        if not path.exists():
            return None
        with np.load(path) as held:
            if 'pole_orbitals' not in held:
                return {}
            return {int(p): int(n) for p, n in
                    zip(held['pole_orbitals'], held['pole_counts'])}

    def pattern(self, ia, x, sign):
        """(root, {orbital: poles}) kept with this displacement's force
        (`put`), each None where the file does not say (written before it was
        kept); the root is None too for a surface that follows none."""
        with np.load(self.path(ia, x, sign)) as held:
            root = int(held['root']) if 'root' in held else NO_ROOT
            counts = ({int(p): int(n) for p, n in
                       zip(held['pole_orbitals'], held['pole_counts'])}
                      if 'pole_orbitals' in held else None)
        return (None if root == NO_ROOT else root), counts


def component_step(mol, ia, x, step):
    """(natm, 3) Bohr: `step` on atom `ia`'s axis `x`, zero elsewhere -- the
    one-component displacement `geometry.displaced` moves a molecule by."""
    delta = np.zeros((mol.natm, 3))
    delta[ia, x] = step
    return delta


def ladder_ratios(differences):
    """d_j / d_(j+1) over the successive differences of a ladder of halved
    finite-difference steps, the one convergence read of every ladder here
    (4 for a clean h^2 central difference, 2 for an error first order in h): a
    denominator within FD_LADDER_RATIO_FLOOR of zero is read as the floor."""
    d = np.asarray(differences, float)
    den = d[1:]
    return d[:-1] / np.where(np.abs(den) > FD_LADDER_RATIO_FLOOR, den,
                             FD_LADDER_RATIO_FLOOR)


def displacement_list(natm):
    """Every (atom, component, sign) central-difference displacement.

    Ordered so that the two members of a pair are adjacent, which is what lets
    a shard hold both and difference them without a join.
    """
    return [(ia, x, sign)
            for ia in range(natm) for x in range(3) for sign in (+1, -1)]


def isdf_grid_counts(with_df):
    """{element: (A1, A2, A3, B1) shell counts} of the grid an ISDFJK placed,
    or None when its points were injected from outside."""
    radii = with_df.grid_radii if with_df.grid_radii is not None else with_df.radii
    if radii is not None:
        return {el: tuple(len(np.atleast_1d(r.get(sh, []))) for sh in SHELL_ORDER)
                for el, r in radii.items()}
    if with_df.coords is not None:
        return None
    mol = with_df.mol
    counts = shell_tuple(with_df.counts)
    return {grid_key(mol, i): counts for i in range(mol.natm)}


def require_hessian_grid(mf, level=ISDF_HESSIAN_MIN_GRID):
    """Raise if `mf` is an ISDF-K mean field on a grid below `level`."""
    if not interpolated_exchange(mf):
        return
    got = isdf_grid_counts(mf.with_df)
    if got is None:
        raise NotImplementedError(
            'this ISDF-K mean field was handed its interpolation points from '
            f'outside, so its grid cannot be checked against the {level} '
            f'floor a finite-difference Hessian needs: {ROUGH_GRID}.')
    require_hessian_counts(mf.mol.basis, got, level)


def require_hessian_counts(basis, counts, level=ISDF_HESSIAN_MIN_GRID):
    """Raise unless every element's (A1, A2, A3, B1) shell counts at `basis`
    reach the `level` grid a finite-difference ISDF-K Hessian needs.

    The check of `require_hessian_grid` on the counts alone, so a driver can
    refuse a Hessian grid before it converges the first SCF.
    counts: {element: (A1, A2, A3, B1)}.
    """
    floor = validated_levels(basis).get(level)
    if floor is None:
        raise NotImplementedError(
            f'no ISDF grid is validated at {level} for {basis}, so a '
            f'finite-difference Hessian of this ISDF-K mean field has no grid '
            f'it may be built on: {ROUGH_GRID}.')
    short = {el: tuple(c) for el, c in counts.items()
             if any(n < f for n, f in zip(c, floor))}
    if short:
        listed = ', '.join(f'{el} {c}' for el, c in sorted(short.items()))
        raise NotImplementedError(
            f'a finite-difference Hessian of an ISDF-K mean field needs the '
            f'{level} grid {tuple(floor)} at {basis} or more on every '
            f'element, and this one has {listed}: {ROUGH_GRID}.')


def fd_step(step=None, holder=None, numerics=None):
    """The nuclear finite-difference step (Bohr) of one derivative, in the
    order the run declares it: an explicit `step`; else `numerics.walk.fd_step`
    of the `Numerics` passed; else that of the `Numerics` the surface `holder`
    stands on (`surface_numerics`); else the default `Numerics`'s. Every
    finite difference of the property layer takes its step here, so a run
    that changes `walk.fd_step` changes its Hessian, not only its stamp."""
    if step is not None:
        return float(step)
    if numerics is None and holder is not None:
        numerics = surface_numerics(holder)
    return float(numerics_or_default(numerics).walk.fd_step)


def gradient_at(mol, scf_factory, ia, x, sign, step):
    """(natm, 3) analytic force at one displaced geometry.

    Through `mean_field_force`, not `mf.Gradients()`, so an ISDF mean field
    gets the force of ITS energy rather than of the fitted one -- the whole
    point of differencing rather than calling pyscf's Hessian. An ISDF mean
    field below `ISDF_HESSIAN_MIN_GRID` is refused here.
    """
    mf = scf_factory(displaced(mol, component_step(mol, ia, x, sign * step)))
    require_hessian_grid(mf)
    return np.asarray(mean_field_force(mf))


def reference_pair_layout(mol, scf_factory, map_fn=None):
    """The AO-pair columns (mu, nu, weight) the ISDF-K fit of
    `scf_factory`'s mean field at `mol` keeps (`scf_pair_layout`), which every
    displaced mean field of a finite-difference Hessian about `mol` fits on;
    None for a mean field without an ISDF-K fit.

    One SCF, run as the single item of `map_fn`: under `mpi_map` one rank
    converges it, inside `distributed(None)` like every displaced one, and
    every rank receives that rank's arrays, so all ranks difference forces on
    one layout.
    """
    runner = map if map_fn is None else map_fn

    def one(_):
        return scf_pair_layout(scf_factory(mol))

    return list(runner(one, [0]))[0]


def hessian_from_gradients(gradients, natm, step, info=None):
    """(natm, natm, 3, 3) from {(ia, x, sign): gradient}, pyscf's layout.

    H[i, j, x, y] = dE^2 / dR_ix dR_jy, which is what `normal_modes` and
    `pyscf.hessian` both expect. Returned SYMMETRIZED.

    info: a dict, filled with `asymmetry` -- max |H_ixjy - H_jyix| BEFORE the
        symmetrization, which is the one number only the raw matrix carries.
        The two halves of a central difference of an exact force differ by
        the force noise over the step plus the O(h^2) truncation, which is
        what `check_hessian_noise` and `check_step_scaling` read. Diagnosing it
        after the fact is impossible: the returned matrix is symmetric by
        construction and reports zero.
    """
    h = np.zeros((natm, natm, 3, 3))
    for ja in range(natm):
        for y in range(3):
            # the displaced atom is the SECOND index: one pair fills a column
            h[:, ja, :, y] = central_difference(
                np.asarray(gradients[(ja, y, +1)]),
                np.asarray(gradients[(ja, y, -1)]), step)
    return symmetrized(h, natm, info)


def symmetrized(h, natm, info=None):
    """The raw (natm, natm, 3, 3) Hessian `h` symmetrized; `info` takes what
    only the raw one shows: `asymmetry`, `asymmetry_worst` and
    `translation`, the largest violation of the sum rule."""
    flat = cartesian_hessian(h, natm)
    if info is not None:
        info['asymmetry'] = float(np.abs(flat - flat.T).max())
        info['asymmetry_worst'] = worst_asymmetry(flat)
        # THE SUM RULE MUST BE READ BEFORE SYMMETRIZING, and over the DISPLACED
        # index. Summing over the first index is identically zero here whatever
        # the forces do -- it is d(sum_i g_i)/dR_j and sum_i g_i vanishes at
        # every geometry -- so it measures nothing. Summing over the second
        # asks whether the forces actually respond correctly to a uniform
        # displacement, which nothing guarantees. Symmetrizing averages the two
        # and reports half of the real violation as if it were the check.
        info['translation'] = float(np.abs(h.sum(axis=1)).max())
    flat = 0.5 * (flat + flat.T)
    return flat.reshape(natm, 3, natm, 3).transpose(0, 2, 1, 3)


def worst_asymmetry(flat, count=HESSIAN_ASYMMETRY_WORST):
    """The `count` largest |H_ixjy - H_jyix| of a raw (3N, 3N) Hessian, each
    as {'i': [atom, axis], 'j': [atom, axis], 'h_ij', 'h_ji', 'difference'}
    in Ha/Bohr^2, largest first; each pair once."""
    diff = np.triu(np.abs(flat - flat.T), 1)
    order = np.argsort(diff, axis=None)[::-1][:count]
    out = []
    for k in order:
        a, b = np.unravel_index(k, diff.shape)
        out.append({'i': [int(a // 3), 'xyz'[a % 3]],
                    'j': [int(b // 3), 'xyz'[b % 3]],
                    'h_ij': float(flat[a, b]), 'h_ji': float(flat[b, a]),
                    'difference': float(diff[a, b])})
    return out


def translation_residual(h):
    """max |sum_j H_ixjy| -- the acoustic sum rule over the DISPLACED index.

    Moving every atom together changes no force. For a SYMMETRIC Hessian the
    two sums are the same and either will do, which is the case for pyscf's
    analytic one.

    FOR A RAW FINITE-DIFFERENCE HESSIAN THEY ARE NOT THE SAME, and only this
    one is a check. Summing over the first index gives d(sum_i g_i)/dR_j, and
    sum_i g_i vanishes at every geometry for any translation-invariant energy,
    so that sum is zero however badly the forces behave. `numerical_hessian`
    records the informative one in `info` before symmetrizing; reading it off
    the returned matrix afterwards mixes the two and halves the violation.
    """
    return float(np.abs(np.asarray(h).sum(axis=1)).max())


def numerical_hessian(mol, scf_factory, step=None, map_fn=None,
                      verbose=False, info=None,
                      asymmetry_tol=HESSIAN_FD_ASYMMETRY_TOL,
                      pair_layout=REFERENCE_LAYOUT, frames=REFERENCE_FRAMES,
                      numerics=None, cache_dir=None, identity=None):
    """(natm, natm, 3, 3) Hessian by central differences of analytic forces.

    map_fn: anything with `map`'s signature, so the 6N independent displaced
        solves can be handed to a process pool. The default runs them in
        order, which is correct and slow.
    pair_layout: the ISDF-K pair layout every displaced mean field fits on
        (`frozen_pair_layout`). By default the one of the factory's mean field
        at `mol` (`reference_pair_layout`, one more SCF); a caller holding
        that mean field passes `scf_pair_layout(mf)` instead. None lets each
        displaced mean field screen its own pairs, which puts an O(1/h) error
        into every column across which a pair crosses `pair_tol`. Recorded in
        `info` as `frozen_pairs` (None where no ISDF-K fit was frozen).
    frames: the atomic frames every displaced ISDF-K mean field places its
        points on: by default the reference geometry's, turned with the
        molecule (`isdf_jk.FrozenFrames`); None lets each turn its own, which
        puts the orientation dependence of the ISDF energy into the force
        constants wherever a frame turns fast. Recorded in `info` as
        `frozen_frames`, with the covariant frames' turning at the reference
        as `frame_turning` (`separable_ri.frame_turning_record`).

    numerics: the run's `Numerics`, whose `walk.fd_step` is the step where
        `step` is None (`fd_step`).
    cache_dir: each displaced force is kept there as it is computed
        (`ForceCache`, as `surface_hessian`'s, headed by the geometry, the
        step, the frames and the factory's own conventions) and one already
        there is read instead of computed, so a stopped Hessian resumes at
        the displacement it stopped in and returns the uninterrupted one bit
        for bit. A directory written for another geometry, step, frames or
        `identity` is refused. `info['forces_reused']` counts what was read;
        the doubled step's forces, where the step check needs them, are kept
        in `cache_dir/step_2h`.
    identity: the record of the factory's mean field that headers the kept
        forces (`surface_identity.mean_field_identity` of the one at `mol`);
        required with `cache_dir`.

    How the SCFs of a force ended and the flags it raised are kept with it
    (`ForceEvents`); every rank's list of the stage's SCFs
    (`scf_convergence.kept_in`) holds those of all the displaced forces,
    computed on whichever rank or read back.

    The default step is `walk.fd_step`. Differencing a GRADIENT
    rather than an energy is what makes 1e-3 Bohr comfortable here: the noise
    being divided by h is the force's, which on the interpolated route sits at
    its ~1e-9 Ha/Bohr reproducibility floor, so the Hessian inherits ~1e-6 --
    five orders below a typical force constant.

    An asymmetry above the noise floor (`HESSIAN_FD_NOISE_REL`) is either h^2
    truncation or a surface rough on the step's scale, and one step cannot
    tell them apart: the 6N forces are then repeated at 2h and the asymmetry
    must grow by `HESSIAN_FD_STEP_RATIO` (`check_step_scaling`), else the
    Hessian is flagged 'hessian_step_scaling'. The returned Hessian is the
    one at `step` either way.
    """
    natm = mol.natm
    step = fd_step(step, numerics=numerics)
    runner = map if map_fn is None else map_fn
    layout_kind = ('reference' if isinstance(pair_layout, str)
                   else 'unfrozen' if pair_layout is None else 'given')
    if isinstance(pair_layout, str) and pair_layout == REFERENCE_LAYOUT:
        pair_layout = reference_pair_layout(mol, scf_factory, map_fn)
    frames = stencil_frames(mol, frames)
    reused, events = [0], ForceEvents()
    if cache_dir is not None and identity is None:
        raise ValueError(
            'cache_dir needs `identity`, the record of what the factory\'s '
            'mean field is (`mean_field_identity` of the one at `mol`): a '
            'force kept without it could be read back by another functional, '
            'basis or fit')

    def forces_at(h, directory):
        jobs = displacement_list(natm)
        cache = (None if directory is None
                 else ForceCache(directory, mol, h, None, frames,
                                 identity={'mean_field': identity,
                                           'pair_layout': layout_kind},
                                 numerics=numerics))
        held = {}
        if cache is not None:
            # rank 0 decides what is on disk, so every rank maps the same
            # remaining displacements
            for ia, x, sign in jobs:
                g = cache.get(ia, x, sign)
                if g is not None:
                    held[(ia, x, sign)] = g
                    events.replay(cache.events(ia, x, sign))
        reused[0] += len(held)

        def one(item):
            k, (ia, x, sign) = item
            # inside the job, so the block holds on whichever thread or rank
            # runs it
            with frozen_pair_layout(pair_layout), frozen_frames(frames):
                g, raised = events.of(
                    lambda: gradient_at(mol, scf_factory, ia, x, sign, h))
            if cache is not None:
                # kept by the rank that computed it: the displacements are
                # spread over the ranks, each file has one writer
                cache.put(ia, x, sign, g, every_rank=True, events=raised)
            if verbose:
                print(f'  [hess {k + 1:4d}/{len(jobs)}] atom {ia:3d} '
                      f'{"xyz"[x]} {"+" if sign > 0 else "-"}'
                      f'{h * BOHR_TO_ANGSTROM:.5f} A  |g|max '
                      f'{np.abs(g).max():.3e}', flush=True)
            mine.add((ia, x, sign))
            return (ia, x, sign), (g, raised)

        todo = [(k, job) for k, job in enumerate(jobs) if job not in held]
        mine = set()
        computed = dict(runner(one, todo))
        for job, (_, raised) in computed.items():
            if job not in mine:
                events.add_scfs(raised)
        return {job: held[job] if job in held else computed[job][0]
                for job in jobs}

    gradients = forces_at(step, cache_dir)
    seen = {} if info is None else info
    h = hessian_from_gradients(gradients, natm, step, info=seen)
    seen['step'] = step
    seen['gradients'] = len(gradients)
    seen['forces_reused'] = reused[0]
    seen['frozen_pairs'] = (None if pair_layout is None
                            else int(len(pair_layout[0])))
    record_frames(seen, frames, mol)
    check_hessian_noise(h, seen, tol=asymmetry_tol)
    if seen['asymmetry_rel'] > HESSIAN_FD_NOISE_REL:
        twice = {}
        hessian_from_gradients(
            forces_at(2.0 * step, None if cache_dir is None
                      else pathlib.Path(cache_dir) / 'step_2h'),
            natm, 2.0 * step, info=twice)
        seen['asymmetry_2h'] = twice['asymmetry']
        seen['gradients'] += 6 * natm
        seen['forces_reused'] = reused[0]
        check_step_scaling(seen)
    return h


def sop_pole_counts(surface, mol):
    """{orbital: poles} of `surface`'s sum-over-poles states at `mol`
    (`qp_bookkeeping`), {} for a surface without a pole model."""
    book = qp_bookkeeping(surface, mol)
    sop = None if book is None else book.get('sop')
    if not sop:
        return {}
    return {int(p): int(n) for p, n in sop['poles_per_state'].items()}


def displaced_root(surface, mol):
    """The root `surface` followed at `mol` (the newest root-following entry
    evaluated nearest to `mol`, `surface.followed_entry`: a state's index,
    or a quasiparticle's orbital), None for a surface that follows none."""
    entry = followed_entry(surface, mol)
    if entry is None:
        return None
    root = entry.get('index', entry.get('orbital'))
    return None if root is None else int(root)


def force_surface(surface):
    """The surface a finite-difference Hessian takes its forces on: the
    untied twin of a surface that has one (`SolvatedSurface.untied`: every
    solvation loop to its full tolerances, none tied to the gradient), else
    `surface` itself."""
    untied = getattr(surface, 'untied', None)
    return surface if untied is None else untied()


def reference_surface(surface, mol, frames, cache_dir=None, identity=None,
                      fresh=None):
    """`surface` holding its reference at `mol`, before any displacement.

    A surface that writes a record (`surface_record`) freezes its
    conventions at the first geometry it is evaluated at; it is evaluated at
    `mol` here (on the stencil's `frames`), so no displaced geometry becomes
    its reference. So is one whose record is still None (a solvated surface
    writes one only once evaluated). One that writes none freezes nothing
    and is left as it is.

    With a cache whose `REFERENCE_SURFACE` exists, the surface rebuilt from
    that record (`restored_surface`) instead: a relaunch takes the
    conventions the first run froze, bitwise, rather than fitting a new
    reference whose pole sets could differ from them in a discrete step.
    Only a surface of the record's class and `Numerics` is rebuilt; any
    other is refused, as its forces would be (`ForceCache`). A surface that
    takes the record in itself (`restore`: a solvated surface) does so at
    its first evaluation, which is made at `mol` here: the record's
    conventions are then the surface's, its identity is that of what it
    stands on now (a surface in another medium names its forces otherwise
    and is refused by the cache), and the declaration is checked. The
    record is written after the reference evaluation, where none was.

    identity: as `surface_hessian`'s, kept beside the record; a record of
    another one, or of none, is refused before the surface takes it in.
    fresh: a dict that takes the evaluated 'surface' and its 'force' at `mol`
    where the reference was made here and not read back.
    """
    if not provides(surface, 'to_record'):
        return surface
    path = (None if cache_dir is None
            else pathlib.Path(cache_dir) / REFERENCE_SURFACE)
    held = path is not None and bool(lockstep(np.array([path.exists()]))[0])
    name = None if identity is None else record_hash(identity)
    if held:
        kept = read_record(path)
        record = kept['surface']
        if kept.get('identity') != name:
            why = ('it was written under another declaration'
                   if 'identity' in kept else
                   'it names no declaration, as those of older code: which '
                   'mean field its forces stand on is not known')
            raise ForeignForceCache(
                f'{path} holds the reference of another Hessian ({why}): '
                f'move the directory aside or point the cache elsewhere')
        if record_hash(surface_record(surface)) == record_hash(record):
            return surface
        rebuilt = (restored_surface(surface, record)
                   if isinstance(record, dict) and 'class' in record else None)
        if (rebuilt is None or type(rebuilt) is not type(surface)
                or numerics_identity(rebuilt) != numerics_identity(surface)):
            raise ForeignForceCache(
                f'{path} holds the reference of another Hessian (its '
                f'conventions are of another surface): move the directory '
                f'aside or point the cache elsewhere')
        if rebuilt is surface:
            # restored in place: it takes the record in at its first
            # evaluation, which checks the declaration the record was
            # written under and names its forces by what it now stands on
            with frozen_frames(frames):
                evaluate(rebuilt, mol)
        return rebuilt
    with frozen_frames(frames):
        force = evaluate(surface, mol)[0]
    if fresh is not None:
        fresh.update(surface=surface, force=np.array(force, float))
    record = surface_record(surface)
    if path is not None and record is not None and writes():
        path.parent.mkdir(parents=True, exist_ok=True)
        write_record(path, {'surface': record,
                            **({} if name is None else {'identity': name})})
    return surface


def surface_hessian(surface, mol, step=None, verbose=False,
                    info=None, asymmetry_tol=HESSIAN_FD_ASYMMETRY_TOL,
                    cache_dir=None, frames=REFERENCE_FRAMES,
                    route=NUMERICAL, make=None, map_fn=None, identity=None,
                    fresh=None):
    """(natm, natm, 3, 3) Hessian of a surface's total energy at `mol`, on
    the conventions the surface froze, by central differences of its force.

    route: 'analytic' takes the surface's own analytic Hessian instead
        (`analytic_surface_hessian`), which has no step and no displaced
        forces to keep: `step` and `cache_dir` are refused with it, and the
        rest of this text is the numerical route's.

    step: Bohr; None takes the `walk.fd_step` of the `Numerics` the surface
        stands on (`fd_step`), the default `Numerics`'s for a surface that
        holds none.

    The 6N displaced forces go through `evaluate`, one after another, each
    over every rank of the region it runs in.

    make: builds the surface afresh, as `surface` was built. The displaced
        forces then go through `map_fn` (`numerical_hessian`'s; `mpi_map`
        spreads them over the ranks, None is the builtin map), each computed
        whole by one rank on a surface of its own that takes in the
        record the reference left (`to_record`, `restore`): what it froze,
        its start charges, its followed root and the slow charges it holds.
        No force depends on another, so any rank count gives the same ones.
        A rank needs the memory of one serial force.

    `info` takes the asymmetry
    and the sum rule (`hessian_from_gradients`), warned about and flagged
    'hessian_asymmetric' above `asymmetry_tol` (`check_hessian_noise`, which
    writes `asymmetry.json` into `cache_dir` then).

    The forces are taken on `force_surface(surface)`: a solvated surface's
    untied twin, every loop to its full tolerances. The surface is evaluated
    at `mol` before any displacement (`reference_surface`), so a surface that
    has frozen nothing yet freezes its conventions there; one that has keeps
    them.

    Each displaced force is taken with the root the surface followed there
    (`displaced_root`) and its sum-over-poles pole counts; forces that
    disagree on either are flagged 'hessian_mixed_forces'
    (`check_force_patterns`, `info['force_patterns']`).

    cache_dir: each displaced force is kept there as it is computed
    (`ForceCache`: `<atom>_<axis>_<sign>.npz`, with the geometry, the step,
    the hash of the surface's identity taken after its reference froze, the
    pole count of each sum-over-poles state and the followed root), and one
    already there is
    read instead of computed; one written for another geometry, step or
    surface is refused. The surface's record is kept there too
    (`REFERENCE_SURFACE`), and a relaunch on the same directory takes the
    surface rebuilt from it. Rank 0 writes; every rank reads.
    `info['forces_reused']` counts what was read, `info['pole_counts']` the
    reference's {orbital: poles} ({} without a pole model).
    identity: what the kept forces depend on beside the surface's identity,
    which names the run's `Numerics` and no exchange grid of a mean field
    handed to it: a stage passes its stamp, and a directory written under
    another one is refused.
    fresh: as `reference_surface`'s; with `make` its surface still stands at
    `mol`, since every displaced force is another surface's.
    frames: the atomic frames the surface's ISDF-K mean field places its
        points on at each displaced geometry, as `numerical_hessian`'s, and in
        the cache's header; the surface's own factors keep the frames they
        froze.
    """
    if route not in SURFACE_ROUTES:
        raise ValueError(f'route={route!r}: one of {SURFACE_ROUTES}')
    if route == ANALYTIC:
        if step is not None or cache_dir is not None:
            raise ValueError('step and cache_dir belong to the central '
                             'differences: the analytic Hessian displaces '
                             'nothing')
        return analytic_surface_hessian(surface, mol, info, asymmetry_tol)
    step = fd_step(step, holder=surface)
    jobs = displacement_list(mol.natm)
    frames = stencil_frames(mol, frames)
    surface = reference_surface(force_surface(surface), mol, frames, cache_dir,
                                identity, fresh)
    cache = (None if cache_dir is None
             else ForceCache(cache_dir, mol, step, surface, frames,
                             identity=identity))
    gradients, patterns, reused = {}, {}, 0
    events = ForceEvents()

    def force_at(surface, job):
        """(force, its events, (root, pole counts)) at one displacement."""
        ia, x, sign = job
        at = displaced(mol, component_step(mol, ia, x, sign * step))
        with frozen_frames(frames):
            (g, _, _), raised = events.of(lambda: evaluate(surface, at))
        return (np.asarray(g), raised,
                (displaced_root(surface, at), sop_pole_counts(surface, at)))

    def keep(job, g, raised, pattern, every_rank=False):
        if cache is not None:
            cache.put(*job, g, every_rank=every_rank, pole_counts=pattern[1],
                      root=pattern[0], events=raised)

    spread = {}
    if make is not None:
        record = lockstep(surface.to_record())
        mine = set()

        def one(job):
            g, raised, pattern = force_at(
                force_surface(make()).restore(copy.deepcopy(record)), job)
            keep(job, g, raised, pattern, every_rank=True)
            mine.add(job)
            return job, (g, raised, pattern)
        # rank 0 decides what is on disk: every rank spreads the same rest
        todo = [job for job in jobs
                if cache is None or cache.get(*job) is None]
        spread = dict((map if map_fn is None else map_fn)(one, todo))
        for job, (_, raised, _) in spread.items():
            if job not in mine:
                events.replay(raised)
    for k, (ia, x, sign) in enumerate(jobs):
        job = (ia, x, sign)
        held = None if cache is None or job in spread else cache.get(*job)
        if job in spread:
            g, _, pattern = spread[job]
        elif held is None:
            g, raised, pattern = force_at(surface, job)
            keep(job, g, raised, pattern)
        else:
            g = held
            reused += 1
            events.replay(cache.events(ia, x, sign))
            pattern = cache.pattern(ia, x, sign)
        gradients[(ia, x, sign)] = g
        patterns[(ia, x, sign)] = pattern
        if verbose:
            print(f'  [hess {k + 1:4d}/{len(jobs)}] atom {ia:3d} '
                  f'{"xyz"[x]} {"+" if sign > 0 else "-"} |g|max '
                  f'{np.abs(g).max():.3e}', flush=True)
    seen = {} if info is None else info
    h = hessian_from_gradients(gradients, mol.natm, step, info=seen)
    seen['route'] = NUMERICAL
    seen['step'] = step
    seen['gradients'] = len(gradients)
    seen['forces_reused'] = reused
    seen['pole_counts'] = sop_pole_counts(surface, mol)
    check_force_patterns(patterns, seen)
    record_frames(seen, frames, mol)
    seen['fd_hessian'] = dict(fd_hessian_stamp(),
                              numerics=numerics_identity(surface))
    check_hessian_noise(h, seen, tol=asymmetry_tol, dump_dir=cache_dir)
    return h


def analytic_surface_hessian(surface, mol, info=None,
                             asymmetry_tol=HESSIAN_FD_ASYMMETRY_TOL):
    """(natm, natm, 3, 3): the surface's own analytic Hessian at `mol`,
    symmetrized. A surface that provides none is refused
    (`surface.require`), and one that does refuses by itself what its second
    derivative does not cover.

    `info` takes 'route', the energy, the raw matrix's asymmetry and sum
    rule, flagged as the central differences' are (`check_hessian_noise`),
    the pole counts, and the surface's own diagnostics."""
    hessian = require(surface, 'hessian', 'the analytic Hessian route')
    return _checked_analytic(surface, mol, hessian(mol), info, asymmetry_tol)


def _checked_analytic(surface, mol, taken, info, asymmetry_tol):
    """`analytic_surface_hessian` of what the surface's `hessian` gave."""
    raw, energy, diagnostics = taken
    seen = {} if info is None else info
    h = symmetrized(np.asarray(raw), mol.natm, seen)
    seen.update(route=ANALYTIC, energy=float(energy),
                diagnostics=dict(diagnostics),
                pole_counts=sop_pole_counts(surface, mol))
    check_hessian_noise(h, seen, tol=asymmetry_tol)
    return h


#: How a solvent's slow charges answer the nuclei in a Hessian
#: (`gradients.solvated_hessian`): held, as a vibration finds them, or in
#: equilibrium, as a walk does.
FAST, EQUILIBRIUM = 'fast', 'equilibrium'


def solvent_hessians(make, mol, route=NUMERICAL, verbose=False,
                     cache_dir=None, map_fn=None, identity=None):
    """{FAST: (Hessian, info), EQUILIBRIUM: (Hessian, info)} at `mol` of the
    solvated surface `make()` builds (`surface_hessian`'s, checks and all).
    Vibrations are taken on the fast one; whether `mol` is a minimum only the
    equilibrium one tells.

    route: 'analytic' takes both off one evaluation; the differences run the
    equilibrium loop's forces and then those in the slow charges of `mol`
    (`SolvatedSurface.held_slow`), both through `map_fn` (`surface_hessian`)
    and kept in `cache_dir` and in the directory beside it named with '_fast',
    under `identity` (`surface_hessian`).
    The held charges' own term, singular where a cavity site is about to
    vanish, is left out of those forces and its curvature added.
    info['reference_force'] of the equilibrium one is the force at `mol`, on
    the mean fields of the displaced ones; a relaunch that read its reference
    back has none, and solves the loop at `mol` again for the held charges'
    term: its Hessian is the uninterrupted one's to the convergence of that
    loop and its SCF, which may start from another density."""
    out = {}
    if route == ANALYTIC:
        surface = make()
        taken = require(surface, 'hessians', 'the analytic Hessian route')(
            mol, (FAST, EQUILIBRIUM))
        for response, one in taken.items():
            info = {}
            out[response] = (_checked_analytic(
                surface, mol, one, info, HESSIAN_FD_ASYMMETRY_TOL), info)
        return out
    for response in (EQUILIBRIUM, FAST):
        build, info, kept, fresh = make, {}, cache_dir, {}
        if response == FAST:
            def build():
                return make().held_slow(self_energy=False)
            kept = None if cache_dir is None else f'{cache_dir}_fast'
        surface = build()
        h = surface_hessian(surface, mol, verbose=verbose, info=info,
                            cache_dir=kept, make=build, map_fn=map_fn,
                            identity=identity, fresh=fresh)
        if response == FAST:
            at_mol = fresh.get('surface', surface)
            h = h + symmetrized(at_mol.slow_self_hessian(mol), mol.natm, {})
        elif fresh:
            info['reference_force'] = fresh['force']
        out[response] = (h, info)
    return out


class HessianMixedForces(RuntimeWarning):
    """The displaced forces of a finite-difference Hessian followed
    different roots or kept different sum-over-poles pole counts: the
    Hessian is kept and flagged 'hessian_mixed_forces'."""


def check_force_patterns(patterns, info):
    """Flag ('hessian_mixed_forces', warned as `HessianMixedForces`, in
    `info['flags']`) where the displaced forces disagree on the root they
    followed or on their pole counts; `info['force_patterns']` records
    the roots seen, the number of distinct pole patterns and the
    displacements off the most common one, and `info['hessian_mixed_forces']`
    whether any did.

    patterns: {(atom, axis, sign): (root, {orbital: poles})}, either None
    where it is not known (a surface that follows no root, a force kept
    before it was recorded); the unknown take no part. A column with a force
    on another state or another pole set is a difference of two surfaces'
    forces over 2h, and nothing in the symmetrized Hessian shows it.
    """
    def common(values):
        keys = [v for v in values.values() if v is not None]
        return None if not keys else max(sorted(set(keys)), key=keys.count)

    roots = {k: r for k, (r, _) in patterns.items()}
    poles = {k: None if c is None else tuple(sorted(c.items()))
             for k, (_, c) in patterns.items()}
    root, pole = common(roots), common(poles)
    off = sorted(k for k in patterns
                 if (roots[k] is not None and roots[k] != root)
                 or (poles[k] is not None and poles[k] != pole))
    named = [f'{ia}{"xyz"[x]}{"+" if sign > 0 else "-"}' for ia, x, sign in off]
    info['force_patterns'] = {
        'roots': sorted({r for r in roots.values() if r is not None}),
        'pole_patterns': len({p for p in poles.values() if p is not None}),
        'off': named}
    info['hessian_mixed_forces'] = bool(off)
    if not off:
        return
    flag('hessian_mixed_forces',
         f'{len(off)} of the {len(patterns)} displaced forces of the '
         f'finite-difference Hessian are on another root or pole pattern than '
         f'the rest (roots {info["force_patterns"]["roots"]}, '
         f'{info["force_patterns"]["pole_patterns"]} pole patterns; off: '
         f'{", ".join(named)}): their columns differentiate across two '
         f'surfaces; the Hessian is kept, and flagged', HessianMixedForces,
         into=info.setdefault('flags', []))


def record_frames(info, frames, mol):
    """Write into `info` the frozen atomic frames (None where none were
    frozen) and the covariant frames' turning at the reference, which
    freezing them takes out of the force constants."""
    info['frozen_frames'] = None if frames is None else frames.to_record()
    info['frame_turning'] = frame_turning_record(mol)


class HessianAsymmetric(RuntimeWarning):
    """A finite-difference Hessian whose two halves disagree by more than
    the tolerance: kept, symmetrized, and flagged 'hessian_asymmetric'."""


def check_hessian_noise(h, info, tol=HESSIAN_FD_ASYMMETRY_TOL, dump_dir=None):
    """Warn (`HessianAsymmetric`) and flag where the asymmetry is too large
    for the difference to mean much: `info['hessian_asymmetric']` (False
    within the tolerance) and, above it, the flag 'hessian_asymmetric' in
    `info['flags']`; the symmetrized Hessian is kept.

    dump_dir: where `asymmetry.json` is written when the tolerance is passed
    (rank 0): the asymmetry, absolute and relative, the step and the worst
    elements with their atom/axis pairs (`worst_asymmetry`).

    A SYMMETRIC MATRIX IS NOT EVIDENCE: `hessian_from_gradients` symmetrizes,
    so the asymmetry it measured beforehand is the only record of how far the
    two halves were apart, and nothing downstream can recover it. Left
    unchecked it arrives as a low-frequency mode of the wrong sign -- the
    softest modes are the ones it reaches first, and they are the ones
    carrying the Huang-Rhys weight. Records `asymmetry_rel` in `info`.
    """
    scale = max(float(np.abs(np.asarray(h)).max()), 1e-30)
    rel = info['asymmetry'] / scale
    info['asymmetry_rel'] = rel
    info['hessian_asymmetric'] = bool(rel > tol)
    if rel <= tol:
        return
    if dump_dir is not None and writes():
        dump = pathlib.Path(dump_dir)
        dump.mkdir(parents=True, exist_ok=True)
        (dump / 'asymmetry.json').write_text(json.dumps({
            'asymmetry': info['asymmetry'], 'asymmetry_rel': rel,
            'tolerance': tol, 'step': info.get('step'),
            'largest_force_constant': scale,
            'worst': info.get('asymmetry_worst')}, indent=1))
    size = (f'is asymmetric by {info["asymmetry"]:.2e} Ha/Bohr^2 ({rel:.2e} of '
            f'the largest force constant), above {tol:.1e}')
    text = (f'the analytic Hessian {size}: a response solve, the SCF under it or '
            f'the difference of an interpolated fit is not converged to that '
            f'level; it is kept, symmetrized, and flagged'
            if info.get('route') == ANALYTIC else
            f'the finite-difference Hessian {size}, '
            f'at a step of {info["step"]:.1e} Bohr. Either the forces '
            f'are not reproducible at this geometry -- build the same mean field '
            f'twice and difference the forces -- or the surface is not smooth on '
            f'the scale of the step, which on an ISDF-K mean field means its grid '
            f'is too coarse. A Hessian built from them can put imaginary modes at '
            f'real minima; it is kept, symmetrized, and flagged')
    flag('hessian_asymmetric', text, HessianAsymmetric,
         into=info.setdefault('flags', []))


def writes():
    """Whether this rank writes files: rank 0, or a serial run."""
    comm = current_comm()
    return comm is None or comm.Get_rank() == 0


class HessianStepScaling(RuntimeWarning):
    """The asymmetry of a finite-difference Hessian does not grow by the
    h^2 ratio from h to 2h: the Hessian is kept at h and flagged
    'hessian_step_scaling'."""


def check_step_scaling(info, ratio=HESSIAN_FD_STEP_RATIO):
    """Flag ('hessian_step_scaling', warned as `HessianStepScaling`, in
    `info['flags']`) where the asymmetry at 2h is not the one at h times an
    h^2 ratio; `info['hessian_step_scaling']` is False within it.

    Truncation of a smooth surface grows the asymmetry fourfold per doubling;
    a surface rough on the step's scale grows it less, force noise shrinks it.
    Records `step_ratio` in `info`. The Hessian is kept: the verdict is on how
    far to trust it, and a numerical event does not throw the forces away.
    """
    r = info['asymmetry_2h'] / max(info['asymmetry'], 1e-300)
    info['step_ratio'] = r
    lo, hi = ratio
    info['hessian_step_scaling'] = not (lo <= r <= hi)
    if not info['hessian_step_scaling']:
        return
    flag('hessian_step_scaling',
         f'the Hessian asymmetry grows by {r:.2f} from h = {info["step"]:.1e} '
         f'to 2h ({info["asymmetry"]:.2e} -> {info["asymmetry_2h"]:.2e} '
         f'Ha/Bohr^2), outside the [{lo}, {hi}] an O(h^2) truncation gives: the '
         f'step is outside the surface\'s Taylor radius or the forces are '
         f'noisy, and the force constants at this step are not converged; '
         f'they are kept, and flagged', HessianStepScaling,
         into=info.setdefault('flags', []))
