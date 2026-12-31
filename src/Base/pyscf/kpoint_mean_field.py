"""The orbitals of a k-point mean field of pyscf, without the levels that are none.

In a nearly linearly dependent basis pyscf drops combinations of the basis functions, at each k-point as many as
have an overlap eigenvalue below a threshold: from 2.13 on by itself, before only after `remove_linear_dep_`. Before
2.13 the arrays of the k-points then have fewer entries. From 2.13 on they keep the length of the basis, and the free
places hold a level of 1e30 Ha with a zero orbital. A route
that takes those for orbitals gives nonsense, so whatever reads a k-point mean field reads it through here:
`without_placeholders` for a route that goes on with the mean field, `kept_orbitals` for the arrays alone.

A k-point can keep fewer orbitals than another. Arrays with one length for all k-points then have places without an
orbital: the level is NaN, the orbital zero, the occupation 0. NaN is the mask. A sum over orbitals
gives such a place no weight, and a range over levels leaves it out (`only_levels`).
"""
import numpy as np

from src.Base.numerical_flags import collecting, flag

# orbital energies above this are the placeholders pyscf pads a pruned spectrum with (Ha)
PLACEHOLDER_ENERGY = 1e20


class PlaceholderLevelsDropped(UserWarning):
    """A k-point mean field has fewer orbitals than basis functions, and its placeholder levels were left out."""


def kept_orbitals(mf):
    """(mo_energy, mo_coeff, mo_occ) of a restricted k-point mean field, one array per k-point,
    without the placeholders of a pruned spectrum, so of different lengths where pyscf kept
    another number of orbitals at another k-point."""
    if np.ndim(mf.mo_energy[0]) != 1:
        raise ValueError('a restricted k-point reference (KRHF/KRKS) is required')
    keep = [np.abs(e) < PLACEHOLDER_ENERGY for e in mf.mo_energy]
    return ([np.asarray(e)[m] for e, m in zip(mf.mo_energy, keep)],
            [np.asarray(c)[:, m] for c, m in zip(mf.mo_coeff, keep)],
            [np.asarray(f)[m] for f, m in zip(mf.mo_occ, keep)])


def only_levels(mo_energy, *others):
    """`mo_energy` and the arrays `others` of its shape without the places that hold no orbital, flat; as they are where
    every place has one. With `others` a tuple."""
    e = np.asarray(mo_energy)
    there = ~np.isnan(e)
    out = tuple(np.asarray(x) if there.all() else np.asarray(x)[there] for x in (e, *others))
    return out if others else out[0]


def refuse_no_orbital(mo_energy, k, states):
    """Refuses `states`, one level or several, of k-point k where one is a place without an orbital."""
    for n in np.atleast_1d(states):
        if np.isnan(mo_energy[k][n]):
            raise ValueError(f'there is no level {n} at k-point {k}: the mean field keeps {len(only_levels(mo_energy[k]))} '
                             'orbitals there and more at another k-point, since its basis is nearly linearly dependent')


def without_placeholders(mf, unequal='fill'):
    """The k-point mean field `mf` as the one-shot routes take it: `mf` itself if every k-point has the same number of
    orbitals and none is a placeholder, else a shallow copy with the orbitals of `kept_orbitals`, which shares its
    integrals; `mf` keeps its own.

    What was left out is said by the flag 'pbc_placeholder_levels', as a warning once for each set of levels; a later
    call hands the entry to the `collecting` block it runs in.

    unequal: what becomes of another number of orbitals at another k-point. 'fill': arrays as long as the largest number,
    with NaN for a level that is not there (module docstring). 'lists': one array for each k-point, of its own length.
    'refuse': an error, for a route whose blocks need the same number."""
    # NaN counts too: this copy has been made before, or a level is broken
    left_out = [~(np.abs(e) < PLACEHOLDER_ENERGY) for e in mf.mo_energy]
    kept = [int(np.size(p) - np.count_nonzero(p)) for p in left_out]
    same = min(kept) == max(kept)
    if unequal == 'refuse' and not same:
        raise ValueError(
            f'the mean field keeps between {min(kept)} and {max(kept)} orbitals at a k-point ({kept} in the order of its '
            'k-points): the basis is nearly linearly dependent, and pyscf drops another number of its combinations at '
            'another k-point. This route needs the same number at each. Converge the mean field again in a basis without '
            'the most diffuse functions, or with a threshold below or above the overlap eigenvalues in question at every '
            'k-point: pyscf.scf.hf.overlap_zero_eigenvalue_threshold from pyscf 2.13 on, before that the one given to '
            'pyscf.scf.addons.remove_linear_dep_.')
    if not any(p.any() for p in left_out) and (same or unequal == 'lists'):
        return mf
    orbitals = kept_orbitals(mf)
    if any(np.any(np.asarray(c)[:, p]) for c, p in zip(mf.mo_coeff, left_out)):
        raise ValueError(f'an orbital of this mean field has a level that is no number, or beyond {PLACEHOLDER_ENERGY:g} Ha')
    broken = [np.isnan(e) for e in mf.mo_energy]
    if unequal == 'fill' and not same and all(len(p) == max(kept) and np.array_equal(p, b) for p, b in zip(left_out, broken)):
        return mf                                                       # filled up before
    if not any(b.any() for b in broken):
        _say_what_was_dropped(mf, kept, unequal)
    # of pyscf's own objects copy.copy would lose the output stream
    reduced = type(mf).__new__(type(mf))
    vars(reduced).update(vars(mf))
    if unequal == 'fill' or same:
        orbitals = [_one_length(x, max(kept), level) for x, level in zip(orbitals, (np.nan, 0.0, 0.0))]
    reduced.mo_energy, reduced.mo_coeff, reduced.mo_occ = orbitals
    return reduced


def _one_length(arrays, n, value):
    """One array of `arrays`, one for each k-point, whose last axes are filled up to n places with `value`."""
    if all(np.shape(x)[-1] == n for x in arrays):
        return np.array(arrays)
    return np.array([np.concatenate([x, np.full(x.shape[:-1] + (n - x.shape[-1],), value)], axis=-1) for x in arrays])


def _say_what_was_dropped(mf, kept, unequal):
    """The flag 'pbc_placeholder_levels' for the levels `mf` has now; `mf` remembers which were warned of."""
    dropped = [len(e) - n for e, n in zip(mf.mo_energy, kept)]
    text = []
    if any(dropped):
        where = ', '.join(f'{n} at k-point {k}' for k, n in enumerate(dropped) if n)
        text.append(f'{sum(dropped)} levels of this mean field are placeholders of pyscf for combinations of a nearly linearly '
                    f'dependent basis that it dropped ({where}). They are no orbitals and are left out.')
    if min(kept) < max(kept) and unequal == 'fill':
        text.append(f'The k-points keep between {min(kept)} and {max(kept)} orbitals. Where one keeps fewer, results for each '
                    'level hold NaN in the places that are left.')
    if not text:
        return
    text = ' '.join(text)
    if getattr(mf, '_placeholders_told', None) is mf.mo_energy:
        with collecting([]) as again:            # reaches the record of this caller, without a second warning
            again.append({'flag': 'pbc_placeholder_levels', 'message': text})
    else:
        flag('pbc_placeholder_levels', text, PlaceholderLevelsDropped, stacklevel=4)
        mf._placeholders_told = mf.mo_energy
