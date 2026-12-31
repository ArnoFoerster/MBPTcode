"""Labelling states: the BSE roots at one geometry, how much of each is charge
transfer and which point-group irrep it belongs to, and where the orbital a
quasiparticle removes or adds an electron lives.

None of the three is a surface property -- they need the eigenvectors, not
just one energy -- so `roots` and `ct_character` take a BSE chain rather than
a `PotentialEnergySurface`. They are what turns a list of numbers into
assigned states: a solvatochromic shift is only interpretable per state, and
telling a charge-transfer root from a local one is what makes the shift a
prediction rather than a coincidence.

The irrep label is the direct product Gamma_i (x) Gamma_a over the transition
amplitude. Every abelian point group -- Cs, C2v, C2h, D2h, ... -- turns that
product into an XOR of pyscf's irrep ids, and the result need not be an
orbital irrep at all: a totally symmetric-forbidden product such as
A2 = B2 (x) B1 can label a root even when the basis carries no A2 orbital.
Selecting a root by this label rather than by energy order or oscillator
strength matters because a solver reports the lowest root OF A GIVEN
SYMMETRY, not the lowest root outright, and a symmetry-forbidden transition
has zero oscillator strength regardless of where its energy ranks.

QUASIPARTICLE ORBITALS are labelled by fragment ("Li 2s-like" against
"carbonate pi*" for the electron an attachment adds). A canonical orbital near
a near-degeneracy is an arbitrary rotation within it, and its Loewdin
population then reports a mixture that belongs to neither state, so the label
is read through Pipek-Mezey localized orbitals (Pipek and Mezey, J. Chem.
Phys. 90, 4916 (1989)) of a window around the frontier: each localized orbital
belongs to one fragment by its population, and the quasiparticle orbital's
weight on a fragment is its weight on that fragment's localized orbitals. The
Loewdin population of the canonical orbital stays beside it as the cross-check.
The same localized set is the reference a geometry scan follows the orbital
by (`orbital_fingerprint`, `track_orbital`), and `quasiparticle_order` says
whether the orbital is the lowest-energy process at all.
"""
import numpy as np
import scipy.optimize
from pyscf import lo, scf as pyscf_scf, symm
from pyscf.symm.geom import PointGroupSymmetryError

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (CHARACTER_WINDOW, LOCALIZED_ASSIGNMENT_FLOOR,
                                         PURITY_FLOOR, QP_ORDER_SEARCH,
                                         ROOT_CHANNEL_IMPURITY_MAX,
                                         SYMMETRY_BLOCK_TOL)
from src.gradients.state_identity import (frontier_window, localized_window,
                                          orbital_channel)
from src.gradients.surface import require


def roots(chain, mol=None, mf=None):
    """(Omega, X, Y, nocc) -- every BSE root at one geometry, not just `state`.

    A chain's `excitation` returns one root. This is the same forward pass with
    the whole spectrum kept, and it works unchanged on the gas-phase and the
    solvated chain.
    """
    return require(chain, 'excited_states', 'characters.roots')(mol, mf)


def ct_character(chain, mf, xn, yn, fragment_atoms):
    """Per-root charge-transfer weight: hole on the fragment, electron off it.

    Loewdin-populates every MO on `fragment_atoms` (p_A(p) in [0, 1]) and
    contracts the Casida amplitudes with the product of the hole's and the
    electron's fragment weights:

        CT_n = sum_ia (|X_ia|^2 + |Y_ia|^2) [ p_A(i) (1 - p_A(a))
                                            + (1 - p_A(i)) p_A(a) ] / norm

    so 0 is a purely intrafragment excitation and 1 a complete interfragment
    transfer. Crude by design -- it needs no relaxed density and no dipole --
    and it is only used to LABEL roots, never to compute one.
    """
    p_a = fragment_populations(mf.mol, mf.mo_coeff, [fragment_atoms],
                               method='lowdin', ovlp=mf.get_ovlp())[:, 0]

    nocc = chain.nocc
    nvirt = len(p_a) - nocc
    ph = p_a[:nocc][:, None]
    pe = p_a[nocc:][None, :]
    weight = (ph * (1.0 - pe) + (1.0 - ph) * pe).reshape(-1)
    amp = (np.asarray(xn) ** 2 + np.asarray(yn) ** 2)     # (n_ov, nroots)
    assert amp.shape[0] == nocc * nvirt
    return (weight @ amp) / amp.sum(axis=0)


def orbital_irreps(mol, mo_coeff):
    """(irrep ids, irrep names) per molecular orbital."""
    ids = np.asarray(symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb,
                                         mo_coeff))
    names = list(symm.label_orb_symm(mol, mol.irrep_name, mol.symm_orb,
                                     mo_coeff))
    return ids, names


def root_irreps(mol, mo_coeff, nocc, X, Y):
    """Per root: (irrep name, purity, dominant (i, a), its weight).

    Purity is the share of sum (X+Y)^2 carried by the winning product channel.
    X + Y rather than X alone: it is the transition density's combination, and
    it is what the oscillator strength and the symmetry both read.
    """
    ids, names = orbital_irreps(mol, mo_coeff)
    return _labelled(mol.groupname, ids, names, nocc, X, Y)


def _labelled(groupname, ids, names, nocc, X, Y):
    """`root_irreps` on orbitals labelled `ids`/`names` already."""
    nvirt = len(ids) - nocc
    # abelian groups only, where the direct product is an XOR of the ids
    channel = ids[:nocc, None] ^ ids[None, nocc:]
    labels = np.unique(channel)
    X, Y = np.asarray(X), np.asarray(Y)
    out = []
    for n in range(X.shape[1]):
        amp = (X[:, n] + Y[:, n]).reshape(nocc, nvirt)
        w = amp ** 2
        weights = np.array([w[channel == k].sum() for k in labels])
        total = weights.sum()
        k = labels[weights.argmax()]
        i, a = np.unravel_index(np.abs(amp).argmax(), amp.shape)
        out.append(dict(
            irrep=symm.irrep_id2name(groupname, int(k)),
            purity=float(weights.max() / total) if total > 0 else 0.0,
            occ=int(i), virt=int(nocc + a),
            occ_irrep=names[i], virt_irrep=names[nocc + a],
            weight=float(abs(amp[i, a]))))
    return out


#: the abelian subgroup a linear molecule or an atom is labelled in
LINEAR_SUBGROUPS = {'Dooh': 'D2h', 'Coov': 'C2v', 'SO3': 'D2h'}


def symmetric_copy(mol):
    """`mol` built with its point-group symmetry, in pyscf's largest abelian
    subgroup (D2h or C2v for a linear molecule or an atom), in the SAME frame
    as `mol` (pyscf keeps the input orientation and expresses its
    symmetry-adapted orbitals there), or None where the geometry has none.

    A nearly linear geometry (a walk's minimum a few 1e-4 Angstrom off the
    axis) can pass pyscf's group detection as linear and then fail the
    subgroup's stricter atom matching: it has no symmetry to label in either,
    so it is None as well. So is one whose subgroup in pyscf has no
    symmetry-adapted basis (S6 in C3, S8 in C4)."""
    sym = mol.copy()
    sym.symmetry, sym.verbose, sym.output = True, 0, None
    try:
        sym.build(False, False)
        if sym.groupname in LINEAR_SUBGROUPS:
            sym.symmetry_subgroup = LINEAR_SUBGROUPS[sym.groupname]
            sym.build(False, False)
    except PointGroupSymmetryError:
        return None
    except KeyError as exc:
        # pyscf's table of operations has no entry for such a subgroup
        if exc.args == (sym.groupname,):
            return None
        raise
    if sym.groupname == 'C1':
        return None
    assert np.array_equal(sym.atom_coords(), mol.atom_coords())
    return sym


def _irrep_weights(sym, mo_coeff, s):
    """(n_irrep, nmo): each orbital's weight on each irrep, summing to 1 for
    an orbital inside the basis."""
    out = []
    for c in sym.symm_orb:
        csc = c.T @ s @ mo_coeff
        out.append(np.einsum('ij,ij->j', csc, np.linalg.solve(c.T @ s @ c, csc)))
    return np.array(out)


def _adapting_rotation(sym, mo_coeff, mo_energy, s, part):
    """U on the orbitals `part` (a slice): within every run of orbitals whose
    neighbouring energies are closer than SYMMETRY_BLOCK_TOL, the rotation
    that makes each irrep-pure; the identity elsewhere."""
    idx = np.arange(len(mo_energy))[part]
    u = np.eye(len(idx))
    e = np.asarray(mo_energy)[idx]
    cuts = np.flatnonzero(np.diff(e) >= SYMMETRY_BLOCK_TOL) + 1
    for blk in np.split(np.arange(len(idx)), cuts):
        if len(blk) < 2:
            continue
        cb = mo_coeff[:, idx[blk]]
        label_op = np.zeros((len(blk), len(blk)))
        for k, c in enumerate(sym.symm_orb):
            csc = c.T @ s @ cb
            label_op += k * (csc.T @ np.linalg.solve(c.T @ s @ c, csc))
        u[np.ix_(blk, blk)] = np.linalg.eigh(label_op)[1]
    return u


def _adapted_roots(channel, omega, X, Y):
    """(X, Y) with the mixed roots of every run of roots whose neighbouring
    energies are closer than SYMMETRY_BLOCK_TOL rotated among themselves into
    channel-pure roots: a solver returns any rotation within a degenerate pair
    of roots (the Au and B1u halves of a Delta_u).

    A root that is channel-pure already (ROOT_CHANNEL_IMPURITY_MAX) is left as
    it is, so two roots of different irreps that are only close in energy keep
    their labels in the order of `omega`. Each rotated root takes the place of
    the mixed root it overlaps most."""
    X, Y = X.copy(), Y.copy()
    order = np.argsort(omega)
    om = np.asarray(omega)[order]
    cuts = np.flatnonzero(np.diff(om) >= SYMMETRY_BLOCK_TOL) + 1
    flat = channel.ravel()
    labels = np.unique(flat)
    for blk in np.split(order, cuts):
        if len(blk) < 2:
            continue
        v = X[:, blk] + Y[:, blk]
        weights = np.array([(v[flat == lab] ** 2).sum(axis=0) for lab in labels])
        total = weights.sum(axis=0)
        mixed = total - weights.max(axis=0) > ROOT_CHANNEL_IMPURITY_MAX * total
        blk, v = blk[mixed], v[:, mixed]
        if len(blk) < 2:
            continue
        label_op = sum(k * (v[flat == lab].T @ v[flat == lab])
                       for k, lab in enumerate(labels))
        u = np.linalg.eigh(label_op)[1]
        u = u[:, scipy.optimize.linear_sum_assignment(u ** 2, maximize=True)[1]]
        # several roots of one channel: the rotation among them closest to the roots as they came, not eigh's own
        channel_of = np.argmax([((v[flat == lab] @ u) ** 2).sum(axis=0) for lab in labels], axis=0)
        for k in np.unique(channel_of):
            same = np.flatnonzero(channel_of == k)
            w, _, vt = np.linalg.svd(u[np.ix_(same, same)])
            u[:, same] = u[:, same] @ (w @ vt).T
        X[:, blk], Y[:, blk] = X[:, blk] @ u, Y[:, blk] @ u
    return X, Y


def symmetry_labels(mol, mo_coeff, mo_energy, nocc, omega, X, Y):
    """{'group', 'orbital_purity', 'roots'}: the `root_irreps` labels of the
    roots (omega, X, Y) on the closed-shell mean field (mo_coeff, mo_energy) of
    `mol`, a molecule built with or without symmetry; None where its geometry
    has no point-group symmetry.

    The orbitals are labelled by their largest irrep weight, after each
    degenerate block of the occupied and of the virtual orbitals is rotated
    into irrep-pure orbitals (`_adapting_rotation`) and the amplitudes with it,
    X' = U_occ^T X U_virt; then the mixed roots of each degenerate block are
    rotated into channel-pure roots (`_adapted_roots`), the others kept. The dominant (occ, virt) pair is in
    the rotated orbitals, which are the mean field's own outside degenerate
    blocks.
    'orbital_purity' is the smallest orbital's largest irrep weight: below
    PURITY_FLOOR the geometry or the SCF breaks the symmetry and no label is
    meaningful.
    """
    sym = symmetric_copy(mol)
    if sym is None:
        return None
    mo_coeff = np.asarray(mo_coeff)
    nmo = mo_coeff.shape[1]
    s = mol.intor_symmetric('int1e_ovlp')
    u_o = _adapting_rotation(sym, mo_coeff, mo_energy, s, slice(0, nocc))
    u_v = _adapting_rotation(sym, mo_coeff, mo_energy, s, slice(nocc, nmo))
    c = np.hstack([mo_coeff[:, :nocc] @ u_o, mo_coeff[:, nocc:] @ u_v])
    w = _irrep_weights(sym, c, s)
    ids = np.asarray(sym.irrep_id)[w.argmax(axis=0)]
    names = [symm.irrep_id2name(sym.groupname, int(k)) for k in ids]
    nvirt = nmo - nocc

    def rotated(A):
        A = np.asarray(A)
        return np.stack([(u_o.T @ A[:, n].reshape(nocc, nvirt) @ u_v).ravel()
                         for n in range(A.shape[1])], axis=1)
    channel = ids[:nocc, None] ^ ids[None, nocc:]
    X, Y = _adapted_roots(channel, omega, rotated(X), rotated(Y))
    return {'group': sym.groupname,
            'orbital_purity': float(w.max(axis=0).min()),
            'roots': _labelled(sym.groupname, ids, names, nocc, X, Y)}


def spectrum_symmetry(ev):
    """The `symmetry_labels` of every spin's spectrum in the evaluation `ev`
    (a `StateEvaluation`, closed shell), as a record: {'group',
    'orbital_purity', spin: [{'omega' (Ha), 'irrep', 'purity', 'occ', 'virt',
    'occ_irrep', 'virt_irrep', 'weight'}, ...] in the solver's root order};
    None where the geometry has no point-group symmetry. Labels only: nothing
    evaluated, nothing selected."""
    mf = ev.mf
    nocc = ev.mol.nelectron // 2
    out = None
    for spin in sorted(ev.spectrum):
        omega, X, Y = ev.spectrum[spin]
        got = symmetry_labels(ev.mol, mf.mo_coeff, mf.mo_energy, nocc,
                              omega, X, Y)
        if got is None:
            return None
        if out is None:
            out = {'group': got['group'], 'orbital_purity': got['orbital_purity']}
        out[spin] = [{'omega': float(w), **r}
                     for w, r in zip(np.asarray(omega), got['roots'])]
    return out


def leading_pairs(ev):
    """{spin: [{'omega' (Ha), 'occ', 'virt', 'weight'}, ...]} of every root in
    the evaluation `ev` (closed shell), in the solver's root order: the
    largest element of X + Y on the mean field's own orbitals, counted from 0
    over all of them. Unlike `spectrum_symmetry` it needs no point group;
    inside a degenerate shell the orbital it names is arbitrary."""
    nocc = ev.mol.nelectron // 2
    out = {}
    for spin in sorted(ev.spectrum):
        omega, X, Y = ev.spectrum[spin]
        v = np.asarray(X) + np.asarray(Y)
        nvirt = v.shape[0] // nocc
        rows = []
        for n, w in enumerate(np.asarray(omega)):
            at = int(np.abs(v[:, n]).argmax())
            rows.append({'omega': float(w), 'occ': at // nvirt,
                         'virt': nocc + at % nvirt,
                         'weight': float(abs(v[at, n]))})
        out[spin] = rows
    return out


def select(mol, mo_coeff, nocc, omega, X, Y, target_irrep):
    """(index of the LOWEST root with `target_irrep`, the per-root labels).

    Lowest-of-symmetry, because that is the convention QUEST reports. Returns
    index None when the symmetry does not appear among the roots computed,
    which means too few were asked for -- a caller that silently fell back to
    root 0 would report a different state's energy under the right label.
    """
    labels = root_irreps(mol, mo_coeff, nocc, X, Y)
    for n in np.argsort(np.asarray(omega)):
        if labels[int(n)]['irrep'] == target_irrep:
            return int(n), labels
    return None, labels


def impure(labels):
    """Roots whose symmetry label is not trustworthy, as (index, purity)."""
    return [(n, r['purity']) for n, r in enumerate(labels)
            if r['purity'] < PURITY_FLOOR]


def fragment_populations(mol, orbitals, fragments, method='meta_lowdin',
                         ovlp=None):
    """(norb, nfrag) population of each column of `orbitals` on each fragment.

    Counted in an orthogonal AO basis, so a normalized orbital's populations
    over a partition of the atoms sum to one: 'lowdin' is S^1/2 C, and
    'meta_lowdin' is pyscf's `lo.orth_ao(mol, 'meta_lowdin')`, the basis
    pyscf's Pipek-Mezey functional counts its own atomic populations in.

    fragments: a sequence of atom-index lists.
    """
    s = mol.intor_symmetric('int1e_ovlp') if ovlp is None else ovlp
    orbitals = np.asarray(orbitals, float)
    if method == 'lowdin':
        w, u = np.linalg.eigh(s)
        coeff = (u * np.sqrt(w)) @ u.T @ orbitals
    elif method == 'meta_lowdin':
        coeff = lo.orth_ao(mol, 'meta_lowdin', s=s).T @ s @ orbitals
    else:
        raise ValueError(f"method must be 'lowdin' or 'meta_lowdin', got "
                         f"{method!r}")
    aoslices = mol.aoslice_by_atom()
    out = np.zeros((orbitals.shape[1], len(fragments)))
    for f, atoms in enumerate(fragments):
        idx = np.concatenate([np.arange(aoslices[a][2], aoslices[a][3])
                              for a in atoms])
        out[:, f] = (coeff[idx] ** 2).sum(axis=0)
    return out


def _named_partition(mol, fragments):
    """(names, atom lists) of `fragments`, checked to partition the atoms."""
    names, atoms = list(fragments), [list(v) for v in fragments.values()]
    flat = sorted(a for group in atoms for a in group)
    if flat != list(range(mol.natm)):
        raise ValueError(
            f'fragments must partition the {mol.natm} atoms, each exactly '
            f'once, for the weights to sum to one; got {dict(fragments)}')
    return names, atoms


def quasiparticle_character(mf, orbital, fragments, window=CHARACTER_WINDOW,
                            spin=None, mo_coeff=None, pop_method='meta_lowdin'):
    """Where the orbital a quasiparticle removes or adds an electron lives.

    Localizes `window` canonical orbitals on the orbital's own side of the gap
    (Pipek-Mezey, `localized_window`), assigns each localized orbital to the
    fragment carrying the largest share of its population, and returns the
    orbital's weight on each fragment's localized orbitals. The localized set
    spans the window, so the weights sum to one exactly. Occupied and virtual
    orbitals are never localized together: that would mix the hole's and the
    particle's character into one label.

    fragments: {name: atom indices}, a partition of the atoms.
    spin: the channel of an unrestricted reference.
    mo_coeff: the orbitals, in place of the mean field's -- a qsGW-rotated set.

    Returns a dict: `weights` {fragment: weight} from the localized orbitals,
    `lowdin` {fragment: Loewdin population of the canonical orbital} as the
    cross-check, `dominant` the fragment of largest weight, `localized` one
    record per localized orbital (its fragment, its population there, the
    orbital's weight on it), and `unassigned` the localized orbitals whose
    largest fragment population is below LOCALIZED_ASSIGNMENT_FLOOR -- a label
    that leans on one of those is not clean.
    """
    names, atoms = _named_partition(mf.mol, fragments)
    coeff, nocc = orbital_channel(mf, spin, mo_coeff)
    start, stop = frontier_window(int(orbital), nocc, coeff.shape[1], int(window))
    s = mf.get_ovlp()
    local = localized_window(mf.mol, coeff[:, start:stop], pop_method)
    pops = fragment_populations(mf.mol, local, atoms, 'meta_lowdin', s)
    owner = pops.argmax(axis=1)
    amp = (local.T @ s @ coeff[:, int(orbital)]) ** 2
    weights = {n: float(amp[owner == f].sum()) for f, n in enumerate(names)}
    lowdin = fragment_populations(mf.mol, coeff[:, [int(orbital)]], atoms,
                                  'lowdin', s)[0]
    localized = [dict(fragment=names[int(owner[k])],
                      population=float(pops[k, owner[k]]),
                      weight=float(amp[k])) for k in range(len(amp))]
    return dict(orbital=int(orbital), spin=spin, window=(start, stop),
                weights=weights,
                lowdin={n: float(lowdin[f]) for f, n in enumerate(names)},
                dominant=max(weights, key=weights.get), localized=localized,
                unassigned=[k for k, r in enumerate(localized)
                            if r['population'] < LOCALIZED_ASSIGNMENT_FLOOR])


def quasiparticle_order(mf, orbital, energies, window=QP_ORDER_SEARCH,
                        spin_channel='alpha'):
    """Whether `orbital` is the lowest-energy removal or attachment, in eV.

    `energies(mf, states, spin_channel) -> ({orbital: eV}, reference
    diagnostics or None)` is the method's removal and attachment energies of
    `states` on `mf` (`gradients.gwbse.diagnostics.gw_qp_energies` for
    G0W0); they are asked for the `window` orbitals nearest the frontier on
    the orbital's side of the gap and the orbital itself. Warns when another
    orbital is the easier electron to remove (a higher occupied energy) or to
    add (a lower virtual one): G0W0 reorders states relative to the mean
    field, so a surface that follows a canonical index can be following the
    second-lowest process.

    Returns {'orbital', 'energies' {orbital: eV}, 'lowest_process',
    'reordered', 'reference_diagnostics'} -- the last what `energies` said of
    the reference (an unrestricted one's spin contamination and stability
    flags), None for none.
    """
    unrestricted = isinstance(mf, pyscf_scf.uhf.UHF)
    spin = (0 if spin_channel == 'alpha' else 1) if unrestricted else None
    coeff, nocc = orbital_channel(mf, spin, None)
    start, stop = frontier_window(int(orbital), nocc, coeff.shape[1], int(window))
    states = sorted(set(range(start, stop)) | {int(orbital)})
    found, diagnostics = energies(mf, states, spin_channel if unrestricted else None)
    energies = {p: float(found[p]) for p in states}
    pick = max if int(orbital) < nocc else min
    lowest = pick(energies, key=energies.get)
    if lowest != int(orbital):
        kind = 'removal' if int(orbital) < nocc else 'attachment'
        flag(
            'qp_process_reordered',
            f'orbital {orbital} is not the lowest-energy {kind}: orbital '
            f'{lowest} is, at {energies[lowest]:.3f} eV against '
            f'{energies[int(orbital)]:.3f} eV. A surface following orbital '
            f'{orbital} follows the higher-energy process.', RuntimeWarning,
            stacklevel=2)
    return dict(orbital=int(orbital), energies=energies,
                lowest_process=lowest, reordered=lowest != int(orbital),
                reference_diagnostics=diagnostics)


def surface_order(surface, energies, mol=None, window=QP_ORDER_SEARCH):
    """`quasiparticle_order` for a charged-excitation surface at `mol`.

    The surface's own mean field -- through its environment, so a solvated
    surface is audited in its continuum -- and the orbital its declared
    `ChargedExcitation` names; `energies` the method's (`quasiparticle_order`).
    Run it at the reference geometry before an optimization or a scan follows
    that orbital.
    """
    _, mf = surface.mean_field(mol)
    return quasiparticle_order(mf, surface.physics_excitation.orbital, energies,
                               window)
