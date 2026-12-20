"""Frozen natural virtuals (FNO): one module for every truncated-virtual coupled-cluster run.

The kept virtual space holds the natural orbitals of a virtual density built from the ground state and the target
states (ground-state FNO: Taube, Bartlett, Collect. Czech. Chem. Commun. 70, 837 (2005); each target state adds its
own density):
    D_ab = D^MP2_ab + sum_n D^n_ab,
    D^MP2_ab = sum_ijc [2 t_ij^ac t_ij^bc - t_ij^ac t_ij^cb],   t_ij^ab = (ai|bj) / (e_i + e_j - e_a - e_b),
    D^n_ab   (excited state)        = sum_i r_ai r_bi + sum_ijc [r_ij^ac r_ij^bc + 1/2 r_ij^ac(aa) r_ij^bc(aa)],
    D^n_ab   (electron attachment)  = r_a r_b + sum_jc [r_jac r_jbc + r_jca r_jcb],
each state normalized to <R|R> = 1 (excited) or unit trace (attached); combined_density scales every part to unit
trace, so the ground state and each state weigh the same.

natural_virtuals keeps the natural orbitals of largest occupation. Optionally it first forces in one orbital per
target state (the leading natural orbital of that state's density: the attached orbital of an EA state, which MP2
alone can drop) and takes the rest from the complement; with orbital symmetry labels every step stays inside one
irrep. Kept and dropped orbitals are each semicanonical (the virtual Fock block diagonal in their span), so the
energy denominators stay diagonal. The occupied space is untouched: every ionised orbital stays.

Users: the EE-CC3 family takes everything beyond CC2 as an increment from the truncated space,
w = w_CC2(full) + [w_method(FNO) - w_CC2(FNO)] (drivers/ee.py fno_space); the IP/EA-EOM-CCSDT reference runs take
w = w_CCSDT(FNO) + [w_CC3(full) - w_CC3(FNO)].

    dv = fno.mp2_virtual_density(b, eps, no)                    # b: MO DF factors (naux, n, n)
    states = [fno.ea_state_density(r1, r2) for r1, r2 in targets]   # the target EA-EOM-CCSD states
    d = fno.combined_density(dv, states)
    cut = numerics.cc3                                           # its fno_fraction or fno_threshold
    u, e, occ, info = fno.natural_virtuals(d, eps[no:], lambda occ: fno.kept_count(occ, cut), forced=states,
                                           irreps=orbsym_vir)
"""
import numpy as np

# a forced orbital that keeps less than this norm after projection on the complement of the earlier ones is the
# attached orbital of an earlier state again (two states attaching to one orbital) and is not added twice
FORCED_DEPENDENCE_FLOOR = 1e-3
CANONICAL_WEIGHTS_REPORTED = 8


def mp2_virtual_density(b, eps, no):
    """RI-MP2 virtual density of a closed shell from MO DF factors b (naux, n, n)."""
    eo, ev = eps[:no], eps[no:]
    bov = b[:, no:, :no]
    t = np.einsum('Qai,Qbj->abij', bov, bov, optimize=True)
    t /= (eo[None, None, :, None] + eo[None, None, None, :] - ev[:, None, None, None] - ev[None, :, None, None])
    return 2.0 * np.einsum('acij,bcij->ab', t, t, optimize=True) - np.einsum('acij,cbij->ab', t, t, optimize=True)


def state_virtual_density(r1, r2):
    """Virtual density of a right excited-state vector (r1 (v,o); r2 = (aaaa, abab)), normalized to <R|R> = 1."""
    norm = 2.0 * np.vdot(r1, r1) + 0.5 * np.vdot(r2[0], r2[0]) + np.vdot(r2[1], r2[1])
    d = r1 @ r1.T + np.einsum('acij,bcij->ab', r2[1], r2[1], optimize=True)
    d += 0.5 * np.einsum('acij,bcij->ab', r2[0], r2[0], optimize=True)
    return d / norm


def ea_state_density(r1, r2):
    """Virtual density of a restricted EA-EOM state with r1 (v,) and r2 (o, v, v) (pyscf layout: hole j,
    particles a and b), unit trace. Both particle slots of r2 enter, so the density is positive semidefinite."""
    d = np.outer(r1, r1) + np.einsum('jab,jcb->ac', r2, r2, optimize=True) \
        + np.einsum('jba,jbc->ac', r2, r2, optimize=True)
    d = 0.5 * (d + d.T)
    return d / np.trace(d)


def combined_density(mp2, states=()):
    """D_MP2 + sum of the state densities, every part scaled to unit trace first."""
    out = mp2 / np.trace(mp2)
    for d in states:
        out = out + d / np.trace(d)
    return out


def kept_count(occupations, cut):
    """Kept virtuals from the natural occupations (largest first) and the Numerics section `cut` that holds
    fno_fraction and fno_threshold (cc3): round(fno_fraction * n), else the occupations above fno_threshold, else
    all; at least 1."""
    occupations = np.asarray(occupations)
    n_vir = len(occupations)
    if cut.fno_fraction is not None:
        n = int(round(cut.fno_fraction * n_vir))
    elif cut.fno_threshold is not None:
        n = int(np.sum(occupations > cut.fno_threshold))
    else:
        n = n_vir
    return min(max(n, 1), n_vir)


def _blocks(irreps, n):
    if irreps is None:
        return [np.arange(n)]
    irreps = np.asarray(irreps)
    return [np.flatnonzero(irreps == g) for g in dict.fromkeys(irreps.tolist())]


def _semicanonical(eps, vecs):
    if vecs.shape[1] == 0:
        return np.zeros(0), vecs
    e, rot = np.linalg.eigh(vecs.T @ np.diag(eps) @ vecs)
    return e, vecs @ rot


def natural_virtuals(density, eps_v, n_keep, forced=(), irreps=None):
    """Semicanonical frozen natural virtuals: (U (nv, nv), orbital energies (nv,), natural occupations, info).
    The first n_keep columns of U are kept, the rest dropped (n_keep: a count, or a function of the natural
    occupations, largest first, returning it, e.g. lambda occ: kept_count(occ, numerics.cc3)); both groups ascend
    in energy. forced: densities whose leading natural orbital is forced into the kept space first (one per
    density, inside its strongest irrep);
    irreps: labels of the canonical virtuals (info['irreps']: those of the new orbitals). Without forced orbitals
    and labels the kept block is computed exactly as the EE-CC3 FNO always did (bitwise)."""
    eps_v = np.asarray(eps_v, dtype=float)
    nv = len(eps_v)
    count = n_keep if callable(n_keep) else (lambda occ: n_keep)
    if not forced and irreps is None:
        occ, vec = np.linalg.eigh(density)
        order = np.argsort(occ)[::-1]
        occ, vec = occ[order], vec[:, order]
        n_keep = _checked(count(occ), nv)
        e_keep, keep = _semicanonical(eps_v, vec[:, :n_keep])
        e_drop, drop = _semicanonical(eps_v, vec[:, n_keep:])
        u, e = np.hstack([keep, drop]), np.concatenate([e_keep, e_drop])
        return u, e, occ, _info(u, n_keep, 0, None, density, forced)
    blocks = _blocks(irreps, nv)
    picked_forced = [[] for _ in blocks]
    for d in forced:
        best = None
        for k, b in enumerate(blocks):
            w, v = np.linalg.eigh(d[np.ix_(b, b)])
            if best is None or w[-1] > best[0]:
                best = (w[-1], k, v[:, -1])
        _, k, x = best
        for y in picked_forced[k]:
            x = x - y * (y @ x)
        if np.linalg.norm(x) > FORCED_DEPENDENCE_FLOOR:
            picked_forced[k].append(x / np.linalg.norm(x))
    n_forced = sum(len(f) for f in picked_forced)
    if callable(n_keep):
        n_keep = _checked(n_keep(np.sort(np.linalg.eigvalsh(density))[::-1]), nv)
    _checked(n_keep, nv)
    if n_forced > n_keep:
        raise ValueError(f'{n_forced} attached orbitals forced in, more than n_keep {n_keep}')
    cand = []
    for k, b in enumerate(blocks):
        f = np.array(picked_forced[k]).T.reshape(len(b), -1)
        q = np.linalg.svd(np.eye(len(b)) - f @ f.T)[0][:, :len(b) - f.shape[1]] if f.shape[1] else np.eye(len(b))
        w, v = np.linalg.eigh(q.T @ density[np.ix_(b, b)] @ q)
        cand += [(w[i], k, q @ v[:, i]) for i in range(len(w))]
    cand.sort(key=lambda c: -c[0])
    occ = np.array([c[0] for c in cand])
    picked = [[] for _ in blocks]
    for _, k, x in cand[:n_keep - n_forced]:
        picked[k].append(x)
    cols, eps, labels, kept = [], [], [], []
    for k, b in enumerate(blocks):
        keep_b = np.array(picked_forced[k] + picked[k]).T.reshape(len(b), -1)
        drop_b = np.linalg.svd(np.eye(len(b)) - keep_b @ keep_b.T)[0][:, :len(b) - keep_b.shape[1]]
        for is_kept, vecs in ((True, keep_b), (False, drop_b)):
            e, x = _semicanonical(eps_v[b], vecs)
            full = np.zeros((nv, x.shape[1]))
            full[b] = x
            cols.append(full)
            eps.append(e)
            kept.append(np.full(len(e), is_kept))
            labels += [None if irreps is None else np.asarray(irreps)[b[0]]] * len(e)
    u, e, kept = np.hstack(cols), np.concatenate(eps), np.concatenate(kept)
    order = np.lexsort((e, ~kept))
    u, e = u[:, order], e[order]
    labels = None if irreps is None else np.asarray(labels, dtype=object)[order]
    return u, e, occ, _info(u, n_keep, n_forced, labels, density, forced)


def _checked(n_keep, nv):
    if not 0 < n_keep <= nv:
        raise ValueError(f'n_keep {n_keep} outside 1..{nv}')
    return int(n_keep)


def _info(u, n_keep, n_forced, labels, density, forced):
    uk = u[:, :n_keep]
    frac = lambda d: float(np.trace(uk.T @ d @ uk) / np.trace(d))
    return dict(n_vir=int(u.shape[0]), n_keep=int(n_keep), n_forced=int(n_forced), density_trace_kept=frac(density),
                forced_trace_kept=[frac(d) for d in forced], irreps=labels,
                canonical_weight_kept=[float(x) for x in np.sum(uk[:CANONICAL_WEIGHTS_REPORTED] ** 2, axis=1)])


def truncated_factors(b, no, u):
    """DF factors with the virtuals replaced by the columns of u."""
    nv = u.shape[0]
    t = np.zeros((no + nv, no + u.shape[1]))
    t[:no, :no] = np.eye(no)
    t[no:, no:] = u
    return np.einsum('Qpq,pr,qs->Qrs', b, t, t, optimize=True)

