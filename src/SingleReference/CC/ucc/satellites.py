"""Satellite states of the cation by symmetry and configuration, from the restricted IP-UCC and Dyson-UCC solvers.

A satellite is a doublet cation state named by its abelian symmetry and its dominant 2h1p configuration; most carry
almost no 1h weight, so they are found by character, not by spectral weight. One rule for every method: among the
doublet roots, group exact degeneracies (one group per cation state); keep the groups whose degeneracy, 1h coupling
(allowed or symmetry-forbidden), irreps and dominant configuration class (the occupied shell, or the pair of shells,
carrying the largest 1h or 2h1p hole-pair weight) match the label; the n-th by energy is the satellite.

The reference is IP-UCCSD with two commutators on 1h + 2h1p, diagonalized in full per irrep. Its roots fix, per
irrep, how many roots a method converges (past the reference rank of every state of a label's class, plus
ucc.satellite_buffer) and give the start vectors. A method is a restricted IPUCC (1h + 2h1p + 3h2p, kmax 3: the
lowest roots of each irrep by Davidson) or a DysonUCC (cation roots are interior eigenvalues -IP below the middle of
the HF gap, found by the harmonic Davidson solve_harmonic); both share the reference's block layout.

    from pyscf import gto, scf
    from src.SingleReference.CC.ucc.dyson import DysonUCC
    from src.SingleReference.CC.ucc.satellites import SatelliteSearch
    mol = gto.M(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692', basis='6-31g', symmetry=True)
    mf = scf.RHF(mol).run()
    labels = [dict(label='2 2A1 (1b1)-2(4a1)1', cls=['nd:1', 'nd:1'], d=1, one_h=True, irreps=['A'], n=1)]
    search = SatelliteSearch(mf, labels, frozen_core=1)
    record = search.solve(DysonUCC(mf, rank=2, bch=2, kmax=3, frozen_core=1))
    print(record['satellites'][0]['ip_eV'])

A label is a dict: 'cls' the dominant class as two shell names, 'd' the degeneracy, 'one_h' whether the state couples
to 1h, 'irreps' the abelian irreps ('A' the totally symmetric one, '@shell' the irrep of a shell's first orbital, or
pyscf names; None for any), 'n' its rank among the matching states. Shells are the degenerate occupied levels counted
from the top within each kind: 'nd:k' nondegenerate, 'd2:k', 'd3:k'. The molecule needs symmetry=True; atoms and
linear molecules work in D2h or C2v, and for a linear molecule the second irrep of a Pi pair is copied from the first
with pi_x and pi_y exchanged instead of solved. A record passed to solve() keeps its converged irreps: a run that
stopped resumes from it.

The harmonic Davidson can converge true eigenpairs that are not the ones nearest below the shift. Every converged
Dyson irrep is therefore checked, without changing a root: a short probe on the operator deflated by the converged
vectors (harmonic_gap_probe) and, for an irrep of at most ucc.satellite_dense_limit elements, a dense diagonalization
of its doublet block. A root left out of the covered window is named in the record's 'irrep_checks' and flagged
'ucc_satellite_missed_root'. An irrep with fewer cation roots below the shift than asked for gives those it has,
flagged 'ucc_satellite_fewer_roots', and the check then covers everything below the shift.
"""
import time

import numpy as np
from pyscf import symm
from pyscf.scf import hf_symm

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (HARMONIC_DAVIDSON_DROP, HARTREE_TO_EV, UCC_SATELLITE_DOUBLET_MAX_RATIO,
                                         UCC_SATELLITE_ONE_H_ALLOWED, UCC_SATELLITE_SHELL_DEGENERACY,
                                         UCC_SATELLITE_SPIN_MIN_NORM, UCC_SATELLITE_STATE_DEGENERACY)
from src.Base.numerics.numerics import numerics_or_default
from src.SingleReference.CC.ucc.dyson import (DOUBLET_DERIVED, DOUBLET_QUARTET_AXES, DOUBLET_REP, DysonUCC,
                                              antisym_sym)
from src.SingleReference.CC.ucc.ucc import IPUCC
from src.Solvers.davidson import harmonic_gap_probe, jacobi_davidson_precond, solve_harmonic, solve_symmetric

START = ('reference', 'plus3h2p', 'm2')
# abelian irrep pairs (pyscf ids) holding the x and y components of a Pi state of a linear molecule: a C4 rotation
# about the axis maps one onto the other, so their roots are equal with pi_x and pi_y exchanged
PI_PAIRS = {'C2v': ((2, 3),), 'D2h': ((2, 3), (6, 7))}
LINEAR_TOPGROUPS = ('Coov', 'Dooh')
ABELIAN_SUBGROUP = {'SO3': 'D2h', 'Dooh': 'D2h', 'Coov': 'C2v'}


class SatelliteRootMissed(RuntimeWarning):
    """A converged harmonic set of a satellite irrep left out an exact eigenvalue of the window it covers (seen by the
    gap probe or the dense check of a small irrep): the roots are kept, the irrep's check in the record names the
    missed eigenvalues, and the named flag 'ucc_satellite_missed_root' is raised."""


class SatelliteRootsFewer(RuntimeWarning):
    """The harmonic Davidson of a satellite irrep found fewer roots below the shift than it was asked for: the record
    holds the ones found, and the named flag 'ucc_satellite_fewer_roots' is raised."""


class SatelliteRootNotConverged(RuntimeWarning):
    """A satellite irrep's Davidson stopped above its tolerances: its roots are the last iterates, marked converged
    False in the record, and the named flag 'ucc_satellite_unconverged' is raised; a resumed run solves the irrep
    again."""


# ---- symmetry and configuration
def abelian_orbsym(mf, frozen_core):
    """(group name, top group, abelian irrep id of every active orbital) of a symmetric RHF reference."""
    mol = mf.mol
    if not mol.symmetry:
        raise ValueError('the molecule has no point group: build it with symmetry=True (atoms and linear molecules '
                         f'with symmetry_subgroup {ABELIAN_SUBGROUP})')
    if mol.groupname in ABELIAN_SUBGROUP:
        raise ValueError(f'point group {mol.groupname}: build the molecule with symmetry_subgroup='
                         f'{ABELIAN_SUBGROUP[mol.groupname]!r} (the irrep products need an abelian group)')
    orbsym = np.asarray(hf_symm.get_orbsym(mol, mf.mo_coeff))[frozen_core:]
    return mol.groupname, mol.topgroup, orbsym


def occupied_shells(eps_occ):
    """{'nd:k' | 'd2:k' | 'd3:k': [orbitals]}: degenerate occupied shells, counted from the top within each kind."""
    shells, i = [], len(eps_occ) - 1
    while i >= 0:
        s = [i]
        while i - 1 >= 0 and abs(eps_occ[i - 1] - eps_occ[i]) < UCC_SATELLITE_SHELL_DEGENERACY:
            i -= 1
            s.append(i)
        shells.append(sorted(s))
        i -= 1
    out, count = {}, {}
    for s in shells:
        kind = 'nd' if len(s) == 1 else f'd{len(s)}'
        count[kind] = count.get(kind, 0) + 1
        out[f'{kind}:{count[kind]}'] = s
    return out


def label_irreps(tokens, groupname, shells, orbsym_o):
    """Abelian irrep ids of a label's irreps tokens ('A', '@shell', or pyscf names); None = any."""
    if tokens is None:
        return None
    ids = set()
    for t in tokens:
        if t == 'A':
            ids.add(0)
        elif t.startswith('@'):
            ids.add(int(orbsym_o[shells[t[1:]][0]]))
        else:
            ids.add(symm.irrep_name2id(groupname, t))
    return ids


def element_irreps(block, types, orbsym_o, orbsym_v):
    """Abelian irrep id of every packed element of an AntisymmetricBlock whose axes are 'o'/'v' as in `types`."""
    idx = block.index_tuples()
    ir = np.zeros(len(idx), dtype=int)
    for ax, c in enumerate(types):
        ir ^= (orbsym_o if c == 'o' else orbsym_v)[idx[:, ax]]
    return ir


def doublet_weights(B, A):
    """Ordered 2h1p hole-pair weights w2[i, j] and the doublet deviation ||A - A_doublet(B)||^2 / 2 / ||2h1p||^2 of
    the 'bab' and 'aaa' blocks: 0 for a doublet, 3 for a quartet (M_s = -1/2)."""
    w2 = 0.5 * np.einsum('aij->ij', A ** 2) + np.einsum('aij->ij', B ** 2)
    a_doublet = sum(c * B.transpose(order) for order, c in DOUBLET_DERIVED[('ip', 2, 'aaa')])
    n2 = float(np.sum(w2))
    ratio = float(0.5 * np.sum((A - a_doublet) ** 2) / n2) if n2 > UCC_SATELLITE_SPIN_MIN_NORM else 0.0
    return w2, ratio


def character(w1h, w2, shells):
    """Dominant configuration class ('1h', shell) or (shell, shell), its weight and every class's weight, from the 1h
    weights per hole and the ordered 2h1p hole-pair weights (sum over i in S1, j in S2 and the reverse)."""
    names = sorted(shells)
    cls = {('1h', s): float(np.sum(w1h[shells[s]])) for s in names}
    for x, s1 in enumerate(names):
        for s2 in names[x:]:
            a, b = shells[s1], shells[s2]
            w = np.sum(w2[np.ix_(a, b)])
            if s1 != s2:
                w += np.sum(w2[np.ix_(b, a)])
            cls[(s1, s2)] = float(w)
    best = max(cls, key=cls.get)
    return best, cls[best], cls


def top3(cls):
    """The three largest configuration classes of a root: [[class, weight], ...]."""
    return [[list(k), round(cls[k], 4)] for k in sorted(cls, key=cls.get, reverse=True)[:3]]


def group_states(roots):
    """Doublet roots grouped by exact degeneracy: one group per cation state, ascending energy; every member gets
    its group size 'd'."""
    dbl = sorted([r for r in roots if r['doublet']], key=lambda r: r['E'])
    groups = []
    for r in dbl:
        if groups and abs(r['E'] - groups[-1][0]['E']) < UCC_SATELLITE_STATE_DEGENERACY and \
                r['dom'] == groups[-1][0]['dom']:
            groups[-1].append(r)
        else:
            groups.append([r])
    for g in groups:
        for m in g:
            m['d'] = len(g)
    return groups


def select(groups, label, ids):
    """The n-th state (by energy) that matches the label, and its candidates' energies; None when absent."""
    cls = tuple(sorted(label['cls']))
    cand = []
    for g in groups:
        dom = g[0]['dom']
        if dom[0] == '1h' or tuple(sorted(dom)) != cls or len(g) != label['d']:
            continue
        if (max(m['w1h'] for m in g) > UCC_SATELLITE_ONE_H_ALLOWED) != label['one_h']:
            continue
        if ids is not None and not any(m['irrep'] in ids for m in g):
            continue
        cand.append(g)
    if len(cand) < label['n']:
        return None, [g[0]['E'] for g in cand]
    g = cand[label['n'] - 1]
    member = next((m for m in g if ids is None or m['irrep'] in ids), g[0])
    return member, [c[0]['E'] for c in cand]


def summary(root):
    out = {k: root[k] for k in ('E', 'w1h', 'w_dom', 'spin_ratio', 'irrep', 'd') if k in root}
    out['ip_eV'] = root['E'] * HARTREE_TO_EV
    out['dominant'] = list(root['dom'])
    return out


def root_table(roots):
    """Doublet roots: IP (eV), irrep, degeneracy, 1h weight, three largest classes."""
    return [[round(r['E'] * HARTREE_TO_EV, 4), r['irrep'], r.get('d'), float(f"{r['w1h']:.2e}"), r['top']]
            for r in sorted(roots, key=lambda r: r['E']) if r['doublet']]


def pi_partners(topgroup, groupname, shells, orbsym_o):
    """{irrep: (partner irrep, occupied-orbital permutation)} for the Pi irrep pairs of a linear molecule; {} when the
    molecule is not linear or a degenerate occupied shell is not a pi_x/pi_y pair."""
    pairs = PI_PAIRS.get(groupname, ()) if topgroup in LINEAR_TOPGROUPS else ()
    if not pairs:
        return {}
    perm = np.arange(len(orbsym_o))
    for orbs in shells.values():
        if len(orbs) == 1:
            continue
        syms = sorted(int(orbsym_o[i]) for i in orbs)
        if len(orbs) != 2 or tuple(syms) not in pairs:
            return {}
        perm[orbs[0]], perm[orbs[1]] = orbs[1], orbs[0]
    out = {}
    for a, b in pairs:
        out[a], out[b] = (b, perm), (a, perm)
    return out


def partner_roots(roots, ir, perm):
    """Roots of irrep ir from the solved roots of its Pi partner: the same energies, the occupied-orbital weights
    with pi_x and pi_y exchanged."""
    out = []
    for r in roots:
        w2 = np.asarray(r['w2'])
        out.append(dict(r, irrep=int(ir), w1h_vec=np.asarray(r['w1h_vec'])[perm].tolist(),
                        w2=w2[np.ix_(perm, perm)].tolist(), copied_from=int(r['irrep'])))
    return out


# ---- the solved spaces
class _CationSpace:
    """A restricted IPUCC's doublet cation space: eigenvalues are IPs, the lowest doublets of an irrep by Davidson
    (the corrections are projected on doublets, so no quartet takes a root's place)."""

    sign = 1.0

    def __init__(self, solver, orbsym_o, orbsym_v):
        self.s = solver
        self.dim = solver.dim
        self.irreps = np.concatenate([element_irreps(b, 'v' * (k - 1) + 'o' * k, orbsym_o, orbsym_v)
                                      for k, _, b in solver.ion])
        self.diag = solver.diagonal()
        self.op = solver.matvec

    def slot(self, k, p):
        i = next(j for j, (kk, pp, _) in enumerate(self.s.ion) if (kk, pp) == (k, p))
        return slice(self.s.offsets[i], self.s.offsets[i + 1]), self.s.blocks[i]

    def project(self, x):
        """The doublet of x: every class-k block rebuilt from its representative block (DOUBLET_DERIVED), the quartet
        part of class 3 removed; the identity on doublets."""
        off = self.s.offsets
        arrs = [b.unpack(x[off[i]:off[i + 1]]) for i, b in enumerate(self.s.blocks)]
        rep = {k: i for i, (k, p, _) in enumerate(self.s.ion) if k >= 2 and DOUBLET_REP[('ip', k)] == p}
        for k, i in rep.items():
            if k == 3:
                arrs[i] = arrs[i] - antisym_sym(arrs[i], *DOUBLET_QUARTET_AXES[('ip', k)])
        for i, (k, p, _) in enumerate(self.s.ion):
            if k >= 2 and i != rep[k]:
                arrs[i] = sum(c * arrs[rep[k]].transpose(order) for order, c in DOUBLET_DERIVED[('ip', k, p)])
        return np.concatenate([b.pack(a) for b, a in zip(self.s.blocks, arrs)])

    def embed(self, r1, B, A):
        x = np.zeros(self.dim)
        for (k, p), arr in (((1, 'a'), r1), ((2, 'bab'), B), ((2, 'aaa'), A)):
            s, b = self.slot(k, p)
            x[s] = b.pack(arr)
        return x

    def parts(self, x):
        """(1h amplitudes, 'bab', 'aaa', 3h2p and higher weight, anion weight)."""
        s, b = self.slot(1, 'a')
        r1 = b.unpack(x[s])
        s, b = self.slot(2, 'bab')
        B = b.unpack(x[s])
        s, b = self.slot(2, 'aaa')
        A = b.unpack(x[s])
        w3 = sum(float(np.sum(x[self.s.offsets[i]:self.s.offsets[i + 1]] ** 2))
                 for i, (k, _, _) in enumerate(self.s.ion) if k >= 3)
        return r1, B, A, w3, 0.0


class _DysonSpace:
    """A DysonUCC's doublet space: cation roots are the eigenvalues -IP below the middle of the HF gap, interior to
    the spectrum (harmonic Davidson); the 1h weight is the weight on the occupied orbital vectors."""

    sign = -1.0

    def __init__(self, solver, orbsym_o, orbsym_v):
        self.s = solver
        self.dim, self.n, self.no = solver.dim, solver.n, solver.ham.no
        parts = [np.concatenate([orbsym_o, orbsym_v])]
        for sector, K, _, b in solver.blocks:
            types = 'v' * K + 'o' * (K - 1) if sector == 'ea' else 'v' * (K - 1) + 'o' * K
            parts.append(element_irreps(b, types, orbsym_o, orbsym_v))
        self.irreps = np.concatenate(parts)
        self.diag = solver.diagonal()
        self.op = solver.matvec_doublet
        eps = solver.ham.eps
        self.shift = 0.5 * (eps[self.no - 1] + eps[self.no])

    def slot(self, sector, K, p):
        i = next(j for j, (s, k, q, _) in enumerate(self.s.blocks) if (s, k, q) == (sector, K, p))
        return slice(self.n + self.s.offsets[i], self.n + self.s.offsets[i + 1]), self.s.blocks[i][3]

    def project(self, x):
        return np.concatenate([x[:self.n], self.s.doublet(x[self.n:])])

    def embed(self, r1, B, A):
        x = np.zeros(self.dim)
        x[:self.no] = r1
        for p, arr in (('bab', B), ('aaa', A)):
            s, b = self.slot('ip', 2, p)
            x[s] = b.pack(arr)
        return x

    def parts(self, x):
        r1 = x[:self.no]
        s, b = self.slot('ip', 2, 'bab')
        B = b.unpack(x[s])
        s, b = self.slot('ip', 2, 'aaa')
        A = b.unpack(x[s])
        off = self.s.offsets
        w3, wea = 0.0, float(np.sum(x[self.no:self.n] ** 2))
        for i, (sec, K, _, _) in enumerate(self.s.blocks):
            w = float(np.sum(x[self.n + off[i]:self.n + off[i + 1]] ** 2))
            if sec == 'ea':
                wea += w
            elif K >= 3:
                w3 += w
        return r1, B, A, w3, wea


class SatelliteSearch:
    """Satellite roots of a closed-shell symmetric RHF reference for a list of labels (module docstring).

    mf: the converged RHF of a molecule built with symmetry=True (abelian group). labels: the label dicts.
    frozen_core: spatial orbitals left out of the correlation (the solvers passed to solve() must freeze the same).
    numerics: the Numerics object (its `ucc` section). log: callable taking a progress line, or None.
    """

    def __init__(self, mf, labels, frozen_core=0, numerics=None, log=None):
        self.mf, self.labels, self.frozen_core = mf, list(labels), frozen_core
        self.numerics = numerics_or_default(numerics)
        self.log = log if log is not None else (lambda msg: None)
        self.groupname, self.topgroup, orbsym = abelian_orbsym(mf, frozen_core)
        self.reference = IPUCC(mf, rank=2, bch=2, kmax=2, spin='restricted', frozen_core=frozen_core,
                               numerics=self.numerics)
        no = self.reference.ham.no
        self.orbsym_o, self.orbsym_v = orbsym[:no], orbsym[no:]
        self.shells = occupied_shells(self.reference.ham.eps[:no])
        self.numerical_flags = []
        self.checks = {}
        self.reference.solve_ground()
        self.reference_roots = self._reference_roots()
        groups = group_states(self.reference_roots)
        self.picks = [select(groups, lab, self._ids(lab))[0] for lab in self.labels]
        self.nroots = self._roots_per_irrep(groups)
        self.partners = pi_partners(self.topgroup, self.groupname, self.shells, self.orbsym_o)
        self.log(f'{self.groupname}: roots per irrep {self.nroots}')

    def _ids(self, label):
        return label_irreps(label['irreps'], self.groupname, self.shells, self.orbsym_o)

    def _root(self, space, x, e, converged, residual):
        r1, B, A, w3, wea = space.parts(x)
        w2, ratio = doublet_weights(B, A)
        return {'E': float(space.sign * e), 'converged': bool(converged), 'w_3h2p': w3, 'w_ea': wea,
                'w1h_vec': (r1 ** 2).tolist(), 'w2': w2.tolist(), 'spin_ratio': ratio,
                'residual': None if residual is None else float(residual)}

    def _characterize(self, r):
        w1h = np.asarray(r['w1h_vec'])
        dom, wd, cls = character(w1h, np.asarray(r['w2']), self.shells)
        return dict(r, w1h=float(np.sum(w1h)), w_dom=wd, dom=dom, top=top3(cls),
                    doublet=r['spin_ratio'] < UCC_SATELLITE_DOUBLET_MAX_RATIO)

    def _reference_roots(self):
        """Every root of the reference 1h + 2h1p, diagonalized per irrep, with its character and vector."""
        t0 = time.time()
        q = self.reference
        space = _CationSpace(q, self.orbsym_o, self.orbsym_v)
        M = q.dense_matrix()
        M = 0.5 * (M + M.T)
        roots = []
        worst = 0.0
        for ir in np.unique(space.irreps):
            idx = np.flatnonzero(space.irreps == ir)
            w, v = np.linalg.eigh(M[np.ix_(idx, idx)])
            for k in range(len(w)):
                x = np.zeros(q.dim)
                x[idx] = v[:, k]
                r = self._characterize(dict(self._root(space, x, w[k], True, None), irrep=int(ir)))
                r['vec'] = x
                worst = max(worst, min(abs(r['spin_ratio']), abs(r['spin_ratio'] - 3.0)))
                roots.append(r)
        if worst > UCC_SATELLITE_DOUBLET_MAX_RATIO:
            raise RuntimeError(f'reference 1h+2h1p eigenvectors are not spin pure (deviation {worst:.1e}): the '
                               "'aaa' block is not the doublet relation of 'bab'")
        self.log(f'reference 1h+2h1p: dim {q.dim}, dense per irrep ({time.time() - t0:.0f} s), spin deviation '
                 f'{worst:.1e}')
        return roots

    def _roots_per_irrep(self, groups):
        """Roots per irrep: past the reference rank of every state of a label's class up to its satellite (so its
        degenerate partners and same-class rivals are there too), plus ucc.satellite_buffer."""
        buffer = self.numerics.ucc.satellite_buffer
        rank = {}
        for ir in {r['irrep'] for r in self.reference_roots}:
            for k, r in enumerate(sorted((r for r in self.reference_roots if r['irrep'] == ir),
                                         key=lambda r: r['E'])):
                rank[id(r)] = k + 1
        nroot = {}
        for label, m in zip(self.labels, self.picks):
            if m is None:
                continue
            cls = tuple(sorted(label['cls']))
            for g in groups:
                if g[0]['E'] > m['E'] + UCC_SATELLITE_STATE_DEGENERACY or tuple(sorted(g[0]['dom'])) != cls:
                    continue
                for r in g:
                    nroot[r['irrep']] = max(nroot.get(r['irrep'], 0), rank[id(r)] + buffer)
        return nroot

    def reference_satellites(self):
        """The labelled satellites of the reference itself: one dict per label."""
        return [self._satellite(m, cand) for m, (_, cand) in
                zip(self.picks, (select(group_states(self.reference_roots), lab, self._ids(lab))
                                 for lab in self.labels))]

    @staticmethod
    def _satellite(m, cand):
        rec = {'candidates_eV': [c * HARTREE_TO_EV for c in cand]}
        if m is not None:
            rec.update(summary(m))
        return rec

    # ---- a method's roots
    def _space(self, solver):
        if isinstance(solver, DysonUCC):
            if solver.ham.no != self.reference.ham.no or solver.ham.nv != self.reference.ham.nv:
                raise ValueError('the Dyson-UCC solver has another active space than the search (frozen_core)')
            return _DysonSpace(solver, self.orbsym_o, self.orbsym_v)
        if isinstance(solver, IPUCC) and solver.restricted and solver.spec.kmax >= 2:
            if solver.ham.no != self.reference.ham.no or solver.ham.nv != self.reference.ham.nv:
                raise ValueError('the IP-UCC solver has another active space than the search (frozen_core)')
            return _CationSpace(solver, self.orbsym_o, self.orbsym_v)
        raise ValueError(f'{type(solver).__name__}: a restricted IPUCC (spin="restricted") or a DysonUCC')

    def _reference_starts(self, space, ir, count, sign):
        """The lowest `count` reference doublet roots of irrep ir in the method's space, the 2h1p part times sign."""
        start = sorted((r for r in self.reference_roots if r['irrep'] == ir and r['doublet']),
                       key=lambda r: r['E'])[:count]
        q = _CationSpace(self.reference, self.orbsym_o, self.orbsym_v)
        x0 = []
        for r in start:
            r1, B, A, _, _ = q.parts(r['vec'])
            x = space.embed(r1, sign * B, sign * A)
            x0.append(x / np.linalg.norm(x))
        return x0

    def _choose_sign(self, space):
        """(sign, residuals): the relative sign of the 2h1p part to the 1h part in the method's space, the one with the
        smaller mean residual of its operator on the lowest two reference doublets of 1h weight above one half."""
        test = sorted((r for r in self.reference_roots if r['doublet'] and r['w1h'] > 0.5), key=lambda r: r['E'])[:2]
        q = _CationSpace(self.reference, self.orbsym_o, self.orbsym_v)
        res = {}
        for sgn in (1.0, -1.0):
            out = []
            for r in test:
                r1, B, A, _, _ = q.parts(r['vec'])
                x = space.embed(r1, sgn * B, sgn * A)
                x /= np.linalg.norm(x)
                y = space.op(x)
                out.append(float(np.linalg.norm(y - (x @ y) * x)))
            res[sgn] = float(np.mean(out))
        sign = min(res, key=res.get)
        self.log(f'start sign {sign:+.0f}: residuals {res}')
        return sign, res

    def converge_irrep(self, space, ir, count, x0, vectors=False):
        """The count cation roots of the method in irrep ir from start vectors x0 (method space): the lowest IPs
        (IPUCC Davidson; Dyson: the eigenvalues just below the gap middle, harmonic Davidson; an irrep with fewer
        than count of them gives fewer, flagged 'ucc_satellite_fewer_roots'). Returns the root records (and the
        eigenvectors)."""
        ucc = self.numerics.ucc
        idx = np.flatnonzero(space.irreps == ir)

        def full(y):
            x = np.zeros(space.dim)
            x[idx] = y
            return x

        def project(y):
            return space.project(full(y))[idx]

        def mv(y):
            return space.op(full(y))[idx]

        starts = [project(x[idx]) for x in x0]
        count = min(count, len(starts))
        t0 = time.time()
        if isinstance(space, _DysonSpace):
            conv, e, xs, res = solve_harmonic(mv, space.diag[idx], starts, space.shift, count, ucc, project=project,
                                              log=self.log)
        else:
            base = jacobi_davidson_precond(space.diag[idx])
            e, X, conv = solve_symmetric(mv, space.diag[idx], nroots=count, x0=np.column_stack(starts),
                                         precond=lambda dx, e, x0: project(base(dx, e, x0)),
                                         tol_residual=ucc.satellite_residual_tol, tol_eig=ucc.satellite_eig_tol,
                                         max_cycle=ucc.satellite_max_cycle,
                                         max_subspace=max(ucc.satellite_max_subspace,
                                                          ucc.satellite_space_per_root * count),
                                         warn_unconverged=False, label='UCC satellites', complete_lowest=False)
            xs, res = list(np.asarray(X).T), [None] * len(e)
        short = isinstance(space, _DysonSpace) and len(e) < count
        if short:
            flag('ucc_satellite_fewer_roots',
                 f'satellite irrep {ir}: {len(e)} roots found below the shift {space.shift:.6f} Ha where {count} were '
                 'asked for. The record holds the ones found; a label whose state is not among them is not found.',
                 SatelliteRootsFewer, into=self.numerical_flags)
        if isinstance(space, _DysonSpace) and np.all(conv):
            self.checks[int(ir)] = self._gap_check(mv, project, space.diag[idx], space.shift, np.asarray(e), xs, res,
                                                   ir, whole=short)
        xs = [full(np.asarray(x)) for x in xs]
        out = [dict(self._root(space, x, en, c, rn), irrep=int(ir))
               for c, en, x, rn in zip(np.atleast_1d(conv), np.atleast_1d(e), xs, res)]
        bad = sum(not r['converged'] for r in out)
        if bad:
            flag('ucc_satellite_unconverged',
                 f'satellite irrep {ir}: {bad} of {len(out)} roots not converged in {ucc.satellite_max_cycle} '
                 f'iterations (residual tolerance {ucc.satellite_residual_tol:.1e}, eigenvalue tolerance '
                 f'{ucc.satellite_eig_tol:.1e} Ha). They are the last iterates; raise ucc.satellite_max_cycle.',
                 SatelliteRootNotConverged, into=self.numerical_flags)
        self.log(f'irrep {ir}: {len(out)} roots, {bad} unconverged, IPs '
                 f'{[round(r["E"] * HARTREE_TO_EV, 3) for r in sorted(out, key=lambda r: r["E"])]} '
                 f'({time.time() - t0:.0f} s)')
        return (out, xs) if vectors else out

    def _gap_check(self, mv, project, diag, shift, rho, xs, res, ir, whole=False):
        """Whether the converged harmonic set rho of irrep ir left out an exact eigenvalue of the window it covers,
        [min(rho), shift), or everything below shift where the irrep gave fewer roots than asked for (whole):
        harmonic_gap_probe, and, for an irrep of at most ucc.satellite_dense_limit elements, the
        doublet block diagonalized densely (its eigenvalues in the window must each be a converged root within
        ucc.satellite_certify_tol, Ha). Changes no root; a missed one is flagged 'ucc_satellite_missed_root'."""
        ucc = self.numerics.ucc
        probe = harmonic_gap_probe(mv, diag, shift, rho, xs, res, ucc, project=project, whole=whole)
        check = dict(probe=probe, dense=None)
        missed = [probe['value']] if probe['missed'] else []
        if 0 < len(diag) <= ucc.satellite_dense_limit:
            # orthonormal basis of the doublets of the irrep (the range of the projection), then Q^T A Q
            P = np.column_stack([project(np.eye(1, len(diag), j)[0]) for j in range(len(diag))])
            u, sv, _ = np.linalg.svd(P, full_matrices=False)
            Q = u[:, sv > HARMONIC_DAVIDSON_DROP * sv.max()]
            AQ = np.column_stack([mv(q) for q in Q.T])
            w = np.linalg.eigvalsh(0.5 * (Q.T @ AQ + AQ.T @ Q))
            window = w[w < shift]
            if not whole and len(rho):
                window = window[window > rho.min() - ucc.satellite_certify_tol]
            lost = [float(v) for v in window if not np.any(np.abs(rho - v) <= ucc.satellite_certify_tol)]
            check['dense'] = dict(size=int(Q.shape[1]), window=window.tolist(), missed=lost)
            missed += lost
        check['missed'] = missed
        if missed:
            flag('ucc_satellite_missed_root',
                 f'satellite irrep {ir}: the converged roots {np.round(np.sort(rho), 6).tolist()} Ha leave out an exact '
                 f'eigenvalue below the shift {shift:.6f} Ha at {np.round(missed, 6).tolist()} Ha (gap probe or dense '
                 'check). The roots are kept as converged; raise ucc.satellite_buffer or start from other vectors.',
                 SatelliteRootMissed, into=self.numerical_flags)
        return check

    def _plus3h2p_starts(self, space, ir, count):
        """Dyson start vectors from the converged roots of its own cation operator (solver.ipucc, the IP-UCC 1h +
        2h1p + 3h2p matrix on the same blocks): 1h onto the occupied orbital vectors, the cation blocks copied, the
        relative sign the one with the smaller Rayleigh residual of the Dyson operator."""
        ip = _CationSpace(space.s.ipucc, self.orbsym_o, self.orbsym_v)
        extra = self.numerics.ucc.satellite_start_extra
        x0 = self._reference_starts(ip, ir, count + 2 * extra, self._choose_sign(ip)[0])
        _, xs = self.converge_irrep(ip, ir, count + extra, x0, vectors=True)
        cands = {}
        for s in (1.0, -1.0):
            x0 = []
            for v in xs:
                x = np.zeros(space.dim)
                x[:space.no] = v[ip.slot(1, 'a')[0]]
                for sec, K, p, _ in space.s.blocks:
                    if sec == 'ip':
                        x[space.slot(sec, K, p)[0]] = s * v[ip.slot(K, p)[0]]
                x = space.project(x) * (space.irreps == ir)
                x0.append(x / np.linalg.norm(x))
            y = space.op(x0[0])
            cands[s] = (float(np.linalg.norm(y - (x0[0] @ y) * x0[0])), x0)
        s = min(cands, key=lambda k: cands[k][0])
        self.log(f'irrep {ir}: +3h2p start vectors, sign {s:+.0f} (Rayleigh residual {cands[s][0]:.3e}, other '
                 f'sign {cands[-s][0]:.3e})')
        return cands[s][1]

    def _m2_starts(self, space, ir, count):
        """IP-UCC (more than two commutators) start vectors from the converged two-commutator roots of the same
        blocks, used as they are."""
        s = space.s
        q2 = IPUCC(self.mf, rank=2, bch=2, kmax=s.spec.kmax, spin='restricted', frozen_core=self.frozen_core,
                   numerics=self.numerics)
        q2.solve_ground()
        ip = _CationSpace(q2, self.orbsym_o, self.orbsym_v)
        extra = self.numerics.ucc.satellite_start_extra
        x0 = self._reference_starts(ip, ir, count + 2 * extra, self._choose_sign(ip)[0])
        _, xs = self.converge_irrep(ip, ir, count + extra, x0, vectors=True)
        return [x / np.linalg.norm(x) for x in xs]

    def solve(self, solver, start='reference', record=None, save=None):
        """Satellite roots of `solver` (a restricted IPUCC or a DysonUCC on the same active space; its ground state is
        solved here when it has none) for every label.

        start: 'reference' (the reference 1h + 2h1p roots), 'plus3h2p' (Dyson: the converged roots of its own IP-UCC
        cation operator) or 'm2' (IP-UCC with bch > 2: the converged two-commutator roots). record: a dict from an
        earlier call, filled in place; irreps whose roots all converged are kept. save: called with the record after
        each irrep. Returns the record: 'irrep_roots' (per irrep, the root records), 'satellites' (one per label:
        IP, irrep, character, candidates), 'roots' (the doublet root table), 'quartet_roots', 'start_sign' and, for the
        Dyson irreps solved in this call, 'irrep_checks' (gap probe, dense check, missed eigenvalues)."""
        if start not in START:
            raise ValueError(f'start={start!r}: one of {START}')
        is_dyson = isinstance(solver, DysonUCC)
        if (start == 'plus3h2p' and not is_dyson) or (start == 'm2' and (is_dyson or solver.spec.bch <= 2)):
            raise ValueError(f"start={start!r}: 'plus3h2p' is for a DysonUCC, 'm2' for an IPUCC with bch > 2")
        rec = record if record is not None else {}
        stored = rec.setdefault('irrep_roots', {})
        save = save if save is not None else (lambda r: None)

        def solved(ir):
            # an irrep with an unconverged root, or none at all, is solved again
            return bool(stored.get(str(ir))) and all(r['converged'] for r in stored[str(ir)])

        solve, copy = [], []
        for ir in sorted(self.nroots):
            if solved(ir):
                continue
            p = self.partners.get(ir, (None,))[0]
            if p in self.nroots and self.nroots[p] == self.nroots[ir] and (solved(p) or p in solve):
                copy.append(ir)
            else:
                solve.append(ir)
        rec.update(nroots={str(k): v for k, v in self.nroots.items()}, start=start)
        if solve:
            if (solver.e0 if is_dyson else solver.ground) is None:
                solver.solve_ground()
            space = self._space(solver)
            rec['dim'] = space.dim
            sign, residuals = self._choose_sign(space)
            rec['start_sign'], rec['start_residuals'] = sign, {f'{k:+.0f}': v for k, v in residuals.items()}
            extra = self.numerics.ucc.satellite_start_extra
            for ir in solve:
                n = self.nroots[ir]
                if start == 'plus3h2p':
                    x0 = self._plus3h2p_starts(space, ir, n)
                elif start == 'm2':
                    x0 = self._m2_starts(space, ir, n)
                else:
                    x0 = self._reference_starts(space, ir, n + extra, sign)
                stored[str(ir)] = self.converge_irrep(space, ir, n, x0)
                if ir in self.checks:
                    rec.setdefault('irrep_checks', {})[str(ir)] = self.checks.pop(ir)
                save(rec)
        for ir in copy:
            p, perm = self.partners[ir]
            stored[str(ir)] = partner_roots(stored[str(p)], ir, perm)
            self.log(f'irrep {ir}: {len(stored[str(ir)])} roots copied from its Pi partner irrep {p}')
            save(rec)
        roots = [self._characterize(r) for rs in stored.values() for r in rs]
        groups = group_states(roots)
        sats = []
        for lab in self.labels:
            m, cand = select(groups, lab, self._ids(lab))
            sat = self._satellite(m, cand)
            if m is not None:
                top = max(r['E'] for r in roots if r['irrep'] == m['irrep'])
                sat.update(converged=m['converged'], w_3h2p=m['w_3h2p'], w_ea=m['w_ea'],
                           below_top_root=bool(m['E'] < top))
            sats.append(sat)
            self.log(f"{lab['label']}: " + (f"{sat['ip_eV']:.3f} eV, 3h2p {sat['w_3h2p']:.3f}" if m else
                                            f"not found (candidates {sat['candidates_eV']})"))
        rec.update(satellites=sats, roots=root_table(roots), quartet_roots=sum(not r['doublet'] for r in roots))
        save(rec)
        return rec
