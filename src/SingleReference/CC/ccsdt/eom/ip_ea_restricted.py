"""Closed-shell IP- and EA-EOM-CCSDT on spin blocks: the restricted realization of `EOMCC` for the
'ip' and 'ea' sectors.

The matrix is the same as the spin-orbital one (eom.py): the right eigenvectors of
<I| e^{-T} H e^{T} - E_CC |J> with T = T1 + T2 + T3 of CCSDT, on the 1h + 2h1p + 3h2p (IP) or
1p + 2p1h + 3p2h (EA) manifold. For a closed-shell reference it is block diagonal in M_s, and one
block holds every spin state: the cation with an alpha hole (M_s = -1/2) and the anion with an alpha
electron added (M_s = +1/2). Doublets appear there once and quartets once, where the spin-orbital
problem holds each doublet twice and each quartet four times. omega = E(N-1) - E_CC (the IP) or
E(N+1) - E_CC (the EA: the electron affinity is -omega).

Stored blocks (name, axis types, antisymmetric axis groups); every stored element with its
antisymmetry resolved is one determinant, so a packed vector holds each determinant once:

    IP  r1_a (i);  r2_aaa (a, i, j), r2_bab (a, i, j);
        r3_aaaaa (a, b, i, j, k), r3_abaab (a, b, i, j, k), r3_bbabb (a, b, i, j, k)
    EA  r1_a (a);  r2_aaa (a, b, i), r2_abb (a, b, i);
        r3_aaaaa (a, b, c, i, j), r3_aabab (a, b, c, i, j), r3_abbbb (a, b, c, i, j)

Spin labels run over the axes in order (virtual axes first). The ground-state blocks are those of
ground/restricted.py: t1_aa, t2_aaaa, t2_abab, t3_aaaaaa, t3_aabaab, t3_abbabb; the beta blocks equal
the alpha ones. The sigma vectors are generated (ccsdt/generated/ip_ea_rhf/ip_eom_ccsdt_terms.py and
ea_eom_ccsdt_terms.py), with every amplitude-only intermediate built once per ground state.

Roots: the lowest roots by non-Hermitian Davidson (`lowest_roots`, what `EOMCC.kernel` returns), or
the principal root of one orbital by eigenvector following (`principal`): the root of largest weight
on the Koopmans determinant of that orbital. Its residual norm binds (Numerics.ccsdt.sector_residual_tol): the
eigenvalue error of a non-Hermitian problem is about linear in it.
"""
from itertools import combinations, permutations, product

import numpy as np
from pyscf import lib

from src.Base.numerics.constants import (DAVIDSON_DENOMINATOR_FLOOR, EOM_LINDEP_FLOOR, EOM_LINDEP_FRACTION,
                                         EOM_RITZ_IMAG_TOL)
from src.Base.numerics.numerics import numerics_or_default
from src.SingleReference.CC.ccsdt.generated.ip_ea_rhf import ea_eom_ccsdt_terms, ip_eom_ccsdt_terms

SECTOR_BLOCKS = {
    'ip': {1: [('r1_a', 'o', [])],
           2: [('r2_aaa', 'voo', [(1, 2)]), ('r2_bab', 'voo', [])],
           3: [('r3_aaaaa', 'vvooo', [(0, 1), (2, 3, 4)]), ('r3_abaab', 'vvooo', [(2, 3)]),
               ('r3_bbabb', 'vvooo', [(0, 1), (3, 4)])]},
    'ea': {1: [('r1_a', 'v', [])],
           2: [('r2_aaa', 'vvo', [(0, 1)]), ('r2_abb', 'vvo', [])],
           3: [('r3_aaaaa', 'vvvoo', [(0, 1, 2), (3, 4)]), ('r3_aabab', 'vvvoo', [(0, 1)]),
               ('r3_abbbb', 'vvvoo', [(1, 2), (3, 4)])]},
}
# generated sigma module and function prefix per sector: {prefix}{k}{l}_{spin}
SECTOR_TERMS = {'ip': (ip_eom_ccsdt_terms, 'ipeom_ccsdt_sigma'),
                'ea': (ea_eom_ccsdt_terms, 'eaeom_ccsdt_sigma')}
METHOD_NAME = {'ip': 'IP-EOM-CCSDT', 'ea': 'EA-EOM-CCSDT'}
# floor of |diagonal - omega| in the Davidson preconditioner
_PRECOND_FLOOR = DAVIDSON_DENOMINATOR_FLOOR


class RestrictedHamiltonian:
    """Spatial Fock matrix f and <pq||rs> (same spin, g_aaaa) and <pq|rs> (opposite spin, g_abab),
    physicist order, of a closed-shell reference with `no` occupied orbitals."""

    def __init__(self, f, g_aaaa, g_abab, no):
        self.f, self.g_aaaa, self.g_abab = f, g_aaaa, g_abab
        self.no, self.nv = no, f.shape[0] - no
        self.o, self.v = slice(0, no), slice(no, f.shape[0])
        self.eps = np.diag(f).copy()

    @classmethod
    def from_spinorbital(cls, ints):
        """From build_spinorbital_integrals_from_mf of a closed-shell reference (interleaved spin
        orbitals, alpha even): the alpha blocks of its Fock matrix and antisymmetrized integrals."""
        fock, g = ints['fock'], ints['g']
        return cls(fock[::2, ::2].copy(), g[::2, ::2, ::2, ::2].copy(), g[::2, 1::2, ::2, 1::2].copy(),
                   ints['nocc'] // 2)


class RestrictedGroundState:
    """Closed-shell CCSDT ground state on spin blocks: the ground-state source of the restricted
    sectors (`EOMCC(mf, ground_state=...)`), so no spin-orbital integrals or amplitudes are built.

    ham: RestrictedHamiltonian; amplitudes: (t1_aa, t2_aaaa, t2_abab, t3_aaaaaa, t3_aabaab,
    t3_abbabb), ground.restricted order; e_cc: CC electronic energy of those amplitudes (Ha,
    without the nuclear repulsion); converged: whether the amplitude solve converged."""

    def __init__(self, ham, amplitudes, e_cc, nuclear_repulsion=0.0, converged=True):
        self.ham, self.amplitudes = ham, tuple(amplitudes)
        self.e_cc, self.converged = float(e_cc), bool(converged)
        self.e_tot = self.e_cc + float(nuclear_repulsion)

    @classmethod
    def from_mf(cls, mf, numerics=None):
        """Restricted CCSDT (ground.restricted.kernel_t_restricted, the 'restricted_ground'
        iteration of numerics.ccsdt; None: the defaults) on a closed-shell RHF reference."""
        from src.SingleReference.CC.ccsdt.integrals import build_restricted_integrals_from_mf
        from src.SingleReference.CC.ccsdt.ground.restricted import kernel_t_restricted
        from src.SingleReference.CC.ccsdt.generated.restricted import amplitudes_restricted as TR
        ints = build_restricted_integrals_from_mf(mf)
        no, nv, o, v = ints['nocc'], ints['nvir'], ints['o'], ints['v']
        f, gaa, gab = ints['f_aa'], ints['g_aaaa'], ints['g_abab']
        zeros = [np.zeros((nv, no)), np.zeros((nv, nv, no, no)), np.zeros((nv, nv, no, no))]
        zeros += [np.zeros((nv,) * 3 + (no,) * 3) for _ in range(3)]
        out = {}
        ts = kernel_t_restricted(*zeros, f, gaa, gab, o, v, ints['hf_energy'],
                                 numerics_or_default(numerics).ccsdt.iteration('restricted_ground'),
                                 verbose=False, out=out)
        # the generated energy holds the reference energy itself: <0|e^{-T} H e^{T}|0> without the nuclei
        e_cc = TR.cc_energy_restricted(ts[0], ts[0], ts[1], ts[2], ts[1], f, f, gaa, gab, gaa, o, v)
        return cls(RestrictedHamiltonian(f, gaa, gab, no), ts, e_cc,
                   nuclear_repulsion=ints['nuclear_repulsion'], converged=out['converged'])


def spin_blocks_from_spinorbital(t1, t2, t3):
    """Closed-shell spin blocks (t1_aa, t2_aaaa, t2_abab, t3_aaaaaa, t3_aabaab, t3_abbabb) of
    spin-orbital amplitudes on interleaved spin orbitals (alpha even); virtual axes first."""
    a, b = slice(0, None, 2), slice(1, None, 2)
    return (t1[a, a].copy(), t2[a, a, a, a].copy(), t2[a, b, a, b].copy(),
            t3[a, a, a, a, a, a].copy(), t3[a, a, b, a, a, b].copy(), t3[a, b, b, a, b, b].copy())


class BlockPacker:
    """One antisymmetric block <-> its unique elements (sorted index tuples within each
    antisymmetric group)."""

    def __init__(self, types, groups, no, nv):
        self.shape = tuple(no if c == 'o' else nv for c in types)
        grouped = {a for g in groups for a in g}
        self.groups = list(groups) + [(a,) for a in range(len(types)) if a not in grouped]
        self.combos = [np.array(list(combinations(range(self.shape[g[0]]), len(g))), dtype=int)
                       .reshape(-1, len(g)) for g in self.groups]
        self.size = int(np.prod([len(c) for c in self.combos]))
        self.perms = [[(p, _perm_sign(p)) for p in permutations(range(len(g)))] for g in self.groups]
        self.types = types

    def _index(self, choice):
        """Full-array index tuple for one permutation per group, broadcast over the unique-element grid."""
        idx = [None] * len(self.shape)
        ng = len(self.groups)
        for gi, (g, c, (p, _)) in enumerate(zip(self.groups, self.combos, choice)):
            shape = [1] * ng
            shape[gi] = len(c)
            for t, ax in enumerate(g):
                idx[ax] = c[:, p[t]].reshape(shape)
        return tuple(idx)

    def _identity(self):
        return self._index([(tuple(range(len(g))), 1) for g in self.groups])

    def unpack(self, x):
        full = np.zeros(self.shape)
        grid = x.reshape([len(c) for c in self.combos])
        for choice in product(*self.perms):
            sign = np.prod([s for _, s in choice])
            full[self._index(choice)] = sign * grid
        return full

    def pack(self, full):
        return full[self._identity()].ravel()

    def diagonal(self, eps_o, eps_v):
        idx = self._identity()
        d = 0.0
        for ax, c in enumerate(self.types):
            d = d + (eps_v[idx[ax]] if c == 'v' else -eps_o[idx[ax]])
        return np.broadcast_to(d, [len(c) for c in self.combos]).ravel()


def _perm_sign(p):
    s = 1
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            if p[i] > p[j]:
                s = -s
    return s


class RestrictedEOMSector:
    """IP- or EA-EOM-CCSDT on the spin blocks of one sector: packing, diagonal, matrix-vector
    product M x = (Hbar - E_CC) x and the root searches.

    sector: 'ip' or 'ea'; ham: RestrictedHamiltonian; amplitudes: the six closed-shell ground-state
    blocks (ground.restricted order); e_cc: the CC electronic energy <0|e^{-T} H e^{T}|0> of the same
    amplitudes and integrals."""

    def __init__(self, sector, ham, amplitudes, e_cc, numerics=None):
        if sector not in SECTOR_BLOCKS:
            raise ValueError(f"sector must be 'ip' or 'ea', not {sector!r}")
        self.sector, self.ham, self.e_cc = sector, ham, float(e_cc)
        # the Davidson's settings: Numerics.ccsdt sector_* (a caller's davidson dict overrides tol, max_cycle and
        # max_space; the residual norm always binds at sector_residual_tol)
        self.settings = numerics_or_default(numerics).ccsdt
        self.terms, self.prefix = SECTOR_TERMS[sector]
        self.layout = SECTOR_BLOCKS[sector]
        self.blocks = [(k, name, BlockPacker(types, groups, ham.no, ham.nv))
                       for k in (1, 2, 3) for name, types, groups in self.layout[k]]
        self.offsets = np.cumsum([0] + [p.size for _, _, p in self.blocks])
        self.dim = int(self.offsets[-1])
        self.n1 = int(self.offsets[1])
        t1, t2aa, t2ab, t3aaa, t3aab, t3abb = amplitudes
        h = ham
        self.args = (t1, t1, t2aa, t2ab, t2aa, t3aaa, t3aab, t3abb, t3aaa,
                     h.f, h.f, h.g_aaaa, h.g_abab, h.g_aaaa, h.o, h.v)
        self.inter = None
        self.n_matvec = 0

    @property
    def method(self):
        return METHOD_NAME[self.sector]

    def build_intermediates(self):
        self.inter = self.terms.build_intermediates({(k, l) for k in (1, 2, 3) for l in (1, 2, 3)},
                                                    *self.args)

    def unpack(self, x):
        """{block name: full antisymmetric array} of a packed vector."""
        return {name: p.unpack(x[self.offsets[i]:self.offsets[i + 1]])
                for i, (_, name, p) in enumerate(self.blocks)}

    def pack(self, amps):
        return np.concatenate([p.pack(amps[name]) for _, name, p in self.blocks])

    def diagonal(self):
        h = self.ham
        return np.concatenate([p.diagonal(h.eps[h.o], h.eps[h.v]) for _, _, p in self.blocks])

    def matvec(self, x):
        """M x = (Hbar - E_CC) x on the packed vector."""
        if self.inter is None:
            self.build_intermediates()
        self.n_matvec += 1
        r = self.unpack(x)
        rk = {k: [r[name] for name, _, _ in self.layout[k]] for k in (1, 2, 3)}
        out = {}
        for k, name, _ in self.blocks:
            spin = name.split('_')[1]
            s = -self.e_cc * r[name]
            for l in (1, 2, 3):
                s = s + getattr(self.terms, f'{self.prefix}{k}{l}_{spin}')(*rk[l], *self.args, self.inter)
            out[name] = s
        return self.pack(out)

    def dense_matrix(self):
        return np.column_stack([self.matvec(np.eye(1, self.dim, j)[0]) for j in range(self.dim)])

    def lowest_guesses(self, count):
        """Unit vectors on the `count` determinants of lowest diagonal (each packed element is one
        determinant, so a unit vector is a valid trial vector)."""
        order = np.argsort(self.diagonal(), kind='stable')
        return [np.eye(1, self.dim, j)[0] for j in order[:count]]

    def _precond(self):
        diag = self.diagonal()

        def precond(r, e, x):
            d = diag - e
            d[np.abs(d) < _PRECOND_FLOOR] = _PRECOND_FLOOR
            return r / d
        return precond

    def lowest_roots(self, guesses, davidson):
        """The len(guesses) lowest real right roots, ascending. davidson: dict of the Davidson's
        'tol' (eigenvalue change, Ha), 'max_cycle' and 'max_space'; a root also needs its residual
        norm below Numerics.ccsdt.sector_residual_tol. Ritz values with |Im| above EOM_RITZ_IMAG_TOL are no
        candidates. Returns (conv, omega, unit vectors)."""
        count = len(guesses)

        def pick(w, v, nr, envs):
            real = np.flatnonzero(np.abs(w.imag) < EOM_RITZ_IMAG_TOL)
            if real.size < nr:
                real = np.argsort(np.abs(w.imag))[:nr]
            idx = real[np.argsort(w[real].real, kind='stable')][:nr]
            return w[idx].real, v[:, idx].real, idx

        res_tol = self.settings.sector_residual_tol
        lindep = min(EOM_LINDEP_FLOOR, EOM_LINDEP_FRACTION * res_tol ** 2)
        conv, e, xs = lib.davidson_nosym1(lambda xs: [self.matvec(x) for x in xs], guesses,
                                          self._precond(), nroots=count, tol=davidson['tol'],
                                          lindep=lindep, max_cycle=davidson['max_cycle'],
                                          max_space=davidson['max_space'], pick=pick,
                                          tol_residual=res_tol,
                                          verbose=davidson.get('verbose', 0))
        e = np.real(np.atleast_1d(np.asarray(e)))
        if count == 1 and not isinstance(xs, list):
            xs = [xs]
        order = np.argsort(e, kind='stable')
        vecs = [np.real(np.asarray(xs[i])) for i in order]
        return np.atleast_1d(conv)[order], e[order], [x / np.linalg.norm(x) for x in vecs]

    def dense_roots(self):
        """Every root of the sector by dense diagonalization: (omega ascending, unit vectors, max |Im|)."""
        w, v = np.linalg.eig(self.dense_matrix())
        order = np.argsort(w.real, kind='stable')
        max_imag = float(np.max(np.abs(w.imag)))
        vecs = [np.real(v[:, i]) / np.linalg.norm(np.real(v[:, i])) for i in order]
        return w.real[order], vecs, max_imag

    def principal(self, orbital, x0=None, davidson=None):
        """The right root of largest weight on the 1h (IP: occupied `orbital`) or 1p (EA: virtual
        `orbital`, counted from the first virtual) determinant, by eigenvector following.
        Converged when omega moves less than davidson['tol'] (default Numerics.ccsdt.sector_eig_tol)
        and the residual norm is below its sector_residual_tol; davidson: dict of 'tol', 'max_cycle',
        'max_space', 'verbose' (the caller's, else the sector_* fields). Returns (converged, omega
        in Ha, unit right vector, weight on the 1h/1p space, weight on `orbital`)."""
        guess = np.eye(1, self.dim, orbital)[0] if x0 is None else x0

        def pick(w, v, nr, envs):
            real = np.flatnonzero(np.abs(w.imag) < EOM_RITZ_IMAG_TOL)
            if real.size == 0:
                real = np.argsort(np.abs(w.imag))[:nr]
            vr = v[:, real].real
            xo = np.array([x[orbital] for x in envs['xs']])
            ov = (xo @ vr) ** 2 / np.sum(vr ** 2, axis=0)
            idx = real[np.argsort(-ov)][:nr]
            return w[idx].real, v[:, idx].real, idx

        c = self.settings
        dav = dict(tol=c.sector_eig_tol, max_cycle=c.sector_max_cycle, max_space=c.sector_max_space, verbose=0)
        dav.update(davidson or {})
        lindep = min(EOM_LINDEP_FLOOR, EOM_LINDEP_FRACTION * c.sector_residual_tol ** 2)
        conv, e, xs = lib.davidson_nosym1(lambda xs: [self.matvec(x) for x in xs], [guess],
                                          self._precond(), nroots=1, tol=dav['tol'],
                                          lindep=lindep, max_cycle=dav['max_cycle'],
                                          max_space=dav['max_space'], pick=pick,
                                          tol_residual=c.sector_residual_tol, verbose=dav['verbose'])
        x = np.real(np.asarray(xs[0]))
        x = x / np.linalg.norm(x)
        return (bool(np.atleast_1d(conv)[0]), float(np.real(np.atleast_1d(e)[0])), x,
                float(np.sum(x[:self.n1] ** 2)), float(x[orbital] ** 2))
