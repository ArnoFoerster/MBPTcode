"""Multilevel CC3 (CC3-in-CCSD-in-CC2): CC3 triples in a triples space, CCSD doubles in a larger CCSD space, CC2
doubles outside it, singles in every orbital, all in one coupled solve (Myhre, Sanchez de Meras, Koch, JCP 141,
224105 (2014), Eqs. 33-37; Myhre, Koch, JCP 145, 044111 (2016)). The spaces come from natural orbitals of the CC2
amplitudes (the CCSD space) and of the triples of a T(CC2) pass (the triples virtuals).

Orbitals: one rotation inside the occupied and inside the virtual block; the CCSD space is the leading oa occupied
and va virtual orbitals, the triples space the leading ot <= oa occupied and vt <= va virtual ones. Each of the three
groups of a block (triples, CCSD only, CC2 only) is semicanonical, so the Fock matrix is diagonal on every group but
couples the groups. With T2 = T2A + T2S (A: every index in the CCSD space; S: the rest), H^ = e^-T1 H e^T1 and F the
bare Fock matrix:

    Omega_1  = <mu_1| H^ + [H^, T2] + [H^, T3] |0>                         (singles, all orbitals)
    Omega_2A = <mu_2A| H^ + [H^, T2] + 1/2 [[H^, T2], T2] + [H^, T3] |0>   (CCSD doubles)
    Omega_2S = <mu_2S| H^ + [H^, T2A] + [F, T2S] |0>                        (CC2 doubles)
    T3       = -<mu_3T| [H^, T2] |0> / D3                                    (triples space only, all of T2)

The excited states are the eigenvectors of the derivative of these equations with the triples folded exactly as in
CC3 (A_SD,T (w - D3)^-1 A_T,SD on the triples space); the CC2 doubles rows are
    <mu_2S| [H^, R1] + [[H^, R1], T2A] + [H^, R2A] + [F, R2S] |0>
and they take no triples terms. Limits: every orbital in both spaces is CC3; empty spaces are CC2.

Cost (MultilevelSpace, MLCC3): the triples kernels run on the triples space alone (cc3.triples, TriplesPass(space=)):
one pass costs about ot^3 vt^3 (v + o) against o^3 v^4. The CCSD rows come from the RI-CCSD kernel on the CCSD block
of the output only (ccsd.kernel, output range; the ladder about oa^2 va^2 v^2), the CC2 rows from the term lists of
order zero and one in T2 with T2 (or R2) restricted to the CCSD block, and the bare Fock terms on T2S (or R2S)
(dfbase.hamiltonian.evaluate_in_spaces). Every restriction is exact: a factor that vanishes outside its block is summed
on the block only.

Device (Numerics cc3.device='gpu'): the triples passes run the device kernels of cc3.triples on the triples
space (their T3 cache on the device), the CC2 rows the device term lists (DFSpace.operands), the CCSD rows the RI-CCSD
kernel where the space places it (DFSpace.ccsd_kernel), and in a Jacobian product the pass runs beside the rows
(DFSpace.rows_and_pass); the spaces, the solvers and the checkpoint stay on the host. The checkpoint keeps the gauge of
the CCSD and of the triples space (Checkpoint.gauge) before their stages.
"""
import time

import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import MLCC3_DENSITY_GAUGE_TOL
from src.Base.utils.parallel.mpi_grid import lockstep
from src.SingleReference.CC.cc3 import corrections as triples_correction
from src.SingleReference.CC.dfbase.device import to_host
from src.SingleReference.CC.cc3.model import CC3
from src.SingleReference.CC.cc3.triples import TriplesPass
from src.SingleReference.CC.dfbase.hamiltonian import DFHamiltonian, fock
from src.SingleReference.CC.cc3.space import EESpace
from src.SingleReference.CC.ccsd.model import TERMS
from src.SingleReference.CC.dfbase.space import EECC3NotConverged
from src.Solvers.diis import diis_host_gb, make_diis


def _order(term, kind):
    """The number of factors of `kind` in a term."""
    return sum(f[0] == kind for f in term[1])


def _bare_fock_terms(term):
    """A term whose integrals are all Fock elements (no two-electron factor)."""
    return all(f[0] != 'g' for f in term[1])


def _part(spec, keep):
    """spec with the terms keep(term) selects."""
    return {'out': spec['out'], 'terms': [t for t in spec['terms'] if keep(t)]}


class MultilevelSpace(EESpace):
    """An EESpace on rotated orbitals with a CCSD space (the leading ccsd = (oa, va) occupied and virtual orbitals) and a
    triples space (the leading t3 = (ot, vt), inside it); eps: the diagonal of the Fock matrix in the rotated basis
    (semicanonical groups: the triples denominators and the preconditioners). Its rows are those of the multilevel
    equations (sd_rows, right_sd, ground_residual), its triples passes run on the triples space; it has no triples
    correction."""

    def __init__(self, h1, b, eps, no, spin, ccsd, t3, verbose=False, numerics=None):
        super().__init__(h1, b, eps, no, spin, verbose, numerics)
        (oa, va), (ot, vt) = (int(x) for x in ccsd), (int(x) for x in t3)
        if not (0 <= ot <= oa <= no and 0 <= vt <= va <= self.nv):
            raise ValueError(f'spaces must nest: triples {t3} inside CCSD {ccsd} inside ({no}, {self.nv})')
        self.ccsd, self.t3_space = (oa, va), (ot, vt)
        # the CCSD block of a doubles array (a, b, i, j)
        self.block = (slice(0, va), slice(0, va), slice(0, oa), slice(0, oa))
        self._ranges_a = (slice(0, oa), slice(0, va))
        f = fock(h1, [(b, b)], no)
        # the bare Fock operator alone (its terms have no two-electron factor)
        self.h_fock = DFHamiltonian({'aa': f, 'bb': f}, {}, no)
        gs = TERMS['GS'][(2, 'abab')]
        self.specs = {'gs_low': _part(gs, lambda t: _order(t, 't2') <= 1),
                      'gs_fock': _part(gs, lambda t: _order(t, 't2') == 1 and _bare_fock_terms(t))}
        for spin_block in ('aaaa', 'abab'):
            r21, r22 = TERMS['R'][(2, 1, spin_block)], TERMS['R'][(2, 2, spin_block)]
            self.specs[('r21_low', spin_block)] = _part(r21, lambda t: _order(t, 't2') <= 1)
            self.specs[('r22_0', spin_block)] = _part(r22, lambda t: _order(t, 't2') == 0)
            self.specs[('r22_fock', spin_block)] = _part(r22, lambda t: _order(t, 't2') == 0 and _bare_fock_terms(t))

    # ---- pieces -------------------------------------------------------------------------------------------------
    def _in(self, spec, ham, vectors, spaces=None):
        """evaluate_in_spaces on the driver's evaluator: spaces names the vector kinds confined to the CCSD block. On a
        device the terms run there (DFSpace.operands), the result comes back to the host."""
        a = self._ranges_a
        ham, vectors = self.operands(ham, vectors)
        y = self.ev.evaluate_in_spaces(spec, ham, vectors, {k: a for k in (spaces or ())})
        self.watch('rows', self.log)
        return to_host(y)

    def _kernel_space(self):
        """The output range of the RI-CCSD kernel's doubles: the CCSD block, or the whole space when the block is
        empty (its rows then go nowhere)."""
        return self.ccsd if min(self.ccsd) > 0 else None

    def _outside(self, x):
        """x with its CCSD block zeroed (a copy): the S part of a doubles array."""
        y = x.copy()
        y[self.block] = 0.0
        return y

    def triples_row_mask(self, y2):
        """Triples images of the doubles rows on the CCSD doubles only (the CC2 rows get none)."""
        out = []
        for x in y2:
            if x is None:
                out.append(None)
                continue
            y = np.zeros_like(x)
            y[self.block] = x[self.block]
            out.append(y)
        return out

    def _triples_kernel(self):
        return TriplesPass(self.no, self.nv, self.eps, block=self.occ_block, device=self.device,
                           doubles=self.numerics.cc3.device_doubles, space=self.t3_space)

    def correction_kernel(self):
        raise ValueError('the multilevel space has no triples correction')

    # ---- ground state -------------------------------------------------------------------------------------------
    def ground_residual(self):
        """(r1, r2_abab) of the multilevel equations at the current amplitudes (one triples pass)."""
        t2s = self.t2_blocks(self._outside(self.t2ab))
        # the singles whole and the doubles on the CCSD block from the RI-CCSD kernel's output range
        r1, ccsd, _ = self.ccsd_kernel().ground(space=self._kernel_space())
        ccsd = ccsd[self.block]
        r2 = self._in(self.specs['gs_low'], self.hd, self.t2, ('t2',))
        r2 += self._in(self.specs['gs_fock'], self.h_fock, t2s)
        img = self.ground_images()
        r1 = r1 + img['res']['aa']
        r2[self.block] = ccsd + img['res']['abab'][self.block]
        return r1, 0.5 * (r2 + r2.transpose(1, 0, 3, 2))

    # ---- singles and doubles rows of the Jacobian ---------------------------------------------------------------
    def sd_rows(self, r1, r2, s=None):
        """Singles and doubles rows of the multilevel Jacobian without triples terms at parity s: (y1, [y2_aaaa,
        y2_abab]) (the same-spin block None for a singlet, whose packed vectors do not keep it)."""
        s = self.s if s is None else s
        v = dict(self.t2, **self.right_vectors(r1, r2, s))
        # the singles whole and the doubles on the CCSD block from the RI-CCSD kernel's output range
        y1, block = self.ccsd_kernel().right(r1, r2, s, space=self._kernel_space())
        vs = self.right_vectors(None, [self._outside(x) for x in r2], s)
        y2 = []
        for spin in ('aaaa', 'abab'):
            if spin == 'aaaa' and s > 0:
                y2.append(None)
                continue
            y = self._in(self.specs[('r21_low', spin)], self.hd, v, ('t2',))
            y += self._in(self.specs[('r22_0', spin)], self.hd, v, ('r2',))
            y += self._in(self.specs[('r22_fock', spin)], self.h_fock, vs)
            y[self.block] = block[0 if spin == 'aaaa' else 1][self.block]
            y2.append(y)
        return y1, y2

    def right_sd(self, r1, r2):
        y1, y2 = self.sd_rows(r1, r2)
        if y2[0] is None:
            y2[0] = y2[1] - y2[1].transpose(1, 0, 2, 3)
        return y1, y2


class MLCC3(CC3):
    """Multilevel CC3 on a MultilevelSpace: the CC3 model's entries with the multilevel ground state (ground) and the
    multilevel Jacobian product (product: the space's rows, the triples terms on the CCSD doubles); the roots are
    CC3's (the multimodel solver on the space's rows and masked triples images)."""
    name = 'mlcc3'

    def ground(self):
        """Multilevel ground state (amplitudes left on the space) from its current amplitudes (zero if none), by
        quasi-Newton steps on the multilevel singles + doubles Jacobian (GMRES to the cc3 section's ground_inner) with DIIS, to max
        |residual| below the cc3 section's ground_conv_tol. Returns the correlation energy."""
        d, stats = self.space, self.stats
        num = d.numerics.cc3
        t1 = np.zeros_like(d.d1) if d.t1 is None else d.t1
        t2ab = np.zeros_like(d.d2) if d.t2ab is None else d.t2ab
        diis = make_diis(num, t1.size + t2ab.size, d.log)
        self.held_gb = diis_host_gb(diis, t1.size + t2ab.size)
        for it in range(num.ground_max_cycle):
            d.set_amplitudes(t1, t2ab, True, 'mlcc3')
            t = time.time()
            r1, r2 = lockstep(d.ground_residual())
            stats.passes += 1
            stats.t_pass += time.time() - t
            res = max(np.max(np.abs(r1)), np.max(np.abs(r2)))
            stats.outer.append(float(res))
            d.log(f'mlcc3 ground it {it}: E {d.energy():.12f} max|r| {res:.2e}')
            if res < num.ground_conv_tol:
                return d.energy()
            dt1, dt2 = self.ground_step(r1, r2)
            x = diis.update(np.concatenate([(t1 + dt1).ravel(), (t2ab + dt2[1]).ravel()]),
                            np.concatenate([dt1.ravel(), dt2[1].ravel()]))
            t1, t2ab = x[:t1.size].reshape(d.d1.shape), x[t1.size:].reshape(d.d2.shape)
        flag('ee_cc3_ground_not_converged', f'multilevel ground state not converged in {num.ground_max_cycle} cycles '
             f'(max|r| {res:.2e}); the last iterate is kept', EECC3NotConverged)
        return d.energy()

    def product(self, r1, r2, omega):
        """A_eff(w) (r1, r2) of the multilevel model: the space's rows, the triples terms on the CCSD doubles (on a
        device the pass runs beside the host rows, DFSpace.rows_and_pass)."""
        d = self.space
        (y1, y2), img = d.rows_and_pass(lambda: d.right_sd(r1, r2), **self._triples_job(r1, r2, omega))
        add = d.triples_row_mask([img['t3']['aaaa'] + img['fold']['aaaa'], img['t3']['abab'] + img['fold']['abab']])
        return y1 + img['fold']['aa'], [y2[0] + add[0], y2[1] + add[1]]


# ---- automatic spaces -----------------------------------------------------------------------------------------------
def kept_count(occupations, cut):
    """The fewest leading (largest) occupations holding a fraction 1 - cut of their sum (0 for a zero density)."""
    n = np.sort(np.clip(occupations, 0.0, None))[::-1]
    if n.sum() == 0.0:
        return 0
    return int(min(len(n), np.searchsorted(np.cumsum(n), (1.0 - cut) * n.sum()) + 1))


def amplitude_densities(ground_t2, states):
    """Occupied and virtual one-particle densities of a closed-shell doubles amplitude set (ground_t2: abab
    (v, v, o, o) or None) and of states [(r1 (v, o), (r2_aaaa, r2_abab))], each part scaled to unit trace so the
    ground state and every state weigh the same: (D_occ (o, o), D_vir (v, v))."""
    parts = []
    if ground_t2 is not None:
        t = ground_t2
        do = 2.0 * np.einsum('abik,abjk->ij', t, t, optimize=True) - np.einsum('abik,bajk->ij', t, t, optimize=True)
        dv = 2.0 * np.einsum('acij,bcij->ab', t, t, optimize=True) - np.einsum('acij,cbij->ab', t, t, optimize=True)
        parts.append((do, dv))
    for r1, r2 in states:
        do = r1.T @ r1 + np.einsum('abik,abjk->ij', r2[1], r2[1], optimize=True) \
            + 0.5 * np.einsum('abik,abjk->ij', r2[0], r2[0], optimize=True)
        dv = r1 @ r1.T + np.einsum('acij,bcij->ab', r2[1], r2[1], optimize=True) \
            + 0.5 * np.einsum('acij,bcij->ab', r2[0], r2[0], optimize=True)
        parts.append((do, dv))
    do = sum(p[0] / np.trace(p[0]) for p in parts)
    dv = sum(p[1] / np.trace(p[1]) for p in parts)
    return do, dv


def triples_virtual_density(parts):
    """The virtual density that picks the triples virtual space: the virtual triples densities of a T(CC2) pass
    (SingletTriples.correction(densities=True): the ground-state T3 and each singlet state's right and left
    triples), each scaled to unit trace, summed."""
    return sum(x / np.trace(x) for x in parts if np.trace(x) > 0)


def natural_order(density):
    """Eigenvectors of a density (columns) and eigenvalues, largest first."""
    w, v = np.linalg.eigh(0.5 * (density + density.T))
    order = np.argsort(w)[::-1]
    return v[:, order], w[order]


def nested_basis(eps_block, outer_vectors, n_outer, inner_density, n_inner):
    """One block's rotation (columns = new orbitals) and orbital energies: the first n_inner orbitals span the inner
    space (natural orbitals of inner_density projected on the outer space), the next n_outer - n_inner the rest of
    the outer space (the leading n_outer columns of outer_vectors), then the remaining orbitals; each of the three
    groups semicanonical."""
    outer, rest = outer_vectors[:, :n_outer], outer_vectors[:, n_outer:]
    v, _ = natural_order(outer.T @ inner_density @ outer)
    inner, mid = outer @ v[:, :n_inner], outer @ v[:, n_inner:]
    cols, energies = [], []
    for group in (inner, mid, rest):
        if group.shape[1] == 0:
            continue
        e, rot = np.linalg.eigh(group.T @ np.diag(eps_block) @ group)
        cols.append(group @ rot)
        energies.append(e)
    return np.hstack(cols), np.concatenate(energies)


def multilevel_spaces(eps, no, ground_t2, states, cut_ccsd, cut_t3, triples_vir=None):
    """Nested spaces from natural orbitals of the CC2 amplitudes (amplitude_densities of the ground state and the
    states): the CCSD space keeps 1 - cut_ccsd of the trace of each block's density (None: the whole block); the
    triples space holds every occupied orbital of the CCSD space and the virtuals keeping 1 - cut_t3 of the trace of
    triples_vir (the T(CC2) triples density, triples_virtual_density; None: the CC2 virtual density) projected on
    the CCSD virtuals. Returns (u (n, n) block rotation, eps in the rotated basis (semicanonical groups), info with
    the sizes ccsd_occ, ccsd_vir, t3_occ, t3_vir, n_occ, n_vir); the spaces are the leading orbitals of each block."""
    do, dv = amplitude_densities(ground_t2, states)
    nv = len(eps) - no
    blocks = {}
    for name, dens, e in (('occ', do, eps[:no]), ('vir', dv, eps[no:])):
        vec, occ = natural_order(dens)
        n2 = len(occ) if cut_ccsd is None else max(1, kept_count(occ, cut_ccsd))
        if name == 'occ':
            inner, n3 = dens, n2
        else:
            inner = dv if triples_vir is None else triples_vir
            outer = vec[:, :n2]
            w = natural_order(outer.T @ inner @ outer)[1]
            n3 = n2 if cut_t3 is None else max(1, min(n2, kept_count(w, cut_t3)))
        rot, energies = nested_basis(e, vec, n2, inner, n3)
        blocks[name] = (rot, energies, n2, n3)
    u = np.zeros((no + nv, no + nv))
    u[:no, :no], u[no:, no:] = blocks['occ'][0], blocks['vir'][0]
    eps_r = np.concatenate([blocks['occ'][1], blocks['vir'][1]])
    info = dict(n_occ=int(no), n_vir=int(nv), ccsd_occ=int(blocks['occ'][2]), ccsd_vir=int(blocks['vir'][2]),
                t3_occ=int(blocks['occ'][3]), t3_vir=int(blocks['vir'][3]))
    return u, eps_r, info


def rotated(h1, b, u):
    """Core Hamiltonian and DF factors in the rotated orbitals u (columns)."""
    return u.T @ h1 @ u, np.einsum('Qpq,pr,qs->Qrs', b, u, u, optimize=True)


def rotate_state(u, no, r1, r2):
    """A state's (r1, (r2_aaaa, r2_abab)) in the rotated orbitals (also a ground state's t2: r2 a one-item list)."""
    uo, uv = u[:no, :no], u[no:, no:]
    rot2 = [np.einsum('abij,ac,bd,ik,jl->cdkl', x, uv, uv, uo, uo, optimize=True) for x in r2]
    return uv.T @ r1 @ uo, rot2


# ---- the 'mlcc3' step of drivers.ee.excitation_energies ------------------------------------------------------------
def excited_states(d, sub, starts, rows, ckpt, cc2_amplitudes, space, spins, numerics, verbose=False,
                   triples_density=None, density_basis=None):
    """Multilevel CC3 roots of every spin on the drivers d (the space of the run's increments: frozen natural
    virtuals or all) from their CC2 states sub, written into rows as mlcc3_omega = omega + w_ML - w_CC2 (the
    increment convention of excitation_energies) with the space sizes, the cuts, the triples passes and the seconds.

    cc2_amplitudes: the CC2 (t1, t2ab) of that space; space: its (core Hamiltonian, DF factors, orbital energies);
    density_basis: the drivers' virtuals in the canonical ones (None: the canonical ones). The triples virtual space
    comes from triples_density, a T(CC2) triples density handed in (usable_density), or else from a T(CC2) pass with
    densities on each singlet CC2 state (stages mlcc3_t3_density_<n>); rows[spin][0]['mlcc3_t3_density'] says which.
    Stages: mlcc3_spaces (rotation, orbital energies, sizes), mlcc3_ground, mlcc3_<spin>."""
    cut = numerics.cc3
    no = d[spins[0]].no
    t = time.time()
    dens, source = usable_density(triples_density, density_basis)
    if dens is None:
        if 'singlet' not in spins:
            raise ValueError("mlcc3 picks its triples space from the singlet states' T(CC2) triples densities: run "
                             'the singlets too, or hand in a triples density of this run\'s orbitals')
        ds = d['singlet']
        ds.set_amplitudes(*cc2_amplitudes, True, 'cc2')
        parts = []
        for n, root in enumerate(sub['singlet']):
            got = ckpt.stage(f'mlcc3_t3_density_{n}', lambda root=root: triples_correction.correct(
                ds, root, densities=True)['triples_densities'])
            parts += ([got['ground']] if n == 0 else []) + [got['right'], got['left']]
        dens = triples_virtual_density(parts)

    def spaces():
        states = [(r['r1'], r['r2']) for spin in spins for r in sub[spin]]
        u, er, info = multilevel_spaces(space[2], no, cc2_amplitudes[1], states, cut.mlcc3_cut_ccsd,
                                        cut.mlcc3_cut_t3, dens)
        # natural orbitals made on several nodes may differ in sign or in the last bits: rank 0's on every rank
        u, er = lockstep((u, er), check=True)
        return u, er, info
    u, er, info = ckpt.stage('mlcc3_spaces', spaces)
    record = dict(mlcc3_cut_ccsd=cut.mlcc3_cut_ccsd, mlcc3_cut_t3=cut.mlcc3_cut_t3,
                  **{f'mlcc3_{k}': v for k, v in info.items()})
    rows[spins[0]][0].update(time_mlcc3_spaces=time.time() - t, mlcc3_t3_density=source)
    t = time.time()
    h1r, br = rotated(space[0], space[1], u)
    # the stages below hold amplitudes in the rotated orbitals of the two spaces: a resume whose CCSD or triples
    # orbitals differ in sign or rotation is refused (Checkpoint.gauge, on the factors of each space's orbitals)
    for name, (o, v) in (('mlcc3_ccsd', (info['ccsd_occ'], info['ccsd_vir'])),
                         ('mlcc3_t3', (info['t3_occ'], info['t3_vir']))):
        ckpt.gauge(name, br[:, np.r_[0:o, no:no + v]][:, :, np.r_[0:o, no:no + v]])
    # the spaces of the earlier stages keep no device arrays into this one (held operands, the CC2 kernel's arrays, the
    # T3 cache): they are made again from the amplitudes if a space is used again; the pool's blocks go back
    for earlier in d.values():
        earlier.release_device_state()
    x = {spin: MultilevelSpace(h1r, br, er, no, spin, (info['ccsd_occ'], info['ccsd_vir']),
                             (info['t3_occ'], info['t3_vir']), verbose, numerics) for spin in spins}
    first = x[spins[0]]
    first.watch('at the start of the multilevel stages', first.log, force=True)

    def ground():
        model = MLCC3(first)
        t1, (t2,) = rotate_state(u, no, cc2_amplitudes[0], [cc2_amplitudes[1]])
        t1, t2 = lockstep((t1, t2))
        first.set_amplitudes(t1, t2, True, 'mlcc3')
        model.ground()
        return first.t1, first.t2ab, model.stats.as_dict()
    t1, t2, gstats = ckpt.stage('mlcc3_ground', ground)
    first.set_amplitudes(t1, t2, True, 'mlcc3')
    for other in x.values():
        if other is not first:
            other.share_ground_state(first)
    rows[spins[0]][0].update(time_mlcc3_ground=time.time() - t, mlcc3_ground_passes=gstats['passes'])
    for spin in spins:
        t = time.time()

        def roots(spin=spin):
            model = MLCC3(x[spin])
            begin = [(w,) + rotate_state(u, no, r['r1'], r['r2']) for w, r in zip(starts[spin], sub[spin])]
            found = model.roots(begin)
            return [dict(omega=r['omega'], r1=r['r1']) for r in found], model.stats.as_dict()
        found, stats = ckpt.stage(f'mlcc3_{spin}', roots)
        # the next spin's roots start without this space's device arrays (its kernels, CC2 factors, held operands)
        x[spin].release_device_state()
        for row, r, y in zip(rows[spin], sub[spin], found):
            row.update(mlcc3_omega=row['omega'] + y['omega'] - r['omega'], mlcc3_passes=stats['passes'],
                       mlcc3_sd_products=stats['sd_products'], time_mlcc3=time.time() - t, **record)


def usable_density(given, density_basis):
    """(virtual triples density in the drivers' virtuals, its source) from a density handed in, or (None, why not):
    given = {'density': (m, m) array in some virtual basis, 'basis': (nv, m) that basis in this run's canonical
    virtuals (None: the canonical virtuals themselves), 'gauge': 'ao' when the basis was mapped through the AO
    coefficients of both runs (exact), 'assumed' when it is the other run's own canonical basis taken as this run's}.
    An assumed gauge is accepted only when both runs took frozen natural virtuals and their projectors on them agree
    to MLCC3_DENSITY_GAUGE_TOL (the same canonical orbitals and the same FNO space): orbital signs and rotations among
    degenerate orbitals differ between SCF runs on different machines, and a density in another gauge would pick
    the wrong triples space."""
    if given is None:
        return None, 'computed'
    basis = given.get('basis')
    if given.get('gauge') != 'ao':
        if basis is None or density_basis is None or basis.shape != density_basis.shape:
            return None, 'computed (the file\'s orbitals cannot be checked against this run\'s)'
        diff = float(np.max(np.abs(basis @ basis.T - density_basis @ density_basis.T)))
        if diff > MLCC3_DENSITY_GAUGE_TOL:
            return None, f'computed (the file\'s frozen natural virtuals differ by {diff:.1e})'
    full = given['density'] if basis is None else basis @ given['density'] @ basis.T
    mine = full if density_basis is None else density_basis.T @ full @ density_basis
    return mine, 'given'
