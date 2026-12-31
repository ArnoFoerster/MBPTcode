"""The q -> 0 head of the screened interaction for the one-shot k-point routes (insulators, three-dimensional or slabs).

The density-fitted Coulomb kernel has no G = 0 term at q = 0. The exchange gets it back through exxdiv='ewald', the
Madelung constant chi; the screened interaction needs chi * eps^-1_00(q -> 0, w). From excitons (Omega_S, X, Y) of
transfer q

    eps^-1_00(q, w) - 1 = sum_S a_S(q) [1 / (w - Omega_S) - 1 / (w + Omega_S)],
    a_S(q) = (2 / nk) v_q |sum_ia <i k|e^{-iqr}|a k+q> (X + Y)_ia|^2,   v_q = 4 pi / (V q^2),

and the limit is the fit of `pbc_head_limit`. That fit is linear in the data, so chi (eps^-1_00(q -> 0, w) - 1), or its form
for a crystal that is not cubic, is sum_q d_q (eps^-1_00(q, w) - 1) at every frequency: a pole sum again, with the weights d_q
(Ha, some negative). chi and with it the whole head can be negative too, for a very long supercell.

At q = 0 a plane wave of G = 0 couples each orbital only to itself. Hence

  * the GW self-energy gains d_q a_S / (z - (e_m -+ Omega_S)) on the diagonal element m (`self_energy_poles`);
    it has no element between an occupied and a virtual orbital and does not change the linearized density matrix;
  * the static W of the BSE kernel and of the vertex gains one auxiliary function delta_pq at zero transfer with the static
    head, chi eps^-1_00(q -> 0, 0) in a cubic crystal (`add_static_head`).

The outer interaction of the vertex term is left without a head: its q -> 0 integrand is odd in q to leading order, so
its average leaves an error of order 1 / nk.

A slab has another limit, h of `pbc_slab_limit`, equation (3): a number at each frequency as well, on the same elements. Its Coulomb
kernel holds the head of the bare interaction itself. h is not linear in eps^-1_00, so it is no sum over the excitons, and the
spectral self-energy does not have it (`refuse_spectral_slab`).
"""
import numpy as np

from src.Base.numerics.numerics import numerics_or_default
from src.SingleReference.Periodic.pbc_casida import pair_energies, slab_or_own_kernel
from src.SingleReference.Periodic.pbc_head_limit import head_limit, in_range, inverse_dielectric, plane_wave_pairs
from src.SingleReference.Periodic.pbc_integrals import PBCDFIntegrals, zero_transfer
from src.SingleReference.Periodic.pbc_occupations import is_integer_occupation, occupied_counts, stacked_Lw
from src.SingleReference.Periodic.pbc_slab_limit import SlabHeadLimit, refuse_other_cell


def exact_exchange_share(mf):
    """The share of exact exchange at long range in the levels of `mf`: 1 for
    Hartree-Fock."""
    if getattr(mf, 'xc', None) is None:
        return 1.0
    omega, alpha, hybrid = mf._numint.rsh_and_hybrid_coeff(mf.xc)
    return hybrid if omega == 0 else alpha


def refuse_head(mf, exxdiv, own_kernel=False):
    """Refuses what the q -> 0 head of a one-shot route does not go with.

    The head is that of the screened minus that of the bare interaction, so the exchange beside it has to hold the bare one:
    exxdiv, that of Sigma_x or of the levels of a BSE, is 'ewald'. A Hartree-Fock or hybrid mean field needs it in its own
    levels too: without it their gap is too small by their share of the Madelung constant, in the poles of Sigma_c and in the
    screening, and no head repairs that. own_kernel: the integrals have a Coulomb kernel of the caller's, with its own value
    at q + G = 0."""
    if mf is None:
        raise ValueError('the q -> 0 head needs the mean field of the integrals: its orbitals and how its exchange treats '
                         'q + G = 0')
    if own_kernel:
        raise ValueError('the q -> 0 head is that of the bare Coulomb interaction; a kernel of your own has its value at '
                         'q + G = 0 already')
    if exxdiv != 'ewald':
        raise ValueError("the q -> 0 head of the screened interaction screens the exchange head of exxdiv='ewald', and "
                         f"Sigma_x has exxdiv={exxdiv!r}. Hand in what get_exchange_minus_vxc(mf, exxdiv='ewald') returns; "
                         'a plain number does not say what it holds')
    _refuse_levels_without_constant(mf)


def _refuse_levels_without_constant(mf):
    if exact_exchange_share(mf) != 0.0 and mf.exxdiv != 'ewald':
        raise ValueError("the q -> 0 head from a mean field with exact exchange needs one made with exxdiv='ewald'; this one "
                         f'has exxdiv={mf.exxdiv!r}, and a gap too small by the Madelung constant times its share of exact '
                         'exchange')


def is_slab(cell):
    return getattr(cell, 'dimension', 3) == 2


def refuse_slab_head(cell, kpts, mf, kernel, exxdiv='slab'):
    """`refuse_head` for a slab. The bare head is in the Coulomb kernel, which has to be that of `make_coulG_slab` for this
    k-mesh, in the correlation and in the exchange: exxdiv, that of the `ExchangeCorrection`, is 'slab'."""
    if mf is None:
        raise ValueError('the q -> 0 head needs the mean field of the integrals: its orbitals and how its exchange treats '
                         'q + G = 0')
    if getattr(kernel, 'slab_constant', None) is None:
        raise ValueError('the q -> 0 head of a slab screens the one that the Coulomb kernel pbc_slab_limit.make_coulG_slab(cell, '
                         'kmesh) holds, for the k-mesh of the mean field: hand it in as coulG_fn')
    refuse_other_cell(kernel, cell, kpts)
    if exxdiv != 'slab':
        raise ValueError('the q -> 0 head of a slab needs the same Coulomb kernel in Sigma_x. Hand in what '
                         'get_exchange_minus_vxc(mf, coulG_fn=make_coulG_slab(cell, kmesh)) returns')
    _refuse_levels_without_constant(mf)


def refuse_spectral_slab(cell):
    """Refuses the head of a slab in a self-energy that is a sum over excitons."""
    if is_slab(cell):
        raise NotImplementedError(
            'the spectral self-energy has no q -> 0 head for a slab: its poles are not those of the excitons. Use '
            'pbc_isdf_gw.qp_energy_thc(cell, mf, coulG_fn=pbc_slab_limit.make_coulG_slab(cell, kmesh), head=True)')


def refuse_metal(mo_occ):
    """Refuses occupations other than 2 and 0, and a number of filled levels that changes with k: a metal without smearing,
    whose dielectric function at q -> 0 is not that of an insulator."""
    f = np.asarray(mo_occ, dtype=float)
    counts = (f > 1.0).sum(axis=1)
    if not is_integer_occupation(f):
        here = 'levels are partly filled'
    elif counts.min() < counts.max():
        here = f'{counts.min()} to {counts.max()} are filled, depending on the k-point'
    else:
        return
    raise ValueError(f'the q -> 0 head is that of an insulator, with as many filled levels at every k-point; here {here}')


class DielectricHead:
    """eps^-1_00(q -> 0) of the orbitals mo_coeff (nk, nao, nmo) that `dfints` is built on. Occupations other than 2 and 0
    are refused: the pair layout would count every partly filled orbital as full. So is a metal without smearing
    (`refuse_metal`).

    shells: how many shells of smallest |q| the fit takes (`pbc_head_limit.fit_weights`).
    rep: representative of the star of each transfer (`KMeshSymmetry.transfer_rep`), which then carries the weight of the star,
    eps^-1_00 being the same over it; None uses every transfer."""

    def __init__(self, dfints, mo_coeff, shells, rep=None):
        limit = head_limit(dfints.cell, dfints.kpts, shells)
        occupied_counts(dfints.mo_occ)
        refuse_metal(dfints.mo_occ)
        self.dfints = dfints
        self.madelung, self.qnorm = limit.madelung, limit.qnorm
        # the weights of each transfer in the mean of eps^-1_00 - 1 over the directions, and in the head (Ha)
        self.weight, self.shift = limit.average, limit.shift
        if rep is not None:
            self.weight, self.shift = (np.bincount(rep, weights=w, minlength=len(rep)) for w in (self.weight, self.shift))
        self.used = np.flatnonzero(np.abs(self.weight) + np.abs(self.shift) > 1e-12)
        self.coulomb = {q: 4.0 * np.pi / (dfints.cell.vol * self.qnorm[q] ** 2) for q in self.used}
        self.amplitude = {q: self._plane_wave_ov(q, limit.qvec[q], mo_coeff) for q in self.used}

    def _plane_wave_ov(self, q, qv, C):
        """sqrt(v_q) <i k|e^{-iqr}|a k+q> in the pair layout of the Casida vectors of transfer q."""
        d = self.dfints
        kq = d.kconserv_pair[q]
        ao = plane_wave_pairs(d.cell, d.kpts[kq], qv)
        ov = [(C[k][:, :d.nocc[k]].conj().T @ ao[k] @ C[kq[k]][:, d.nocc[kq[k]]:d.norb[kq[k]]]).ravel()
              for k in range(d.nkpts)]
        return np.sqrt(self.coulomb[q]) * np.concatenate(ov)

    def static_limit(self):
        """(eps^-1_00(q -> 0, w = 0) averaged over the directions, the static head (Ha)) in the RPA; the second is madelung
        times the first in a cubic crystal."""
        total, head = 1.0, self.madelung
        for q in self.used:
            value = self._static(q)
            total += self.weight[q] * value
            head += self.shift[q] * value
        return in_range(total), head

    def _static(self, q):
        """eps^-1_00(q, w = 0) - 1 in the RPA at one transfer."""
        kq = self.dfints.kconserv_pair[q]
        M = stacked_Lw(self.dfints, kq, weight_unit=2.0)[0]
        p = self.amplitude[q]
        scaled = -(4.0 / self.dfints.nkpts) / pair_energies(self.dfints, kq, self.dfints.mo_energy)
        wing = (M * scaled) @ p.conj()
        body = np.eye(len(M)) - (M * scaled) @ M.conj().T
        return (np.sum(scaled * np.abs(p) ** 2) + wing.conj() @ np.linalg.solve(body, wing)).real

    def poles(self, excitons):
        """(Omega, a) of the head of the screened minus that of the bare interaction (Ha) from the excitons of every transfer,
        the fit weights included: madelung (eps^-1_00(q -> 0, w) - 1) in a cubic crystal."""
        Omega = np.concatenate([excitons[q][0].real for q in self.used])
        a = np.concatenate([self.shift[q] * (2.0 / self.dfints.nkpts)
                            * np.abs(self.amplitude[q] @ (excitons[q][1] + excitons[q][2])) ** 2 for q in self.used])
        return Omega, a

    def inverse_at_zero(self, excitons):
        """eps^-1_00(q -> 0, w = 0) averaged over the directions, as `static_limit` has it, from the RPA excitons of every
        transfer: refused outside (0, 1) (`pbc_head_limit.in_range`)."""
        total = 1.0
        for q in self.used:
            Omega, X, Y = excitons[q]
            total -= self.weight[q] * (4.0 / self.dfints.nkpts) * np.sum(np.abs(self.amplitude[q] @ (X + Y)) ** 2 / Omega.real)
        return in_range(total)

    def level_self_energy(self, poles, level, occupation, freq, eta):
        """The head of the diagonal Sigma_c of a level at the real frequencies freq (n,), from the `poles`:

            sum_S a_S x / (x^2 + eta^2),   x = freq - level + s Omega_S,   s = 1 for a filled level, -1 for an empty one."""
        Omega, a = poles
        x = np.asarray(freq)[:, None] - level + (1.0 if occupation > 1.0 else -1.0) * Omega
        return (x / (x ** 2 + eta ** 2)) @ a

    def self_energy_poles(self, excitons, kp, T):
        """(w, ca, al) of the head of Sigma_c at kp over the levels sum_m |m> T_mj^*, in the scaling
        Sigma_pq = sum_K (al_p ca_q^* + ca_p al_q^*) / (z - w)."""
        Omega, a = self.poles(excitons)
        d = self.dfints
        s = np.where(np.arange(d.nmo) < d.nocc[kp], 1.0, -1.0)
        w = d.mo_energy[kp][None, :] - s[None, :] * Omega[:, None]
        ca = (np.sqrt(0.5 * np.abs(a))[:, None, None] * T[None]).reshape(-1, T.shape[1])
        return w.ravel(), ca, np.repeat(np.sign(a), d.nmo)[:, None] * ca


class SlabDielectricHead(DielectricHead):
    """The static head of a slab with a gap from its fitted integrals, for a BSE. The integrals hold the head of the bare
    interaction (`madelung`), so what W gains is the screening of it alone, h of `pbc_slab_limit.SlabHeadLimit`, below zero.

    env: the `SlabDielectricEnvironment` of integrals with a reaction field. It is part of the interaction that the slab screens."""

    def __init__(self, dfints, mo_coeff, shells, env=None):
        occupied_counts(dfints.mo_occ)
        refuse_metal(dfints.mo_occ)
        self.dfints, self.limit = dfints, SlabHeadLimit(dfints.cell, dfints.kpts, shells, env)
        self.madelung, self.coulomb, self.used = self.limit.slab.constant, self.limit.coulomb, self.limit.used
        self.amplitude = {q: self._plane_wave_ov(q, self.limit.qvec[q], mo_coeff) for q in self.used}

    def static_limit(self):
        """(eps^-1, h) at w = 0 in the RPA (`SlabHeadLimit.static`)."""
        return self.limit.static(sum(self.limit.share(q, self._static(q)) for q in self.used))

    def poles(self, excitons):
        refuse_spectral_slab(self.dfints.cell)

    inverse_at_zero = poles


def plane_wave_elements(cell, kpts, mo_coeff, kplus, qvec, used):
    """{q: (nk, nmo, nmo)}, <m k|e^{-iqr}|n k+q> between the orbitals for the transfers `used`, q at its image qvec[q]."""
    out = {}
    for q in used:
        ao = plane_wave_pairs(cell, np.asarray(kpts)[kplus[q]], qvec[q])
        out[q] = np.array([mo_coeff[k].conj().T @ ao[k] @ mo_coeff[kplus[q][k]] for k in range(len(ao))])
    return out


class PolarizabilityHead:
    """The head from the polarizability in interpolation points, for the imaginary axis: of the screened minus that of the bare
    interaction (Ha),

        h(i nu) = sum_q d_q (eps^-1_00(q, i nu) - 1).

    The interpolation reproduces the products of orbitals up to an error that does not vanish as q -> 0, while
    <i k|e^{-iqr}|a k+q> does, and v_q = 4 pi / (V q^2) magnifies its square. So these elements are made from the orbitals.

    used: the transfers with a weight in the fit. plane_wave(q): the elements (nk, nmo, nmo) between all orbitals for
    `pbc_isdf_rpa.polarizability_q_frequency`, None for a transfer that is not used."""

    def __init__(self, cell, kpts, mo_coeff, mo_occ, kplus, shells):
        limit = head_limit(cell, kpts, shells)
        refuse_metal(mo_occ)
        self.weight, self.shift = limit.average, limit.shift
        self.used = np.flatnonzero(np.abs(self.weight) + np.abs(self.shift) > 1e-12)
        self.coulomb = {q: 4.0 * np.pi / (cell.vol * limit.qnorm[q] ** 2) for q in self.used}
        self.elements = plane_wave_elements(cell, kpts, mo_coeff, kplus, limit.qvec, self.used)

    def plane_wave(self, q):
        return self.elements.get(q)

    def share(self, q, Pi, Vq, Wt):
        """The part of transfer q in the sum that `total` takes, from its Pi with the plane wave as the last function, the
        interaction Vq between the points and the screened minus the bare one, Wt (nw, npts, npts)."""
        return self._part(q, inverse_dielectric(self.coulomb[q], Pi, lambda m, x: Wt[m] @ x + Vq @ x).real)

    def _part(self, q, change):
        return self.shift[q] * change

    def total(self, parts):
        """h (nw,) from the sum of the `share` of every transfer in `used`."""
        return parts

    def inverse_at_zero(self, Pi, V):
        """eps^-1_00(q -> 0, w = 0) averaged over the directions, refused outside (0, 1) (`pbc_head_limit.in_range`). Pi(q): the
        static polarizability of a transfer (1, npts + 1, npts + 1) with the plane wave as the last function; V: the bare
        interaction between the points at every transfer."""
        total = 1.0
        for q in self.used:
            total += self.weight[q] * self._static(q, Pi(q), V[q])
        return in_range(total)

    def _static(self, q, p, Vq):
        """eps^-1_00(q, w = 0) - 1 at one transfer."""
        body = np.eye(len(Vq)) - Vq @ p[0, :-1, :-1]
        return inverse_dielectric(self.coulomb[q], p, lambda m, x: np.linalg.solve(body, Vq @ x))[0].real


class SlabPolarizabilityHead(PolarizabilityHead):
    """`PolarizabilityHead` for a slab: h of `pbc_slab_limit.SlabHeadLimit`. The transfers add up to the polarizability of the
    layer, and `total` makes h from it."""

    def __init__(self, cell, kpts, mo_coeff, mo_occ, kplus, shells):
        refuse_metal(mo_occ)
        self.limit = SlabHeadLimit(cell, kpts, shells)
        self.used, self.coulomb = self.limit.used, self.limit.coulomb
        self.elements = plane_wave_elements(cell, kpts, mo_coeff, kplus, self.limit.qvec, self.used)

    def _part(self, q, change):
        return self.limit.share(q, change)

    def total(self, parts):
        return self.limit.head(parts)

    def inverse_at_zero(self, Pi, V):
        """eps^-1 at w = 0 as h has it, one plus h over the head of the bare interaction (`SlabHeadLimit.static`)."""
        return self.limit.static(sum(self._part(q, self._static(q, Pi(q), V[q])) for q in self.used))[0]


def polarizability_head(cell, kpts, mo_coeff, mo_occ, kplus, shells):
    """The `PolarizabilityHead` that belongs to the dimension of the cell."""
    kind = SlabPolarizabilityHead if is_slab(cell) else PolarizabilityHead
    return kind(cell, kpts, mo_coeff, mo_occ, kplus, shells)


def one_shot_head(dfints, exxdiv, numerics=None):
    """The `DielectricHead` of the mean field behind `dfints`, beside an exchange of convention `exxdiv`, or a refusal
    (`refuse_head`). The shells of its fit are pbc_scgw.head_shells of `numerics`, as in every route. For a slab the
    `SlabDielectricHead`, whose exchange is that of the Coulomb kernel in the integrals (`refuse_slab_head`)."""
    shells = numerics_or_default(numerics).pbc_scgw.head_shells
    if is_slab(dfints.cell):
        refuse_slab_head(dfints.cell, dfints.kpts, dfints.mf, slab_or_own_kernel(dfints))
        return SlabDielectricHead(dfints, dfints.mf.mo_coeff, shells, getattr(dfints, 'environment', None))
    refuse_head(dfints.mf, exxdiv, own_kernel=hasattr(dfints, 'coulG_fn'))
    return DielectricHead(dfints, dfints.mf.mo_coeff, shells)


def add_static_head(dfints, W_all, head, chi):
    """(dfints, W_all) with an auxiliary function of zero transfer that gives W the static head (Ha, of either sign) on
    delta_pq delta_rs. Its scale only divides `head` between the factor and W: sqrt(nk |chi|), chi the head of the bare
    interaction, unless that is smaller than the head."""
    zero = zero_transfer(dfints)
    scale = max(abs(chi), abs(head))
    # one between an orbital and itself, nothing in a place without one
    there = ~np.isnan(dfints.mo_energy)[:, None, None, :]
    row = np.sqrt(dfints.nkpts * scale) * np.eye(dfints.nmo) * there
    L, W = list(dfints.L), list(W_all)
    L[zero] = np.concatenate([L[zero], row], axis=1)
    n = len(W[zero])
    grown = np.zeros((n + 1, n + 1), dtype=np.complex128)
    grown[:n, :n], grown[n, n] = W[zero], head / scale
    W[zero] = grown
    out = PBCDFIntegrals(L, dfints.kconserv_pair, dfints.mo_energy, dfints.mo_occ, dfints.kpts,
                         cell=dfints.cell, mf=dfints.mf)
    out.static_head = head
    out.zero_exchange = getattr(dfints, 'zero_exchange', None)        # orthogonal orbitals do not see the constant there
    return out, W


def with_static_head(dfints, W_all, head):
    """(dfints, W_all, eps^-1_00(q -> 0)) for a BSE whose W has the static head of a `DielectricHead`: the attraction of every
    pair gains it, on the diagonal of the matrix A at any total momentum and nowhere in B. The levels that belong with it hold
    the Madelung constant of the bare exchange, as those of Kohn-Sham, of a Hartree-Fock mean field with exxdiv='ewald', or of
    G0W0 with the head. The integrals of a slab hold that constant too, and W gains the difference of the two heads."""
    eps_inverse, static = head.static_limit()
    return (*add_static_head(dfints, W_all, static, head.madelung), eps_inverse)
