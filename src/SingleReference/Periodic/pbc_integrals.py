"""k-point density-fitted 3-center MO integrals -- the periodic analog of
Base/pyscf/pyscf_interface.get_density_fitting_coefficients + DFIntegrals.

Builds the complex 3-center MO tensors organized by momentum transfer q, plus
the k-point occ/virt bookkeeping and momentum-conservation maps that every
other periodic module needs.

Convention (verified against pyscf.pbc.df.GDF.ao2mo, see
tests/test_pbc_df_integrals.py):

  L^{ki,kj}_{L,ij} is built from mydf.sr_loop([kpts[ki], kpts[kj]]) followed
  by the same _ao2mo.r_e2 + _conc_mos MO transform pyscf.pbc.gw.krgw_ac uses.
  The density-fitted chemist ERI then factorizes with NO conjugation:

      (i_{ki} j_{kj} | k_{kk} l_{kl}) = sum_L L^{ki,kj}_{L,ij} L^{kk,kl}_{L,kl}

  whenever momentum is conserved: ki - kj + kk - kl = 0 (mod reciprocal
  lattice). Hermiticity of the 3-center object gives
  L^{ki,kj}_{L,ij}.conj() = L^{kj,ki}_{L,ji}, which is why physics
  contractions (polarizability, W) conjugate the bra-side factor -- see
  krgw_ac.get_rho_response for that pattern; it is consistent with the
  no-conjugation ERI factorization above.

Organized by momentum transfer: for a fixed transfer index q, every k-pair
(ki, ki+q) shares the SAME auxiliary momentum (kj - ki = kpts[q]), hence the
same naux, so L for a given q is a dense array (nkpts, naux_q, nmo, nmo).
"""
import numpy as np
from pyscf import lib
from pyscf.ao2mo import _ao2mo
from pyscf.ao2mo.incore import _conc_mos
from pyscf.data import elements
from pyscf.gto.ecp import core_configuration
from pyscf.pbc.df import GDF, MDF
from pyscf.pbc.df.df import _load3c, make_modrho_basis
from pyscf.pbc.lib.kpts_helper import is_zero

from src.Base.numerical_flags import collecting, flag
from src.Base.pyscf.kpoint_mean_field import without_placeholders


class FitLacksFunctions(RuntimeWarning):
    """The Gaussian fit of a mean field has no function of an angular momentum that its orbital products need."""


def kpoint_matches(kscaled, target, tol=1e-8):
    """Indices of the scaled k-points equal to `target` up to a reciprocal
    lattice vector (fractional coordinates, `tol` on the distance)."""
    diff = kscaled - target
    return np.where(np.linalg.norm(np.round(diff) - diff, axis=1) < tol)[0]


def bz_index(kscaled, kvec):
    """(idx, G0scaled) with kvec == kscaled[idx] + G0scaled, G0scaled integer."""
    idx = kpoint_matches(kscaled, kvec)
    if len(idx) != 1:
        raise RuntimeError(f"no unique BZ match for {kvec} ({len(idx)} found)")
    i = idx[0]
    return i, np.round(kvec - kscaled[i])


def get_momentum_transfer_map(cell, kpts, tol=1e-8):
    """kconserv_pair[q, ki] = kj such that kpts[kj] = kpts[ki] + kpts[q] (mod G).

    The set of momentum transfers equals the k-mesh itself for a
    Gamma-centered Monkhorst-Pack grid (the standard case here), so the
    transfer index q ranges over the same 0..nkpts-1 as the k-points.
    """
    kscaled = cell.get_scaled_kpts(kpts)
    kscaled = kscaled - kscaled[0]          # Gamma-centered reference
    nk = len(kpts)
    kconserv_pair = -np.ones((nk, nk), dtype=int)
    for q in range(nk):
        for ki in range(nk):
            match = kpoint_matches(kscaled, kscaled[ki] + kscaled[q], tol)
            if len(match) != 1:
                raise RuntimeError(
                    f"momentum transfer map: q={q}, ki={ki} matched {len(match)} "
                    f"k-points (expected 1) -- is the mesh Gamma-centered?")
            kconserv_pair[q, ki] = match[0]
    return kconserv_pair


def zero_transfer(dfints):
    """The index of the transfer that leaves every k-point where it is."""
    here = np.arange(dfints.nkpts)
    return int(np.flatnonzero((dfints.kconserv_pair == here).all(axis=1))[0])


def highest_occupied_l(cell, atom):
    """The largest angular momentum of the occupied shells of the neutral atom that the pseudopotential leaves."""
    electrons = elements.CONFIGURATION[cell.atom_charge(atom) + cell.atom_nelec_core(atom)]
    try:
        core = core_configuration(cell.atom_nelec_core(atom), cell.atom_pure_symbol(atom))
    except RuntimeError:                         # a core pyscf has no table for: every shell counts
        core = [0] * 4
    return max((l for l in range(4) if electrons[l] > core[l] * (4 * l + 2)), default=0)


def shell_momenta(cell, atom):
    """The angular momenta of the shells that `cell` has on an atom, whatever name its basis was given under."""
    return {int(cell.bas_angular(shell)) for shell in cell.atom_shell_ids(atom)}


def missing_fit_functions(cell, auxcell):
    """{atom symbol: angular momenta} that the fitting basis `auxcell` lacks for the orbital basis of `cell`.

    An atom needs those of the products of its highest orbital shell with its occupied ones, up to l_max + max(1, l_occ):
    p always counts as occupied, since the tails of the neighbours have p character on every atom. Of these the ones that
    products of its shells have, as in `pbc_rpa.even_tempered_fitting_basis`. Functions of still higher l, which belong to
    products of two empty shells, matter less and are not asked for; nor is the number of exponents."""
    missing = {}
    for atom in range(cell.natm):
        own = shell_momenta(cell, atom)
        top = max(own, default=0) + max(1, highest_occupied_l(cell, atom))
        lacks = {a + b for a in own for b in own if a + b <= top} - shell_momenta(auxcell, atom)
        if lacks:
            missing[cell.atom_symbol(atom)] = sorted(lacks)
    return missing


def warn_of_small_fit(mydf):
    """Raises the flag 'pbc_fit_lacks_functions' if the Gaussian fit `mydf` of a mean field has no function of an angular
    momentum that the products of its orbitals need (`missing_fit_functions`). pyscf's own rule stops at d for H to Be.
    Changes nothing in the fit. Silence is no statement on its error: too few exponents go unnoticed.

    Looked at once per fit, and warned then; a later call hands the entry to the `collecting` block it runs in.
    Integrals already made do not look again: their entry is in the record of the block that made them.
    It judges `mydf.auxbasis`: a cderi file made elsewhere with another basis is not opened to find out. Other density fits,
    and MDF, whose plane waves complete the Gaussians, are left alone."""
    if not isinstance(mydf, GDF) or isinstance(mydf, MDF):
        return
    cell, basis, text = getattr(mydf, '_lacks_functions', (None, None, None))
    known = cell is mydf.cell and basis == mydf.auxbasis
    if not known:
        auxcell = make_modrho_basis(mydf.cell, mydf.auxbasis, mydf.exp_to_discard) if mydf.auxcell is None else mydf.auxcell
        missing = missing_fit_functions(mydf.cell, auxcell)
        named = ', '.join(f"{' and '.join(lib.param.ANGULAR[l] for l in ls)} on {symbol}" for symbol, ls in sorted(missing.items()))
        text = (f"The Gaussian density fit of this mean field lacks functions: {named}. Empty levels, and singlets, can be off "
                "by tens of meV or more. A mean field with a larger fit, to be converged again:\n"
                "    from src.SingleReference.Periodic.pbc_rpa import even_tempered_fitting_basis\n"
                "    mf = mf.density_fit(auxbasis=even_tempered_fitting_basis(mf.cell))") if missing else None
        mydf._lacks_functions = mydf.cell, mydf.auxbasis, text
    if text is None:
        return
    if known:
        with collecting([]) as again:            # reaches the record of this caller, without a second warning
            again.append({'flag': 'pbc_fit_lacks_functions', 'message': text})
    else:
        flag('pbc_fit_lacks_functions', text, FitLacksFunctions, stacklevel=3)


def build_every_pair(mydf):
    """Build the cderi file of the GDF object `mydf` if it has none, or one with the pairs (k, k) alone: pyscf makes such a
    file for a functional without exact exchange (`_j_only`). Flags a fit that lacks functions (`warn_of_small_fit`)."""
    warn_of_small_fit(mydf)
    diagonal = getattr(mydf, '_j_only', False) and len(np.reshape(mydf.kpts, (-1, 3))) > 1
    if getattr(mydf, '_cderi', None) is None or diagonal:
        mydf._cderi = None
        mydf.build(j_only=False)


def gdf_pair_factors(mydf, kpts, pairs):
    """
    Yield (ki, kj, B^{ki,kj}) with B of shape (naux, nao, nao), complex: the
    GDF factors of every k-pair in `pairs`, exactly as `mydf.sr_loop` gives
    them, from one open cderi file. sr_loop opens and searches the file
    again for every pair; a rank reading thousands of pairs from a file of
    hundreds of GB on shared storage spends its time there, not reading.
    Pairs are best given grouped by transfer: the builder writes each
    transfer and its conjugate together. Three-dimensional cells only: a
    file with negative-metric blocks is refused.
    """
    nao = mydf.cell.nao_nr()
    with _load3c(mydf._cderi, mydf._dataname) as getitem:
        if mydf._dataname + '-' in getitem.__self__.feri:
            raise NotImplementedError('gdf_pair_factors: negative-metric GDF blocks '
                                      '(low-dimensional cell); three-dimensional only.')
        for ki, kj in pairs:
            kptij = np.asarray([kpts[ki], kpts[kj]])
            j3c = getitem(*kptij)
            data = np.asarray(j3c[0:j3c.shape[0]])
            # the post-processing of sr_loop(compact=False), on the whole block
            if is_zero(kptij):
                real = np.asarray(data.real)
                if is_zero(kptij[0] - kptij[1]) and real.shape[1] != nao ** 2:
                    real = lib.unpack_tril(real).reshape(-1, nao ** 2)
                imag = np.zeros_like(real)
            else:
                real = np.asarray(data.real, order='C')
                imag = np.asarray(data.imag, order='C')
                if is_zero(kptij[0] - kptij[1]) and real.shape[1] != nao ** 2:
                    real = lib.unpack_tril(real).reshape(-1, nao ** 2)
                    imag = lib.unpack_tril(imag, lib.ANTIHERMI).reshape(-1, nao ** 2)
            yield ki, kj, (real + 1j * imag).reshape(-1, nao, nao)


class PBCDFIntegrals:
    """k-point DF 3-center MO tensors L^q, container parallel to the molecular
    DFIntegrals (Base/pyscf/pyscf_interface.py).

    Attributes
    ----------
    L : list of ndarray
        L[q] has shape (nkpts, naux_q, nmo, nmo), complex. L[q][ki] is the
        3-center MO factor for the k-pair (ki, kj = kconserv_pair[q, ki]).
    kconserv_pair : ndarray (nkpts, nkpts), int
        kconserv_pair[q, ki] = kj with kpts[kj] = kpts[ki] + kpts[q].
    mo_energy : ndarray (nkpts, nmo)
    mo_occ : ndarray (nkpts, nmo)
    nocc : ndarray (nkpts,) int
        Occupied count per k-point.
    norb : ndarray (nkpts,) int
        Orbitals per k-point: nmo, or fewer where the mean field kept fewer than at
        another k-point. The places behind them have the level NaN and factors of zero.
    kpts : ndarray (nkpts, 3)
    nkpts, nmo : int
    """

    def __init__(self, L, kconserv_pair, mo_energy, mo_occ, kpts, cell=None, mf=None):
        self.L = L
        self.kconserv_pair = kconserv_pair
        self.mo_energy = np.asarray(mo_energy)
        self.mo_occ = np.asarray(mo_occ)
        self.kpts = np.asarray(kpts)
        self.nkpts = len(kpts)
        self.nmo = self.mo_energy.shape[1]
        self.nocc = (self.mo_occ > 1e-8).sum(axis=1).astype(int)
        none = np.isnan(self.mo_energy)
        self.norb = np.count_nonzero(~none, axis=1)
        if none.any() and (np.any(none != (np.arange(self.nmo) >= self.norb[:, None])) or np.any(self.mo_occ[none])
                           or any(np.any(L[0][k][:, none[k]]) for k in range(self.nkpts))):
            raise ValueError('a level that has an orbital is no number (NaN)')
        self.cell = cell
        self.mf = mf

    @classmethod
    def from_scf(cls, cell, mf, tol=1e-8, factors=None):
        """Build all L^q from a converged KRHF/KRKS mean field with GDF.

        Mirrors DFIntegrals.from_scf: pulls the DF object off mf, transforms
        the AO 3-center integrals to the MO basis per k-pair, and packs them
        by momentum transfer. `factors` is a source of the AO factors
        (`pbc_gdf_build`: FileGDF, or DistributedGDF to build them over the
        ranks without a cderi file); by default each pair is read with
        mf.with_df.sr_loop, from a file built again if it holds the pairs
        (k, k) alone (`build_every_pair`). Three-dimensional cells only: negative-metric
        blocks are refused, as in `gdf_pair_factors`.
        """
        mf = without_placeholders(mf)
        mydf = getattr(mf, 'with_df', None)
        if mydf is None:
            raise ValueError("mf has no with_df -- periodic path is DF-only "
                             "(density_fit() the KRHF/KRKS object).")
        kpts = np.asarray(mf.kpts)
        nkpts = len(kpts)
        mo_coeff = np.asarray(mf.mo_coeff)          # (nkpts, nao, nmo)
        mo_energy = np.asarray(mf.mo_energy)        # (nkpts, nmo)
        mo_occ = np.asarray(mf.mo_occ)              # (nkpts, nmo)
        nao = cell.nao_nr()
        nmo = mo_coeff.shape[-1]

        kconserv_pair = get_momentum_transfer_map(cell, kpts, tol=tol)
        if factors is not None:
            B = factors(kpts, kconserv_pair, np.arange(nkpts))
            L = [np.stack([cls._mo_transform(B[q][ki].reshape(-1, nao * nao),
                                             mo_coeff, ki, kconserv_pair[q, ki], nmo)
                           for ki in range(nkpts)]) for q in range(nkpts)]
            return cls(L, kconserv_pair, mo_energy, mo_occ, kpts, cell=cell, mf=mf)

        build_every_pair(mydf)
        L = []
        for q in range(nkpts):
            Lq = None
            for ki in range(nkpts):
                kj = kconserv_pair[q, ki]
                Lij = cls._build_Lij_mo(mydf, kpts, mo_coeff, ki, kj, nao, nmo)
                if Lq is None:
                    naux = Lij.shape[0]
                    Lq = np.empty((nkpts, naux, nmo, nmo), dtype=np.complex128)
                elif Lij.shape[0] != Lq.shape[1]:
                    raise RuntimeError(
                        f"naux mismatch within momentum transfer q={q}: "
                        f"ki={ki} gave naux={Lij.shape[0]}, expected {Lq.shape[1]}")
                Lq[ki] = Lij
            L.append(Lq)

        return cls(L, kconserv_pair, mo_energy, mo_occ, kpts, cell=cell, mf=mf)

    @staticmethod
    def _build_Lij_mo(mydf, kpts, mo_coeff, ki, kj, nao, nmo):
        """MO 3-center factor L^{ki,kj}_{L,ij}, shape (naux, nmo, nmo), complex.

        Same construction as krgw_ac.get_sigma_diag: read the AO short-range
        3-center integrals for the k-pair, then r_e2 MO-transform them. The
        negative part of the metric, which a truncated 2D kernel has, enters
        (pq|rs) = sum_L L L with a minus sign that L cannot carry: refused.
        """
        Lpq = []
        for LpqR, LpqI, sign in mydf.sr_loop([kpts[ki], kpts[kj]], compact=False):
            if sign < 0:
                raise NotImplementedError('PBCDFIntegrals.from_scf: negative-metric GDF blocks '
                                          '(low-dimensional cell); three-dimensional only.')
            Lpq.append(LpqR + LpqI * 1.0j)
        return PBCDFIntegrals._mo_transform(np.vstack(Lpq).reshape(-1, nao * nao),
                                            mo_coeff, ki, kj, nmo)

    @staticmethod
    def _mo_transform(Lpq, mo_coeff, ki, kj, nmo):
        """(naux, nao^2) AO factor of the pair (ki, kj) -> (naux, nmo, nmo) MO."""
        moij, ijslice = _conc_mos(mo_coeff[ki], mo_coeff[kj])[2:]
        Lij = _ao2mo.r_e2(Lpq, moij, ijslice, [], None)
        return Lij.reshape(-1, nmo, nmo)

    def Lblock(self, k1, k2):
        """Full MO 3-center factor L^{k1,k2}_{L,pq}, shape (naux, nmo, nmo).

        Works for any k-pair; picks the stored momentum-transfer slice
        (q = k2 - k1) automatically. Downstream A/B assembly slices this by
        occ/virt to get ov/oo/vv blocks at arbitrary momentum transfer.
        """
        q = self.pair_to_q(k1, k2)
        return self.L[q][k1]

    # ---- validation ----

    def reconstruct_eri(self, k1, k2, k3, k4):
        """DF chemist ERI (i_{k1} j_{k2} | k_{k3} l_{k4}) from the stored L^q.

        Materializes the nmo^4 tensor -- validation/plumbing only, exactly like
        DFIntegrals.reconstruct_g. Requires momentum conservation
        k1 - k2 + k3 - k4 = 0; picks the q-slices that realize the two pairs.
        """
        q12 = self.pair_to_q(k1, k2)
        q34 = self.pair_to_q(k3, k4)
        L12 = self.L[q12][k1]
        L34 = self.L[q34][k3]
        return np.einsum('Lij,Lkl->ijkl', L12, L34)

    def pair_to_q(self, ki, kj):
        """Transfer index q with kconserv_pair[q, ki] == kj."""
        matches = np.where(self.kconserv_pair[:, ki] == kj)[0]
        if len(matches) != 1:
            raise RuntimeError(f"no unique momentum transfer for pair ({ki},{kj})")
        return matches[0]

    def kpoint_minus_q(self, q, kp):
        """Index km with kpts[km] = kpts[kp] - kpts[q] (mod G), i.e.
        kconserv_pair[q, km] == kp: the transfers ARE k-points, so km is
        recovered by inverting kconserv_pair along its other axis."""
        matches = np.where(self.kconserv_pair[q] == kp)[0]
        if len(matches) != 1:
            raise RuntimeError(f"no unique k - q for kp={kp}, q={q}")
        return int(matches[0])
