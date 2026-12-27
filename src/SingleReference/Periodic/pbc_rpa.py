"""
Self-contained periodic RI-RPA (direct RPA) correlation energy with k-point
sampling.

Owns the Coulomb kernel explicitly: the interaction enters ONLY through a
`coulG_fn(cell, q, Gv) -> v(q+G)` callback. Passing the bare `tools.get_coulG`
gives standard dRPA; passing a damped kernel (see pbc_rpa_damping) gives the
AUTO-damped RPA of Forster et al., JCTC 2025, 21, 9347, with no other change.

RI-V with the SAME kernel v in both the 2-center metric J and the 3-center B:
    B_{P,ia}(k)   = sum_G  chi_P(q+G)^*  v(q+G)  rho_ia^k(q+G)
    J_{PQ}(q)     = sum_G  chi_P(q+G)^*  v(q+G)  chi_Q(q+G)
    Lhalf         = J^{-1/2} B                          (Coulomb-metric fit)
    Pi(q,iw)      = (2/Nk) sum_k sum_ia Lhalf * [2 e_ia/(w^2+e_ia^2)] * Lhalf^*
    E_c           = (1/Nq) sum_q (1/2pi) int dw [ logdet(1-Pi) + Tr Pi ]

rho_ia^k(q+G) = < i_k | e^{-i(q+G).r} | a_{k+q} > are MO pair densities in G-space
(from ft_aopair on the AO pairs, then AO->MO). Damping is exact by construction
because v is diagonal in G; a damped kernel is just a different multiplier.

The G-sum is blocked for memory. Imaginary-frequency integration uses the repo
grids (src.Base.utils.grids.grids), not pyscf's.
"""

import numpy as np
from pyscf import lib
from pyscf.pbc import tools
from pyscf.pbc.df import ft_ao
from pyscf.df import addons

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (COUPLING_DEGENERACY_TOL, PBC_FITTING_RATIO,
                                         PBC_METRIC_EIG_FLOOR, PBC_OCCUPATION_THRESHOLD, PBC_RPA_NFREQ,
                                         PBC_RPA_WINDOW_ERROR)
from src.Base.pyscf.kpoint_mean_field import only_levels, without_placeholders
from src.Base.utils.grids.grids import (gap_scaled_w0, gauss_legendre_grid,
                                        minimax_frequency_grid, minimax_supported_sizes)
from src.Base.utils.grids.matsubara import beta_from_mf, thermal_e_min
from src.SingleReference.Periodic.pbc_occupations import (is_fermi_smearing, is_integer_occupation,
                                                          levels_of, levels_of_orbitals, split_transition_window,
                                                          transition_pairs, transition_window)
from src.SingleReference.Periodic.pbc_casida import build_chi0_aux
from src.SingleReference.Periodic.pbc_integrals import (bz_index,
                                                        get_momentum_transfer_map,
                                                        kpoint_matches)
from src.SingleReference.Periodic.pbc_rpa_damping import (assert_damping_fits,
                                                         require_inverse_kpts)
from src.SingleReference.Periodic.pbc_slab_limit import refuse_other_cell
from src.SingleReference.LinearResponse.space_time import dielectric_log_determinant

einsum = lib.einsum


class FrequencyGridTooNarrow(RuntimeWarning):
    """A frequency grid does not integrate the response of every transition."""


class FillingChangesWithK(RuntimeWarning):
    """A mean field without smearing fills another number of levels at other k-points."""


class ElectronCountDiffers(RuntimeWarning):
    """The occupations do not hold the electrons of the cell on its k-mesh."""


def fermi_beta_from_mf(mf):
    """`matsubara.beta_from_mf` for Fermi smearing, else None: the width of another
    smearing is no temperature and scales no grid."""
    return beta_from_mf(mf) if is_fermi_smearing(mf) else None


def check_reference_filling(mo_energy, mo_occ, cell=None, kpts=None, flags=None):
    """Is the filling of the mean field one that the RPA and G0W0 can start from?

    Warned about, with a named flag (`flags` gets the value):
      * 'electron_count_differs': the occupations sum to another number than the
        electrons of the mesh. A restricted mean field on a mesh with an odd number
        fills one less without smearing and one more with it. The bar is
        PBC_OCCUPATION_THRESHOLD: a wrong count is off by a whole electron, and some
        pyscf versions meet the count of a smeared metal only loosely.
      * 'filling_changes_with_k': levels of 0 and 2 whose number changes with k, a
        metal without smearing. Its energy depends on which levels the mean field
        filled. Where the Fermi level cuts a set of equivalent k-points that is an
        accident, and the energies do not show it: the exchange, with the Madelung
        constant of exxdiv='ewald' above all, lowers the levels it filled.

    Refused, since the response is not defined:
      * a filled and an empty level that are equal to COUPLING_DEGENERACY_TOL: the
        noise between them would be the smallest transition;
      * another number of filled levels at k than at -k, which the time reversal in
        the polarizability excludes.

    `cell` and `kpts` are needed for the electron count and for -k."""
    f = np.asarray(mo_occ, dtype=float)
    if cell is not None:
        held, electrons = float(f.sum()), cell.tot_electrons(len(f))
        if abs(held - electrons) > PBC_OCCUPATION_THRESHOLD:
            flag('electron_count_differs',
                 f'the occupations hold {held:.8g} electrons on the {len(f)} k-points and the '
                 f'cell has {electrons} there; the result is that of {held:.8g} electrons. '
                 f'Use a k-mesh with an even number of electrons.',
                 ElectronCountDiffers, stacklevel=3)
            if flags is not None:
                flags['electron_count_differs'] = held - electrons
    if not is_integer_occupation(f):
        return
    e, filled = np.asarray(mo_energy).real, f > 1.0
    scaled = None if cell is None else cell.get_scaled_kpts(np.asarray(kpts))

    def named(ks):
        return ', '.join(f'{k}' if scaled is None else f'{k} {scaled[k].round(4).tolist()}'
                         for k in ks)

    remedy = 'Use a mean field with Fermi smearing (pyscf.pbc.scf.addons.smearing_).'
    if filled.any() and (~filled & ~np.isnan(e)).any():
        top, bottom = e[filled].max(), only_levels(e[~filled]).min()
        if bottom - top <= COUPLING_DEGENERACY_TOL:
            full = np.flatnonzero((filled & (e >= bottom - COUPLING_DEGENERACY_TOL)).any(axis=1))
            empty = np.flatnonzero((~filled & (e <= top + COUPLING_DEGENERACY_TOL)).any(axis=1))
            raise ValueError(
                f'the lowest empty level lies {bottom - top:.1e} Ha above the highest filled '
                f'one, which counts as equal: filled at k-point(s) {named(full)}, empty at '
                f'k-point(s) {named(empty)}. {remedy}')
    counts = filled.sum(axis=1)
    for k in range(len(counts) if scaled is not None else 0):
        for other in kpoint_matches(scaled, -scaled[k]):
            if counts[other] != counts[k]:
                raise ValueError(
                    f'{counts[k]} levels are filled at k-point {named([k])} and {counts[other]} '
                    f'at its inverse {named([other])}. {remedy}')
    if counts.min() < counts.max():
        flag('filling_changes_with_k',
             f'a mean field without smearing fills {counts.min()} to {counts.max()} levels, '
             f'depending on the k-point: the result depends on which levels it filled. '
             f'{remedy}',
             FillingChangesWithK, stacklevel=3)
        if flags is not None:
            flags['filling_changes_with_k'] = counts.tolist()


def warn_if_grid_misses_window(freqs, weights, e_min, e_max, flags=None):
    """Warn when the grid does not integrate the response of the transitions between
    e_min and e_max, whatever it is scaled by, judged by the integral of the
    second-order energy of one of them,

        int_0^inf dw 4 e^2 / (w^2 + e^2)^2 = pi / e ,

    at both ends and between them. For a grid scaled by e_min the error is a function
    of e_max/e_min and the number of points: with a small e_min it ends below e_max.
    One scaled by a temperature above e_min starts too high. Named flag
    'frequency_grid_too_narrow'; flags[...] gets the largest relative error."""
    e = np.geomspace(e_min, e_max, 33)
    freqs, weights = np.asarray(freqs), np.asarray(weights)
    integral = weights @ (4.0 * e ** 2 / (freqs[:, None] ** 2 + e ** 2) ** 2)
    error = np.abs(integral * e / np.pi - 1.0)
    if error.max() <= PBC_RPA_WINDOW_ERROR:
        return
    flag('frequency_grid_too_narrow',
         f'the {len(freqs)} frequencies get the response of a transition of '
         f'{e[error.argmax()]:.2e} Ha wrong by {error.max():.0%} (the transitions run from '
         f'{e_min:.2e} to {e_max:.2e} Ha): what is integrated on them is not reliable. Use more '
         f'frequencies until it stays, or for a metal a mean field with Fermi smearing, '
         f'whose temperature then scales the grid.',
         FrequencyGridTooNarrow, stacklevel=3)
    if flags is not None:
        flags['frequency_grid_too_narrow'] = float(error.max())


def build_freq_grid(mo_energy, nocc, nw, grid='gauss_legendre', beta=None,
                    mo_occ=None, flags=None):
    """Imaginary-frequency points/weights from the repo grids.

    grid='gauss_legendre' (default, gap-scaled w0) or 'minimax' (GreenX table;
    nw must be in minimax_supported_sizes()).

    The scale is the smallest transition energy. With `mo_occ` it comes from the
    transitions between levels of different occupation (`transition_window`),
    which for a gap is LUMO minus HOMO and holds for a metal as well. Without
    it `nocc` levels count as occupied at every k-point (`split_transition_window`),
    which in a metal measures a gap across an artificial boundary: negative, and
    refused by the grid, or positive and fictitious, without a message.

    In a metal the smallest transition goes to zero as the k-mesh is refined. At
    a temperature the scale is the first Matsubara frequency: with `beta` (inverse
    Hartree) e_min is floored at pi/beta (`matsubara.thermal_e_min`), which leaves
    the grid of a system with a larger gap as it is. beta=0 asks for no floor.

    A grid too narrow for the transitions warns (`warn_if_grid_misses_window`, which
    takes `flags`). The window starts at the smallest transition for occupations of
    0 and 2, where it has its full weight, and at the floor for partly filled
    levels, whose weight vanishes with the energy below the temperature.
    """
    if mo_occ is not None:
        e_min, e_max = transition_window(mo_energy, mo_occ)
    else:
        e_min, e_max = split_transition_window(mo_energy, nocc)
    smallest = e_min
    if beta is not None and beta > 0:
        e_min = thermal_e_min(beta, e_min)
    if grid == 'minimax':
        if nw not in minimax_supported_sizes():
            raise ValueError(f"nw={nw} not in minimax sizes {minimax_supported_sizes()}")
        freqs, weights = minimax_frequency_grid(nw, e_min, e_max)
    elif grid == 'gauss_legendre':
        freqs, weights = gauss_legendre_grid(nw, w0=gap_scaled_w0(gap=e_min))
    else:
        raise ValueError(f"unknown grid '{grid}'")
    if mo_occ is not None and not is_integer_occupation(mo_occ):
        smallest = e_min
    warn_if_grid_misses_window(freqs, weights, smallest, e_max, flags)
    return freqs, weights


#: the default fitting basis of the periodic density fit in reciprocal space, by name
EVEN_TEMPERED = 'even-tempered'


def even_tempered_fitting_basis(cell):
    """{atom symbol: shells}, a fitting basis made from the orbital basis of `cell`.

    The products of two shells la and lb of one atom have the angular momenta up to la + lb,
    and Gaussian exponents that are sums of theirs. For every l up to twice the largest one of
    the orbital basis the fit takes exponents a, a r, a r^2, ... with r = PBC_FITTING_RATIO,
    from twice the smallest geometric mean of the exponents of two shells with la + lb = l to
    about twice the largest.

    This is the rule of `pyscf.df.addons.aug_etb` without its limit on l, which counts no d shell
    for H to Be and no f shell up to Ca. A Li basis with a d shell needs the f and g functions:
    without them singlets of LiF (gth-dzvp, 2x2x2) come out up to 97 meV too low."""
    out = {}
    for symbol, shells in cell._basis.items():
        low, high = {}, {}
        for l, *rows in shells:
            exponents = [row[0] for row in rows if not np.isscalar(row) and np.abs(row[1:]).max() > 1e-3]
            low[l], high[l] = min([low.get(l, np.inf)] + exponents), max([high.get(l, 0.0)] + exponents)
        out[symbol] = []
        for l in range(2 * max(low) + 1):
            pairs = [(a, l - a) for a in low if l - a in low]
            if pairs:
                start = min(2.0 * np.sqrt(low[a] * low[b]) for a, b in pairs)
                end = max(2.0 * np.sqrt(high[a] * high[b]) for a, b in pairs)
                count = int(np.ceil(np.log((start + end) / start) / np.log(PBC_FITTING_RATIO)))
                out[symbol] += [[l, [start * PBC_FITTING_RATIO ** m, 1.0]] for m in range(count)]
    return out


def make_auxcell(cell, auxbasis=EVEN_TEMPERED):
    """The fitting basis `auxbasis` as a Cell. The default is made from the orbital basis
    (`even_tempered_fitting_basis`); any other value is for `pyscf.df.addons.make_auxmol`: a
    name, such as 'weigend', or shells for each atom symbol."""
    from pyscf.pbc import gto as pgto
    if isinstance(auxbasis, str) and auxbasis == EVEN_TEMPERED:
        auxbasis = even_tempered_fitting_basis(cell)
    auxcell = addons.make_auxmol(cell, auxbasis=auxbasis)
    aux = pgto.Cell()
    aux.a = cell.lattice_vectors()
    aux.atom = cell._atom
    aux.basis = auxcell.basis
    aux.unit = 'Bohr'
    aux.dimension = cell.dimension
    aux.low_dim_ft_type = cell.low_dim_ft_type
    aux.precision = cell.precision
    aux.mesh = cell.mesh
    aux.verbose = 0
    aux.build()
    return aux


def coulomb_metric_inv_sqrt(J, tol=PBC_METRIC_EIG_FLOOR, dropped=None):
    """J^{-1/2} for the RI-V Coulomb-metric fit, refusing an indefinite metric.

    J_{PQ}(q) = sum_G chi_P(q+G)^* v(q+G) chi_Q(q+G) is positive SEMIdefinite
    only while the kernel v(q+G) is non-negative for every G, so its only
    admissible small eigenvalues are the linear dependencies of the auxiliary
    basis, which `tol` drops. A genuinely NEGATIVE eigenvalue is a different
    animal: pyscf's get_coulG returns v(G=0) = -pi L_z^2 / 2 for
    cell.dimension == 2 (Sundararaman-Arias) and a negative G=0 value for
    cell.dimension == 1 as well, which tilts J indefinite -- and the offending
    direction is among the LARGEST in magnitude, not the smallest, so
    filtering it away as null space would silently delete the long-wavelength
    channel of the fit. Raise instead.

    A combination of fitting functions whose eigenvalue is below tol times the largest is a
    linear dependency and left out. dropped: a list that gets the number of them.
    """
    e, U = np.linalg.eigh(J)
    emax = e.max()
    if emax <= 0:
        raise ValueError(f"Coulomb metric J has no positive eigenvalue "
                         f"(max {emax:.6g}); the kernel v(q+G) cannot be a "
                         f"valid RI-V metric.")
    if (e < -tol * emax).any():
        raise ValueError(
            f"Coulomb metric J is not positive definite: {(e < -tol * emax).sum()} "
            f"negative eigenvalue(s), min {e.min():.6g} vs max {emax:.6g}. The RI-V "
            f"fit needs v(q+G) >= 0 for all G; pyscf's get_coulG puts a NEGATIVE "
            f"value at G=0 for cell.dimension < 3. Set "
            f"cell.low_dim_ft_type='inf_vacuum' (truncated, non-negative kernel), "
            f"pass that of a slab (pbc_slab_limit.make_coulG_slab) or a damped "
            f"coulG_fn (pbc_rpa_damping.make_coulG_damped, whose "
            f"v(0) = 4 pi int r theta(r) dr > 0), or supply your own non-negative "
            f"kernel.")
    keep = e > tol * emax
    if dropped is not None:
        dropped.append(int((~keep).sum()))
    return (U[:, keep] * (e[keep] ** -0.5)) @ U[:, keep].conj().T


def kernel_cell(cell, kpts, coulG_fn=None, mesh=None, check_support=True):
    """(cell, coulG_fn) for a G-space RI build: the cell on `mesh` (a copy if
    one is given), the kernel (bare pyscf get_coulG by default), and the
    check that a damped kernel's support fits the cell at this k-mesh.

    A damped kernel's real-space support must still fit the cell along every
    unsampled direction at THIS k-mesh -- r0 grows with the grid while the
    vacuum does not, so a slab that was fine on a coarse mesh can silently
    stop being fine on a finer one. No-op for any non-damped kernel. That of a slab has to
    be made for this cell and k-mesh (`pbc_slab_limit.refuse_other_cell`).
    """
    refuse_other_cell(coulG_fn, cell, kpts)
    if mesh is not None:
        cell = cell.copy()
        cell.mesh = mesh
        cell.build(False, False)
    if coulG_fn is None:
        coulG_fn = lambda c, q, Gv: tools.get_coulG(c, k=q, mesh=c.mesh, Gv=Gv)
    if check_support:
        assert_damping_fits(cell, kpts, coulG_fn)
    return cell, coulG_fn


def gspace_ri_factors(cell, aux, mo_coeff, kpts, coulG_fn, bra=slice(None),
                      ket=slice(None), blk=None, extra=None, inv_sqrt=None):
    """Yield (q, Lhalf) per momentum transfer, the RI-V factor of the pairs
    (bra @ k, ket @ k+q) in the Coulomb metric of the kernel v:

        B_{P,pr}(k) = sum_G chi_P(q+G)^* v(q+G) <p_k|e^{-i(q+G)r}|r_{k+q}>
        J_{PQ}(q)   = sum_G chi_P(q+G)^* v(q+G) chi_Q(q+G)
        Lhalf       = J^{-1/2} B,   shape (naux, nkpts, nbra, nket).

    bra / ket select the orbitals (slices of mo_coeff's last axis); blk the
    G block size (None: all G at once). extra(auxG, rho, qtrue) -> (dJ, dB)
    adds a further kernel to J and to B[:, k] for each block (the slab
    reaction field, which needs all G at once); inv_sqrt(J, q) replaces
    `coulomb_metric_inv_sqrt` (to explain a refusal).
    """
    nkpts = len(kpts)
    naux = aux.nao_nr()
    nao, nmo = mo_coeff.shape[1:]           # fewer orbitals than functions in a nearly dependent basis
    kscaled = cell.get_scaled_kpts(kpts)
    kscaled -= kscaled[0]
    b = cell.reciprocal_vectors()
    Gv, _, kws = cell.get_Gv_weights(cell.mesh)          # kws = grid weight
    kws = np.asarray(kws)
    nG = len(Gv)
    blk = nG if blk is None else blk
    nb = len(range(nmo)[bra])
    nk = len(range(nmo)[ket])

    for iq in range(nkpts):
        J = np.zeros((naux, naux), dtype=np.complex128)
        B = np.zeros((naux, nkpts, nb, nk), dtype=np.complex128)
        for ki in range(nkpts):
            kj, G0 = bz_index(kscaled, kscaled[ki] + kscaled[iq])
            qtrue = (kscaled[kj] + G0 - kscaled[ki]).dot(b)     # = qscaled . b
            ci = mo_coeff[ki][:, bra].conj()
            cj = mo_coeff[kj][:, ket]
            for p0 in range(0, nG, blk):
                p1 = min(p0 + blk, nG)
                Gblk = Gv[p0:p1]
                kw_blk = kws if kws.ndim == 0 else kws[p0:p1]
                vG = coulG_fn(cell, qtrue, Gblk) * kw_blk       # v(q+G) x weight
                auxG = ft_ao.ft_ao(aux, Gblk, kpt=qtrue)         # chi_P(q+G)
                pqG = ft_ao.ft_aopair(cell, Gblk, aosym='s1',
                                      kpti_kptj=(kpts[ki], kpts[kj]), q=qtrue)
                pqG = pqG.reshape(p1 - p0, nao, nao)
                rho = einsum('gpq,pi,qa->gia', pqG, ci, cj)
                w_auxG = auxG.conj() * vG[:, None]               # chi_P^* v
                J += einsum('gP,gQ->PQ', w_auxG, auxG)
                B[:, ki] += einsum('gP,gia->Pia', w_auxG, rho)
                if extra is not None:
                    dJ, dB = extra(auxG, rho, qtrue)
                    J += dJ
                    B[:, ki] += dB
        # J(q) depends only on q: each of the nkpts ki-terms adds the identical
        # J(q) (aux/Coulomb are invariant under q -> q+G0), so undo the overcount.
        J /= nkpts
        Jm12 = coulomb_metric_inv_sqrt(J) if inv_sqrt is None else inv_sqrt(J, iq)
        yield iq, einsum('PQ,Qkia->Pkia', Jm12, B)


def build_Pi_all(cell, aux, mo_coeff, mo_energy, mo_occ, kpts, coulG_fn,
                 freqs, blk=40000):
    """Return a list over q-points of Pi(q, iw), each of shape (nw, naux, naux).

    I - Pi(q, iw) is the RI-V RPA dielectric matrix in the Coulomb-metric
    auxiliary basis (spin factor and 1/nkpts BZ average folded in):

        Pi = (2/nkpts) sum_k sum_{m@k, a@k+q} (f_m - f_a) e/(w^2 + e^2) L L^* ,
        e = e_m - e_a ,

    over the ordered pairs f_m > f_a of `pbc_occupations.transition_pairs`, as
    `pbc_casida.build_chi0_aux` sums them: any occupation, partly filled levels
    and counts that change with k included.
    """
    mo_energy, mo_occ = levels_of_orbitals(mo_coeff, mo_energy, mo_occ)
    nkpts = len(kpts)
    naux = aux.nao_nr()
    kconserv = get_momentum_transfer_map(cell, kpts)
    nw = len(freqs)
    pairs = [[transition_pairs(mo_energy, mo_occ, ki, kconserv[iq, ki])
              for ki in range(nkpts)] for iq in range(nkpts)]
    # the factors are built for the levels that occur in a pair
    bra = slice(0, 1 + max(m.max(initial=0) for row in pairs for m, *_ in row))
    ket = slice(min(a.min(initial=mo_coeff.shape[-1] - 1) for row in pairs
                    for _, a, *_ in row), None)

    Pi_out = []
    for iq, Lhalf in gspace_ri_factors(cell, aux, mo_coeff, kpts, coulG_fn,
                                       bra=bra, ket=ket, blk=blk):
        Pi_q = np.zeros((nw, naux, naux), dtype=np.complex128)
        for ki in range(nkpts):
            m, a, weight, gap = pairs[iq][ki]
            L = Lhalf[:, ki, m, a - ket.start]
            for w in range(nw):
                chi = -weight * gap / (freqs[w] ** 2 + gap ** 2)
                Pi_q[w] += (2.0 / nkpts) * (L * chi) @ L.conj().T
        Pi_out.append(Pi_q)
    return Pi_out


def ri_rpa_ecorr_from_dfints(dfints, nw=PBC_RPA_NFREQ, grid='gauss_legendre',
                             mo_energy=None, verbose=False, return_per_q=False,
                             beta=None, mo_occ=None, flags=None):
    """Direct-RPA correlation energy from a prebuilt integrals object, with the
    momentum-transfer sum taken over WHATEVER transfer grid that object carries.

    Same quantity and same formula as ri_rpa_ecorr -- the difference is only that
    the q-sum is a weighted sum over dfints' transfers rather than a hardcoded
    uniform average over the regular mesh:

        E_c = sum_Q w_Q (1/2pi) int dw [ logdet(1 - Pi(Q,iw)) + Tr Pi(Q,iw) ]

    w_Q = 1/nkpts, so this reduces EXACTLY to ri_rpa_ecorr. The weighted form
    is kept because the q->0 integrable Coulomb divergence is what makes RPA
    E_c converge slowly to the thermodynamic limit, and the treatment of that
    limit lives in the KERNEL (pbc_rpa_damping, pbc_slab_limit) rather than in a
    special q-grid -- see pbc_smallq for the head analysis.

    Pi comes from pbc_casida.build_chi0_aux, occupation-weighted, so a metal
    and a gap take the same path. On a gap it is validated against pyscf's
    krgw_ac.get_rho_response and carries the same (4/nkpts) normalization as
    build_Pi_all.

    beta: the inverse temperature that scales the frequency grid; by default
    that of the mean field of `dfints` if it is Fermi smeared, and 0 asks for the
    unfloored grid (`build_freq_grid`). For a smeared metal the integral over
    frequency lacks the static Fermi-surface term, as every frequency route does
    (`pbc_isdf_rpa`).

    flags: a dict that receives the numerical flags (`dielectric_log_determinant`:
    'nonpositive_det', the (Q, w) whose det(1 - Pi) was not positive;
    `warn_if_grid_misses_window`: 'frequency_grid_too_narrow';
    `check_reference_filling`: 'filling_changes_with_k', 'electron_count_differs').
    """
    mo_energy, mo_occ = levels_of(dfints, mo_energy, mo_occ)

    if dfints.cell is not None:
        require_inverse_kpts(dfints.cell, dfints.kpts)
    nq = dfints.nkpts
    qw = np.full(nq, 1.0 / nq)

    if beta is None:
        beta = fermi_beta_from_mf(dfints.mf)
    check_reference_filling(mo_energy, mo_occ, dfints.cell, dfints.kpts, flags)
    freqs, wts = build_freq_grid(list(mo_energy.real), None, nw, grid=grid,
                                 beta=beta, mo_occ=mo_occ, flags=flags)

    # The response is occupation-weighted, not just the grid it is sampled on.
    # An integer-occupation Pi on a metal jumps DISCONTINUOUSLY with volume,
    # because the integer nocc changes in steps: measured on BCC Li at 2x2x2,
    # nocc at one k-point goes 3 -> 6 between a = 3.50 and 3.60 A, the
    # transition space 509 -> 536, and E_c jumps by 0.011 Ha in the middle of
    # an equation of state. The occupation-weighted chi0 is continuous there
    # because the weights go to zero smoothly.
    per_q = np.zeros(nq)
    for Q in range(nq):
        kconserv = dfints.kconserv_pair[Q]
        ec_q = 0.0
        for w in range(nw):
            Pi = build_chi0_aux(dfints, kconserv, freqs[w],
                                mo_energy=mo_energy, mo_occ=mo_occ,
                                imaginary=True)
            naux = Pi.shape[0]
            logdet = dielectric_log_determinant(np.eye(naux) - Pi, (int(Q), int(w)), flags)
            ec_q += wts[w] / (2 * np.pi) * (logdet + np.trace(Pi).real)
        per_q[Q] = ec_q.real
        if verbose:
            print(f"  Q={Q:3d}  w={qw[Q]:.6f}  Ec(Q) = {per_q[Q]: .10f}")
    e_corr = float(np.dot(qw, per_q))
    if return_per_q:
        return e_corr, per_q          # per_q is UNWEIGHTED Ec(Q)
    return e_corr


def ri_rpa_ecorr(mf, auxbasis=EVEN_TEMPERED, nw=PBC_RPA_NFREQ, coulG_fn=None, mesh=None,
                 grid='gauss_legendre', verbose=False, check_support=True,
                 beta=None, flags=None):
    """Direct-RPA correlation energy per unit cell for a KRHF/KRKS mean field.

    auxbasis: the fitting basis, as `make_auxcell` takes it, by default 'even-tempered', made
    from the orbital basis (`even_tempered_fitting_basis`). A fit misses part of the
    products and gives an energy that is too high. verbose prints the basis and the number of
    its functions, and the energy of each transfer.
    coulG_fn(cell, q, Gv) -> v(q+G): the (raw, unweighted) Coulomb kernel.
    Default is the bare pyscf get_coulG; pass a damped kernel for AUTO damping.
    Occupations are those of the mean field, smeared and metallic ones included;
    beta as in `ri_rpa_ecorr_from_dfints`. The transitions of a metal without
    smearing come and go as the crystal is deformed, and its energy jumps with them:
    `check_reference_filling` warns.
    flags: a dict that receives the numerical flags, as in
    `ri_rpa_ecorr_from_dfints`.
    """
    mf = without_placeholders(mf)
    kpts = mf.kpts
    require_inverse_kpts(mf.cell, kpts)
    cell, coulG_fn = kernel_cell(mf.cell, kpts, coulG_fn, mesh, check_support)
    nkpts = len(kpts)
    mo_coeff = np.asarray(mf.mo_coeff)
    mo_energy = mf.mo_energy
    aux = make_auxcell(cell, auxbasis)
    if verbose:
        print(f"  fitting basis: {auxbasis if isinstance(auxbasis, str) else 'shells of the caller'}, {aux.nao_nr()} functions")
    if beta is None:
        beta = fermi_beta_from_mf(mf)
    mo_occ = np.asarray(mf.mo_occ)
    check_reference_filling(mo_energy, mo_occ, cell, kpts, flags)
    freqs, wts = build_freq_grid(mo_energy, None, nw, grid=grid, beta=beta,
                                 mo_occ=mo_occ, flags=flags)

    Pi_all = build_Pi_all(cell, aux, mo_coeff, mo_energy, mo_occ, kpts,
                          coulG_fn, freqs)
    naux = aux.nao_nr()
    e_corr = 0.0
    for iq in range(nkpts):
        ec_q = 0.0
        for w in range(nw):
            Pi = Pi_all[iq][w]
            logdet = dielectric_log_determinant(np.eye(naux) - Pi, (int(iq), int(w)), flags)
            ec_q += wts[w] / (2 * np.pi) * (logdet + np.trace(Pi).real)
        if verbose:
            print(f"  q={iq:3d}  Ec(q) = {ec_q.real: .10f}")
        e_corr += ec_q.real
    return e_corr / nkpts
