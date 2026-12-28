"""Build a PBCDFIntegrals with an explicit (optionally damped) Coulomb kernel,
so the entire periodic pipeline (Pi0, W^q, chi_a, chi_b, plain + vertex
self-energy, hence GWGammaInf/PSD1) inherits the kernel choice with no other
change.

The kernel enters ONLY through coulG_fn(cell, q, Gv) -> v(q+G) (bare pyscf
get_coulG by default). Passing the AUTO Fermi-Dirac damped kernel from
pbc_rpa_damping.make_coulG_damped gives the Coulomb-damped scheme of Forster
et al., JCTC 2025, 21, 9347 (Option A: the damping modifies the DF metric
itself, not just the q=0 self-energy term).

L^q_{p,r}(ki) = [J(q)^{-1/2} B(q)]_{p,r}(ki), FULL MO pairs (the response, W,
the amplitudes and the self-energy need oo/ov/vv, not just ov), with
    B_{P,pr}(ki) = sum_G chi_P(q+G)^* v(q+G) <p_ki|e^{-i(q+G)r}|r_{ki+q}>,
    J_{PQ}(q)    = sum_G chi_P(q+G)^* v(q+G) chi_Q(q+G).
Same factorization convention as PBCDFIntegrals.from_scf
((ij|kl)=einsum('Pij,Pkl',L,L), no conjugation) -- verified by ERI
reconstruction vs pyscf ao2mo and, more stringently, by the bare-kernel RPA
correlation energy matching pbc_rpa.ri_rpa_ecorr to ~1e-14
(tests/test_pbc_rpa_damping.py). The G-space RI-V build is
pbc_rpa.gspace_ri_factors.
"""
import numpy as np
from pyscf.pbc.df import ft_ao

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import PBC_FIT_MEMORY_GB, PBC_FIT_WAVES
from src.Base.pyscf.kpoint_mean_field import without_placeholders
from src.SingleReference.Periodic.pbc_rpa import (EVEN_TEMPERED, coulomb_metric_inv_sqrt,
                                                  gspace_ri_factors, kernel_cell, make_auxcell)
from src.SingleReference.Periodic.pbc_integrals import (
    PBCDFIntegrals, get_momentum_transfer_map)


class FitNeedsManyWaves(RuntimeWarning):
    """Density-fitted integrals on a plane-wave mesh that takes hours or tens of GB; the message says how much, and how to take a smaller one."""


def flag_cost(cell, aux, nkpts, reaction_field=False):
    """Says before the work what the integrals between all pairs of `nkpts` k-points cost, where that is much. pyscf makes the mesh of a cell for the
    steepest function of its basis, a core function where the pseudopotential leaves one, and for a slab by default over the vacuum too.

    The memory is that of the arrays which `pbc_rpa.gspace_ri_factors` holds at once. Each has a row for every plane wave, and a column for every
    fitting function (F) or for every product of two orbitals (P). For the first pair of k-points the most is one of

        3 F + 2 P    where the fitting functions are multiplied with the kernel,
        2 F + 3 P    where both are contracted, for which einsum copies the products into the order of a matrix,
        3 F + 3 P    in the reaction field of `pbc_solvent_screening` (reaction_field=True), which copies both.

    The later pairs begin while arrays of the pair before are still held: 4 F + 2 P at the kernel, and 2 F + 4 P where the products go from atomic
    to crystal orbitals. One of these two is then the most, with a reaction field as without."""
    waves, fitting, products = int(np.prod(cell.mesh)), aux.nao_nr(), cell.nao_nr() ** 2
    if nkpts > 1:
        columns = max(4 * fitting + 2 * products, 2 * fitting + 4 * products)
    elif reaction_field:
        columns = 3 * fitting + 3 * products
    else:
        columns = max(3 * fitting + 2 * products, 2 * fitting + 3 * products)
    gb = 16e-9 * waves * columns
    long = waves * nkpts ** 2 > PBC_FIT_WAVES
    if not long and gb <= PBC_FIT_MEMORY_GB:
        return
    flag('pbc_fit_cost', f'the density-fitted integrals take the Fourier transforms of all orbital products and fitting functions on '
         f'{waves:.2g} plane waves, a mesh of {"x".join(str(n) for n in cell.mesh)}, for {nkpts ** 2} pairs of k-points, and about {gb:.1f} GB beside the integrals. '
         + ('This can take hours. ' if long else '') + 'A smaller mesh goes into mesh= of the function that makes the integrals, or into cell.mesh '
         'before one that calls it; compare two meshes.', FitNeedsManyWaves, stacklevel=3)


def build_dfintegrals_coulG(mf, coulG_fn=None, auxbasis=EVEN_TEMPERED, mesh=None,
                            check_support=True):
    """PBCDFIntegrals with 3-center MO factors built from an explicit Coulomb
    kernel coulG_fn(cell, q, Gv) -> v(q+G). Default: bare pyscf get_coulG.
    Pass a damped kernel (pbc_rpa_damping.make_coulG_damped) for AUTO damping.
    Beside the kernel of a slab the result has `zero_exchange`, a second set of factors
    for the electron-hole exchange at zero total momentum (`exchange_factors_at_zero`).
    `waves_along_normal` of the result, for the same kernel alone, is that of the function below.
    The result keeps the kernel as `coulG_fn`: which constant the factors hold at
    zero transfer decides what goes into the levels of a BSE
    (pbc_bse_operator.mean_field_levels).

    auxbasis: the fitting basis, as `pbc_rpa.make_auxcell` takes it, by default made from the
    orbital basis. `fit` of the result says which one it was (`fit_record`).

    mesh: the plane waves, by default those of the cell. The flag 'pbc_fit_cost' says where they are so many that the
    integrals take hours or tens of GB (`flag_cost`)."""
    mf = without_placeholders(mf)
    kpts = np.asarray(mf.kpts)
    cell, coulG_fn = kernel_cell(mf.cell, kpts, coulG_fn, mesh, check_support)
    mo = np.asarray(mf.mo_coeff)
    aux = make_auxcell(cell, auxbasis)
    flag_cost(cell, aux, len(kpts))
    kconserv_pair = get_momentum_transfer_map(cell, kpts)

    dropped, roots = [], []

    def inv_sqrt(J, iq):
        root = coulomb_metric_inv_sqrt(J, dropped=dropped)
        if iq == 0:
            roots.append(root)
        return root

    L = [np.ascontiguousarray(Lhalf.transpose(1, 0, 2, 3))
         for _, Lhalf in gspace_ri_factors(cell, aux, mo, kpts, coulG_fn, inv_sqrt=inv_sqrt)]
    dfints = PBCDFIntegrals(L, kconserv_pair, mf.mo_energy, mf.mo_occ, kpts,
                            cell=cell, mf=mf)
    dfints.coulG_fn = coulG_fn
    dfints.fit = fit_record(auxbasis, aux, dropped)
    dfints.zero_exchange = exchange_factors_at_zero(cell, aux, mo, kpts, coulG_fn)
    if getattr(coulG_fn, 'slab_constant', None) is not None:
        dfints.waves_along_normal = waves_along_normal(cell, aux, roots[0])
    return dfints


def waves_along_normal(cell, aux, root):
    """(gz, B) at zero transfer: the plane waves G_z with G_par = 0, and B[P, i] = int f_P(r) e^{-i gz_i z} dr / sqrt(cell volume) of the functions
    f = J^{-1/2} chi, root = J^{-1/2}, between which the interaction is one. That of `pbc_isdf` is the same for interpolation points."""
    Gv = cell.get_Gv(cell.mesh)
    Gv = Gv[np.linalg.norm(Gv[:, :2], axis=1) < 1e-8]
    return Gv[:, 2], root.conj() @ ft_ao.ft_ao(aux, Gv).T / np.sqrt(cell.vol)


def fit_record(auxbasis, aux, dropped):
    """What the integrals say of their fit: 'auxbasis', the basis asked for, 'functions', their number in the
    cell, and 'dropped', how many combinations of them the metric leaves out at each momentum transfer as
    linear dependencies (`pbc_rpa.coulomb_metric_inv_sqrt`). Some are usual in a crystal and no
    sign of an error."""
    return {'auxbasis': auxbasis, 'functions': int(aux.nao_nr()), 'dropped': list(dropped)}


def exchange_factors_at_zero(cell, aux, mo, kpts, coulG_fn, **kw):
    """(nkpts, naux, nmo, nmo), the factors L^{k,k} with the limit of the kernel at zero
    momentum, `make_coulG_slab(...).exchange`, in the place of what a sum over the
    k-mesh wants there; None for a kernel that does not tell the two apart. kw: `extra` and
    `inv_sqrt` of `gspace_ri_factors`, whose first transfer is zero."""
    limit = getattr(coulG_fn, 'exchange', None)
    if limit is None:
        return None
    _, L = next(gspace_ri_factors(cell, aux, mo, kpts, limit, **kw))
    return np.ascontiguousarray(L.transpose(1, 0, 2, 3))
