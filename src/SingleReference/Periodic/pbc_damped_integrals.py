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

from src.Base.pyscf.kpoint_mean_field import without_placeholders
from src.SingleReference.Periodic.pbc_rpa import (EVEN_TEMPERED, coulomb_metric_inv_sqrt,
                                                  gspace_ri_factors, kernel_cell, make_auxcell)
from src.SingleReference.Periodic.pbc_integrals import (
    PBCDFIntegrals, get_momentum_transfer_map)


def build_dfintegrals_coulG(mf, coulG_fn=None, auxbasis=EVEN_TEMPERED, mesh=None,
                            check_support=True):
    """PBCDFIntegrals with 3-center MO factors built from an explicit Coulomb
    kernel coulG_fn(cell, q, Gv) -> v(q+G). Default: bare pyscf get_coulG.
    Pass a damped kernel (pbc_rpa_damping.make_coulG_damped) for AUTO damping.
    Beside the kernel of a slab the result has `zero_exchange`, a second set of factors
    for the electron-hole exchange at zero total momentum (`exchange_factors_at_zero`).
    The result keeps the kernel as `coulG_fn`: which constant the factors hold at
    zero transfer decides what goes into the levels of a BSE
    (pbc_bse_operator.mean_field_levels).

    auxbasis: the fitting basis, as `pbc_rpa.make_auxcell` takes it, by default made from the
    orbital basis. `fit` of the result says which one it was (`fit_record`)."""
    mf = without_placeholders(mf)
    kpts = np.asarray(mf.kpts)
    cell, coulG_fn = kernel_cell(mf.cell, kpts, coulG_fn, mesh, check_support)
    mo = np.asarray(mf.mo_coeff)
    aux = make_auxcell(cell, auxbasis)
    kconserv_pair = get_momentum_transfer_map(cell, kpts)

    dropped = []
    L = [np.ascontiguousarray(Lhalf.transpose(1, 0, 2, 3))
         for _, Lhalf in gspace_ri_factors(cell, aux, mo, kpts, coulG_fn,
                                           inv_sqrt=lambda J, iq: coulomb_metric_inv_sqrt(J, dropped=dropped))]
    dfints = PBCDFIntegrals(L, kconserv_pair, mf.mo_energy, mf.mo_occ, kpts,
                            cell=cell, mf=mf)
    dfints.coulG_fn = coulG_fn
    dfints.fit = fit_record(auxbasis, aux, dropped)
    dfints.zero_exchange = exchange_factors_at_zero(cell, aux, mo, kpts, coulG_fn)
    return dfints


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
