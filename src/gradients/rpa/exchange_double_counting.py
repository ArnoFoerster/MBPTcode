"""The dRPA ground state's exchange correction on a Kohn-Sham reference,
E_x^exact - E_xc of the reference density, differentiated: its skeleton with
the coefficients held fixed (`exx_double_counting_skeleton`) and its
orbital-rotation gradient (`exx_double_counting_Y`, which joins the
Lagrangian before the multiplier solve). Both vanish on Hartree-Fock.
`double_counting_force` is the skeleton for a force that stands on another
mean field's than its own: the exchange and the xc grid alone.

Added to the mean field's own force, the skeleton's Kohn-Sham member cancels
it, and the sum is the Hartree-Fock skeleton on the Kohn-Sham orbitals
(`reference_skeleton_force`): one pass where the sum takes three.
"""
import numpy as np
from pyscf import scf as pyscf_scf

from src.Base.factorization.distributed_df import share_distributed
from src.Base.factorization.isdf_jk import interpolated_exchange
from src.Base.pyscf.dispersion import refuse_dispersion_under_rpa
from src.SingleReference.common.mean_field_operators import mean_field_static_operator
from src.Base.pyscf.pyscf_interface import exchange_channels, xc_hybrid_coeff
from src.gradients.isdf_derivatives import isdf_exchange_skeleton
from src.gradients.isdf_mean_field import (base_functional,
                                           mean_field_skeleton_force)
from src.gradients.skeleton_tiles import xc_energy_grid_skeleton
from src.Base.utils.parallel.mpi_grid import lockstep


def exx_double_counting_skeleton(mf, mol=None):
    """(natm, 3) of d/dR (E_x^exact - E_xc), MO coefficients held fixed.

    Taken as a difference of two pyscf gradients at one density. Both gradient
    objects read the same mo_coeff/mo_energy/mo_occ, so the one-electron,
    overlap, Coulomb and nuclear terms are bit-identical and cancel, leaving
    full exchange against a_x-exchange-plus-xc. Weighting derivative K builds by
    hand instead is where the coefficients go wrong.

    A continuum is stripped off the Kohn-Sham side first. The reaction field is
    the same functional of the same density in both members, so it belongs to
    neither, and leaving it in would leave -dE_PCM/dR behind. The mean field's
    own force carries it once, in `FactorChain.mean_field_gradient`.

    Each member goes through `isdf_mean_field.mean_field_skeleton_force`, the one
    dispatch that answers with the force of the energy a given mean field
    reported.
    """
    mol = mf.mol if mol is None else mol
    if not xc_hybrid_coeff(mf)[0]:
        return np.zeros((mol.natm, 3))
    hf, ks = hartree_fock_partner(mf, mol)
    return (np.asarray(mean_field_skeleton_force(hf))
            - np.asarray(mean_field_skeleton_force(ks)))


def double_counting_force(mf):
    """`exx_double_counting_skeleton`'s quantity, d/dR (E_x^exact - E_xc) at
    fixed coefficients, without the terms its two members share: on an
    interpolated exchange one exchange skeleton of the full-range operator
    less the reference's own channels, on the SCF's own fit, minus the grid
    skeleton of the xc energy. The exchange is left to an open
    `isdf_derivatives.one_fit_adjoint` window of the force on `mf`. On every
    other mean field, and with a VV10 kernel, that difference itself."""
    if not xc_hybrid_coeff(mf)[0]:
        return np.zeros((mf.mol.natm, 3))
    if not interpolated_exchange(mf) or mf.do_nlc():
        return exx_double_counting_skeleton(mf)
    channels = [(0.0, 1.0)] + [(o, -w) for o, w in exchange_channels(mf)]
    return isdf_exchange_skeleton(mf, channels=channels) - (
        xc_energy_grid_skeleton(mf.mol, mf.grids, mf._numint,
                                base_functional(mf.xc),
                                np.asarray(mf.make_rdm1()),
                                max_memory=mf.max_memory))


def hartree_fock_partner(mf, mol=None):
    """(hf, ks): a restricted Hartree-Fock mean field holding this Kohn-Sham
    mean field's orbitals, energies and occupations, and the Kohn-Sham one
    with any continuum stripped off.

    Both sides must be the same fit, so on an interpolated exchange the
    Hartree-Fock partner is given the very same ISDFJK object. The points,
    collocation and fit matrix are then bit-identical and everything but the
    exchange fraction cancels. A fresh fit would leave its own realization in
    the difference, and so would the other realization of it, so the
    distributed SCF's handle travels with the fit."""
    mol = mf.mol if mol is None else mol
    ks = mf.undo_solvent() if hasattr(mf, 'undo_solvent') else mf
    hf = pyscf_scf.RHF(mol)
    with_df = getattr(ks, 'with_df', None)
    if with_df is not None:
        hf = hf.density_fit(auxbasis=with_df.auxbasis)
    hf.mo_coeff, hf.mo_energy = mf.mo_coeff, mf.mo_energy
    hf.mo_occ, hf.converged = mf.mo_occ, True
    refuse_dispersion_under_rpa(mf, 'the Kohn-Sham-to-Hartree-Fock skeleton')
    if interpolated_exchange(ks):
        hf.with_df = with_df
        share_distributed(mf, hf, ks)
    return hf, ks


def reference_skeleton_refusal(mf):
    """Why `reference_skeleton_force` does not stand for
    mean_field_force(mf) + exx_double_counting_skeleton(mf) on `mf`, or None
    where it does.

    The two Kohn-Sham members of that sum are the same skeleton of the same
    mean field and cancel; what the collapse cannot cover is a term only one
    of them carries or a reference the double-counting term is not taken
    on: a continuum on the mean field (its reaction field is in the force
    and stripped off the skeleton), a VV10 kernel and an open shell."""
    if getattr(mf, 'with_solvent', None) is not None:
        return 'the mean field carries a continuum'
    if hasattr(mf, 'xc') and mf.do_nlc():
        return f'{mf.xc!r} carries a VV10 kernel'
    if not isinstance(mf, pyscf_scf.hf.RHF) \
            or isinstance(mf, pyscf_scf.rohf.ROHF):
        return 'the mean field is not restricted closed shell'
    return None


def reference_skeleton_force(mf, numerics=None):
    """(natm, 3) of d E_HF[D]/dR at fixed coefficients, D this mean field's
    density: mean_field_force(mf) + exx_double_counting_skeleton(mf) with
    its two Kohn-Sham members cancelled, so ONE skeleton of the Hartree-Fock
    partner on these orbitals (`hartree_fock_partner`), no xc grid term at
    all; on Hartree-Fock the mean field's own. Rank 0's on every rank.
    Refused where `reference_skeleton_refusal` names a reason. numerics: the
    run's, which the fitted metrics' factors are solved on."""
    why = reference_skeleton_refusal(mf)
    if why is not None:
        raise ValueError(f'no collapsed reference skeleton: {why}; take '
                         'mean_field_force + exx_double_counting_skeleton')
    target = hartree_fock_partner(mf)[0] if hasattr(mf, 'xc') else mf
    return lockstep(np.asarray(mean_field_skeleton_force(target, numerics)))


def exx_double_counting_Y(mf, nocc):
    """Orbital-rotation gradient of (E_x^exact - E_xc).

    One term, where `qp_xc_correction_Y` needs two. The functional derivative of
    this energy with respect to the density is the operator
    `mean_field_operators.mean_field_static_operator` builds, dE/dD = Sigma_x - v_xc, and an energy
    does not depend on the coefficients through the states as <p|O[D]|p>
    does.

    The factor and the occupied restriction follow
    `mean_field_response.fock_partial_Y`.
    """
    if not xc_hybrid_coeff(mf)[0]:
        return np.zeros((np.shape(mf.mo_coeff)[-1],) * 2)
    C = mf.mo_coeff
    o_ao = mean_field_static_operator(mf)
    Y = np.zeros((C.shape[1], C.shape[1]))
    Y[:, :nocc] = 4.0 * (C.T @ o_ao @ C)[:, :nocc]
    return Y
