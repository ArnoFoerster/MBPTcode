"""The Tamm-Dancoff BSE of a crystal or slab at total momentum q = 0, as a
`SinglesOperator` of the fragment partition (`src.fragments.partition`).

With the pairs of `src.fragments.kpoint_pairs` the partition then gives what it
gives for a molecule: the lowest exciton of the adsorbate, the charge-transfer
states, their couplings, and everything else folded in at a fixed energy. A
diabat is an exciton at q = 0, coherent over the periodic images of the
adsorbate, so its energy contains their coupling; two lateral cells show how
large that is.

    K = E_a(k) - E_i(k) + (2/N) v - (1/N) W          singlet
    K = E_a(k) - E_i(k)           - (1/N) W          triplet

is taken from `pbc_casida.build_bse_matrices` as a whole matrix and brought to
the real form of the pairs. That suits gates and small cells: n_ov = sum_k
nocc nvir, and the matrix is held in memory. A matrix-free action does not
exist yet; the full BSE, which couples to the de-excitations, neither.

THE q = 0 TERM OF THE COULOMB INTERACTION. The direct term of equal k-points
reads the integrals at zero transfer, and whatever constant their G = 0 element
carries has to be in the exchange part of the occupied energies too: otherwise
every level of K moves by the difference. The Gaussian fit of pyscf holds none,
while a mean field with exxdiv='ewald', pyscf's default, has the Madelung
constant in its occupied levels. For a slab `pbc_slab_limit.make_coulG_slab` puts
that same constant into the integrals. The default energies
follow the integrals (`mean_field_levels`), so K does not depend on which of the
two is chosen; integrals whose constant is not known are refused. Energies given
by the caller are taken as they are.

The screened interaction keeps the mean field's own levels in either case: the
random-phase response has no electron-hole attraction for the constant to cancel
against, and a W that changed with the integrals' constant would change K.

THE q -> 0 HEAD OF W, head=True, for a three-dimensional insulator. It adds the
constant of the screened interaction to the attraction of every pair, and the
default energies are then those of the mean field with its exxdiv='ewald', which
hold the constant of the bare one. Where nothing screens the two cancel, and K is
that of the default without the head.

In a slab with a gap, on the integrals of `make_coulG_slab` or of
`build_dfintegrals_screened`, W holds the constant of the bare interaction already and
gains the screening of it (`pbc_slab_limit.SlabHeadLimit`): every excitation goes up.
Beside a reaction field the energies are the caller's, which has to hold it.

The exchange v has no G = 0 term, so the exciton is the transverse one, which light
excites. It is one term at the total momentum and no sum over the k-mesh, so
no constant belongs to it. In a slab it reads factors of its own, with the limit of the
kernel at zero momentum (`pbc_casida.exchange_factors`).
"""
import copy
import os
import tempfile

import numpy as np
from pyscf import lib
from pyscf.pbc import tools
from pyscf.pbc.df import GDF

from src.Base.numerics.constants import (GAUSSIAN_FIT_MATCH_TOL,
                                         PBC_K_HEAD_TOL)
from src.Base.utils.linear_algebra.krylov import root_driven_solve
from src.Base.utils.parallel.mpi_grid import lockstep
from src.SingleReference.Periodic.pbc_casida import (BSE_WITHOUT_HEAD,
                                                     build_bse_matrices,
                                                     build_static_W_all_Q,
                                                     exchange_factors,
                                                     slab_or_own_kernel,
                                                     warn_of_missing_head)
from src.SingleReference.Periodic.pbc_head import (one_shot_head,
                                                   with_static_head)
from src.SingleReference.Periodic.pbc_integrals import (gdf_pair_factors,
                                                        zero_transfer)
from src.SingleReference.Periodic.pbc_occupations import is_integer_occupation, levels_of
from src.SingleReference.Periodic.pbc_self_energy import fresh_rsjk
from src.SingleReference.Periodic.pbc_slab_limit import refuse_other_cell


class KPointBSE:
    """y = K x on the real pair vectors of a `KPointPairs`; the members are
    those of the `SinglesOperator` protocol."""

    #: K does not depend on Omega
    omega = None
    tda = True

    def __init__(self, pairs, energies, dense, spin='singlet'):
        self.pairs = pairs
        self.eps = np.asarray(energies, float)       # (nkpts, nmo)
        self.dense = dense
        self.spin = spin
        self.nocc, self.nvir, self.n_ov = pairs.nocc, pairs.nvir, pairs.n_ov
        self.dim = self.n_ov

    @property
    def metric(self):
        return np.ones(self.dim)

    def apply(self, x):
        return self.dense @ np.asarray(x, float)

    @classmethod
    def from_integrals(cls, dfints, pairs, energies=None, spin='singlet',
                       screening=None, head=False, numerics=None):
        """From the integrals of the mean field the pairs were localized from.

        energies: (nkpts, nmo) quasiparticle energies, with the constant of
        the integrals (module docstring), default `mean_field_levels`.
        screening: the static W of every transfer, default the random-phase one
        of the mean field's own levels.
        head: add the q -> 0 head of W (module docstring), of the mean field's own
        levels as W is, so `screening` is refused beside it. Energies of the caller's
        then hold the constant of the exchange, as G0W0 with its head has it. The fit of
        the head takes pbc_scgw.head_shells of `numerics`.

        Rank 0 alone compares, builds and refuses, from its own arguments, and
        every rank gets its energies and matrix: the integrals of two ranks
        with a mean field each differ by rounding and by phases.
        """
        if spin not in ('singlet', 'triplet'):
            raise ValueError(f"spin must be 'singlet' or 'triplet', got {spin!r}")
        built = []

        def build(_):
            levels, k = cls._real_matrix(dfints, pairs, energies, spin, screening, head, numerics)
            built.append(k)
            return levels

        levels = root_driven_solve(build)
        dense = built[0] if built else np.empty((pairs.n_ov, pairs.n_ov))
        return cls(pairs, levels, lockstep(dense), spin=spin)

    @staticmethod
    def _real_matrix(dfints, pairs, energies, spin, screening, head=False, numerics=None):
        """(energies, K over the real pair vectors), on one rank."""
        if not is_integer_occupation(dfints.mo_occ):
            raise ValueError('the fragment pairs join occupied and virtual '
                             'orbitals; the mean field has partly filled levels')
        shapes = [(int(no), int(n - no)) for no, n in zip(dfints.nocc, dfints.norb)]
        if shapes != pairs.shapes or (dfints.mf is not None and not all(
                np.array_equal(a[:, :n], b[:, :n]) for a, b, n in zip(
                    dfints.mf.mo_coeff, pairs.mo_coeff, dfints.norb))):
            raise ValueError('the integrals and the pairs belong to different '
                             'orbitals')
        if head and screening is not None:
            raise ValueError('the q -> 0 head is made for the screening of the mean field\'s own levels: leave `screening` out')
        if energies is None:
            bare = getattr(dfints, 'coulG_fn', 'fitted') is not None
            energies = dfints.mo_energy if head and bare else mean_field_levels(dfints)
        energies = np.asarray(levels_of(dfints, energies)[0], float)
        if head:
            term = one_shot_head(dfints, 'ewald', numerics)
            dfints, screening, _ = with_static_head(dfints, build_static_W_all_Q(dfints), term)
        elif screening is None:
            screening = build_static_W_all_Q(dfints)
            warn_of_missing_head(
                'pbc_bse_no_head', dfints.cell, dfints.kpts, slab_or_own_kernel(dfints), BSE_WITHOUT_HEAD +
                ' The default levels of a Hartree-Fock reference are without the constant. That is right where nothing '
                'screens (eps = 1), as for an exciton of a molecule on a weakly screening slab, and wrong in a solid.')
        zero = zero_transfer(dfints)
        a = build_bse_matrices(dfints, zero, screening, mo_energy=energies)[0]
        if spin == 'triplet':
            m = exchange_factors(dfints, zero)[0]
            a = a - (2.0 / dfints.nkpts) * m.conj().T @ m
        return energies, pairs.real_matrix(a)


def mean_field_levels(dfints):
    """(nkpts, nmo) the integrals' mean-field energies, the occupied ones with
    the constant that the integrals hold at zero transfer in the place of the
    one that the mean field's exxdiv put there."""
    mf = dfints.mf
    if mf is None:
        raise ValueError('integrals without their mean field do not say which '
                         'constant their energies hold: pass `energies`')
    constant = zero_transfer_constant(dfints)
    levels = np.array(dfints.mo_energy, float)
    if mf.exxdiv is not None:
        levels += _without_exxdiv(mf)
    # the exchange of a state is half its occupation times the interaction
    return levels - 0.5 * constant * dfints.mo_occ


def _without_exxdiv(mf):
    """(nkpts, nmo) what the levels move by when the mean field's exxdiv goes.

    'ewald' adds S D S times the Madelung constant to the exchange matrix, which
    is diagonal in the orbitals, so Hartree-Fock and a global hybrid need no
    Fock build. Any other case takes the diagonal of the Fock matrix with
    exxdiv=None, as pyscf's `mo_energy_with_exxdiv_none` does for the restricted
    k-point classes; that routine tests the exact class and refuses the mean
    fields that `newton()` and `smearing_` return."""
    if mf.exxdiv is None:
        return np.zeros(np.shape(mf.mo_energy))
    omega, fraction = 0.0, 1.0
    if getattr(mf, 'xc', None) is not None:
        omega, _, fraction = mf._numint.rsh_and_hybrid_coeff(mf.xc)
    if mf.exxdiv == 'ewald' and omega == 0 and mf.cell.dimension != 0:
        return (0.5 * fraction * tools.madelung(mf.cell, mf.kpts)
                * np.asarray(mf.mo_occ))
    with lib.temporary_env(mf, exxdiv=None), fresh_rsjk(mf):
        dm = mf.make_rdm1()
        fock = mf.get_fock(vhf=mf.get_veff(mf.cell, dm), dm=dm)
    return np.array([np.einsum('pi,pq,qi->i', c.conj(), f, c, optimize=True).real
                     for c, f in zip(mf.mo_coeff, fock)]) - np.asarray(mf.mo_energy)


def zero_transfer_constant(dfints):
    """What the integrals add to the interaction of every orbital with every
    orbital, over pyscf's kernel with exxdiv=None (Ha): N, the number of
    k-points, and the cell volume V divide the difference of the two kernels at
    q + G = 0.

    The builder of the integrals has to say what they hold, in `coulG_fn`: their
    Coulomb kernel, or None if no single kernel describes them. Integrals that
    say nothing are taken for the Gaussian fit of their mean field, constant
    zero, once their numbers have been compared with that fit. Everything else
    is refused, also a kernel that differs from the bare one elsewhere (a damped
    one): no constant describes it. That of a slab (`pbc_slab_limit`) differs at every
    G_z as well, by terms that vanish faster with the k-mesh, and names its constant."""
    if not hasattr(dfints, 'coulG_fn'):
        _refuse_unless_gaussian_fit(dfints)
        return 0.0
    kernel, cell = dfints.coulG_fn, dfints.cell
    if kernel is None:
        raise ValueError("the integrals hold more than one Coulomb kernel (the "
                         "reaction field of an environment), which the mean "
                         "field's energies do not contain: pass `energies`")
    if getattr(kernel, 'slab_constant', None) is not None:
        refuse_other_cell(kernel, cell, dfints.kpts)
        return kernel.slab_constant
    g, constant = cell.get_Gv(cell.mesh), None
    for q in dfints.kpts - dfints.kpts[0]:
        own = np.asarray(kernel(cell, q, g), float)
        bare = tools.get_coulG(cell, k=q, mesh=cell.mesh, Gv=g)
        at_zero = np.linalg.norm(q + g, axis=1) < PBC_K_HEAD_TOL
        if not np.allclose(own[~at_zero], bare[~at_zero]):
            raise ValueError("the integrals' Coulomb kernel differs from the bare "
                             "one beyond q + G = 0, so the mean field's energies "
                             "do not belong to it: pass `energies`")
        if at_zero.any():
            constant = float((own - bare)[at_zero].sum()) / (dfints.nkpts * cell.vol)
    if constant is None:
        raise ValueError("the plane-wave grid has no point at q + G = 0 "
                         "(low_dim_ft_type='inf_vacuum'), so the kernel does not "
                         "say which constant the integrals hold: pass `energies`")
    return constant


def _refuse_unless_gaussian_fit(dfints):
    """Refuses integrals that are not the Gaussian fit of their mean field: the
    interactions (pp|rr) of the first k-point are compared, which do not depend
    on the auxiliary functions chosen. A constant enters them undivided, the
    same at every k-point, so one is enough."""
    fit = getattr(dfints.mf, 'with_df', None)
    if not isinstance(fit, GDF):
        raise ValueError('the integrals do not say which Coulomb kernel they '
                         'hold, and their mean field has no Gaussian fit to '
                         'compare them with: set `coulG_fn`, or pass `energies`')
    if not (isinstance(fit._cderi, str) and os.path.isfile(fit._cderi)):
        fit = _fit_of_one_kpoint(fit, dfints.kpts[0])
    try:
        _, _, b = next(gdf_pair_factors(fit, dfints.kpts, [(0, 0)]))
    except NotImplementedError as error:
        raise ValueError(
            'the Gaussian fit of this low-dimensional cell has negative-metric '
            'functions, whose sign the integrals do not keep: build them with '
            '`build_dfintegrals_coulG`') from error
    c = np.asarray(dfints.mf.mo_coeff[0])
    want = np.einsum('Lmn,mp,np->Lp', b, c.conj(), c, optimize=True)
    got = np.einsum('Lpp->Lp', dfints.L[zero_transfer(dfints)][0])
    off = float(np.abs(got.T @ got - want.T @ want).max())
    if off > GAUSSIAN_FIT_MATCH_TOL:
        raise ValueError(
            f'the integrals do not say which Coulomb kernel they hold, and they '
            f'are not the Gaussian fit of their mean field (interactions differ '
            f'by up to {off:.1e} Ha): set `coulG_fn`, or pass `energies`')


def _fit_of_one_kpoint(fit, kpt):
    """The Gaussian fit `fit` built for the pair (kpt, kpt) alone, in a file of
    its own; `fit` stays as it is. A mean field from a checkpoint, or factors
    built over the ranks (`pbc_gdf_build.DistributedGDF`), come without a file,
    and the whole fit is what the latter avoids. The pair is one of the N^2 whose
    factors the integrals hold in memory already."""
    one = copy.copy(fit)
    one.kpts, one.kpts_band = np.reshape(kpt, (1, 3)), None
    one.auxcell, one._cderi, one._rsh_df = None, None, {}
    one._cderi_to_save = tempfile.NamedTemporaryFile(dir=lib.param.TMPDIR)
    return one.build(j_only=True)
