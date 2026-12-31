"""The BSE of a crystal or slab at total momentum q = 0, Tamm-Dancoff or full, as a
`SinglesOperator` of the fragment partition (`src.fragments.partition`).

With the pairs of `src.fragments.kpoint_pairs` the partition then gives what it
gives for a molecule: the lowest exciton of the adsorbate, the charge-transfer
states, their couplings, and everything else folded in at a fixed energy. A
diabat is an exciton at q = 0, coherent over the periodic images of the
adsorbate, so its energy contains their coupling; two lateral cells show how
large that is.

    K = E_a(k) - E_i(k) + (2/N) v - (1/N) W          singlet
    K = E_a(k) - E_i(k)           - (1/N) W          triplet

is the matrix A of `pbc_casida.build_bse_matrices` in the real form of the pairs. The
full problem (tda=False) is the pencil K = [[A, B], [B, A]] with the metric (1, -1) of
`src.fragments.partition`.

DENSE OR MATRIX-FREE. The matrix as a whole suits gates and small cells: n_ov = sum_k
nocc nvir, and it is held in memory. Beside it `pbc_bse_action.PairAction` applies A and B
to vectors, with W on interpolation points, from the same integrals
(`from_integrals(..., matrix_free=True)`) or from the mean field without any
(`from_points`), which is the route for a slab.

PARTLY FILLED LEVELS. Without fragments, pairs=None, the vectors are complex and run over
the pairs (k, i, a) of the orbitals themselves with f_i > f_a, each with
sqrt((f_i - f_a)/2). `src.fragments.spectral_fold` takes them. Orbitals localized on
fragments (`KPointPairs`) need filled and empty levels.

THE FULL PROBLEM needs A + B and A - B positive definite, which no choice of levels and W
guarantees, least of all in a metal. The operator is refused otherwise, with
`CasidaInstability`. One A in both halves also needs time reversal between k and -k
(`pbc_bse_action`), and a mean field or levels without it are refused. A alone needs
neither.

THE q = 0 TERM OF THE COULOMB INTERACTION. The direct term of equal k-points
reads the integrals at zero transfer, and whatever constant their G = 0 element
carries has to be in the exchange part of the occupied energies too: otherwise
every level of K moves by the difference. The Gaussian fit of pyscf holds none,
while a mean field with exxdiv='ewald', pyscf's default, has the Madelung
constant in its occupied levels. For a slab `pbc_slab_limit.make_coulG_slab` puts
that same constant into the integrals. The default energies
follow the integrals (`mean_field_levels`), so K does not depend on which of the
two is chosen; integrals whose constant is not known are refused. Energies given
by the caller are taken without any constant added.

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

In a metal slab, on the integrals of `make_coulG_slab`, W of zero transfer is replaced as a
whole by its average over the momenta around zero (`pbc_slab_metal`), in A and in B. It is
the average that the self-energy has, and what the self-energy refuses is refused here.

The exchange v has no G = 0 term, so the exciton is the transverse one, which light
excites. It is one term at the total momentum and no sum over the k-mesh, so
no constant belongs to it. In a slab it reads factors of its own, with the limit of the
kernel at zero momentum (`pbc_casida.exchange_factors`).
"""
import copy
import os
import tempfile
from types import SimpleNamespace

import numpy as np
from pyscf import lib
from pyscf.pbc import tools
from pyscf.pbc.df import GDF
from pyscf.pbc.lib.kpts_helper import conj_mapping

from src.Base.numerics.constants import (GAUSSIAN_FIT_MATCH_TOL,
                                         HARTREE_TO_EV,
                                         KPOINT_TIME_REVERSAL_TOL,
                                         PBC_K_HEAD_TOL,
                                         PBC_QP_CONTINUATION_SPREAD)
from src.Base.numerics.numerics import numerics_or_default
from src.Base.pyscf.kpoint_mean_field import without_placeholders
from src.Base.utils.linear_algebra.krylov import root_driven_solve
from src.Base.utils.parallel.mpi_grid import lockstep
from src.SingleReference.LinearResponse.casida import CasidaInstability
from src.SingleReference.Periodic.pbc_bse_action import (
    PairAction, against_time_reversal, refuse_broken_time_reversal)
from src.SingleReference.Periodic.pbc_casida import (BSE_WITHOUT_HEAD,
                                                     build_bse_matrices,
                                                     build_static_W_all_Q,
                                                     exchange_factors,
                                                     slab_or_own_kernel,
                                                     warn_of_missing_head)
from src.SingleReference.Periodic.pbc_exchange_grid import (GridExchange,
                                                            PointExchange)
from src.SingleReference.Periodic.pbc_head import (one_shot_head,
                                                   with_static_head)
from src.SingleReference.Periodic.pbc_integrals import (gdf_pair_factors,
                                                        zero_transfer)
from src.SingleReference.Periodic.pbc_occupations import (
    check_occupation_monotonic, is_integer_occupation, levels_of, transition_layout)
from src.SingleReference.Periodic.pbc_qp_hamiltonian import equal_levels
from src.SingleReference.Periodic.pbc_riccati import uniform_points
from src.SingleReference.Periodic.pbc_self_energy import fresh_rsjk
from src.SingleReference.Periodic.pbc_slab_limit import refuse_other_cell
from src.SingleReference.Periodic.pbc_slab_metal import metal_slab, takes_the_average


class CanonicalPairs:
    """The pairs (k, i, a) with f_i > f_a of orbitals that belong to no fragment, in the order of `transition_layout`, with the
    members of `KPointPairs` that the operator reads. Vectors over them are complex."""

    nocc = nvir = None                     # a partly filled level is both

    def __init__(self, mo_coeff, mo_energy, mo_occ):
        self.mo_coeff = mo_coeff
        nk = len(mo_energy)
        levels = SimpleNamespace(nkpts=nk, mo_energy=mo_energy, mo_occ=mo_occ)
        layout, _, self.n_ov = transition_layout(levels, np.arange(nk))
        #: (i, a, f_i - f_a) of every k-point, for `src.fragments.metal_diabats`
        self.transitions = [(i, a, weight) for i, a, weight, _ in layout]

    def amplitudes(self, x):
        return np.asarray(x, complex).reshape(len(x), -1)

    def from_amplitudes(self, y):
        return y

    def real_matrix(self, a):
        """The Hermitian part of a matrix over the pairs, which has to be all of it."""
        off = float(np.abs(a - a.conj().T).max(initial=0.0))
        if off > KPOINT_TIME_REVERSAL_TOL:
            raise ValueError(f'the matrix over the pairs is not Hermitian (by up to {off:.1e} Ha): its integrals, screening and '
                             'orbitals do not belong together')
        return 0.5 * (a + a.conj().T)


class KPointBSE:
    """y = K x on the vectors of `pairs`; the members are those of the `SinglesOperator`
    protocol. pairs: a `KPointPairs`, whose vectors are real, or `CanonicalPairs`.

    dense: K as a matrix, or None beside `action`, the `PairAction` of rank 0; other
    ranks have neither and get its result.

    time_reversal: whether the levels at k and -k are those of H(-k) = H(k)^*, as the
    diabats need them (`_levels_with_time_reversal`); None where nothing tells."""

    #: K does not depend on Omega
    omega = None

    def __init__(self, pairs, energies, dense, spin='singlet', tda=True, action=None, time_reversal=None):
        self.pairs = pairs
        self.eps = np.asarray(energies, float)       # (nkpts, nmo)
        self.dense = dense
        self.action = action
        self.time_reversal = time_reversal
        self.spin, self.tda = spin, bool(tda)
        self.nocc, self.nvir, self.n_ov = pairs.nocc, pairs.nvir, pairs.n_ov
        self.dim = self.n_ov if self.tda else 2 * self.n_ov

    @property
    def metric(self):
        one = np.ones(self.n_ov)
        return one if self.tda else np.concatenate([one, -one])

    @property
    def dtype(self):
        return complex if isinstance(self.pairs, CanonicalPairs) else float

    def apply(self, x):
        x = np.asarray(x, self.dtype)
        if self.dense is not None:
            return self.dense @ x
        columns = x.reshape(self.dim, -1)
        # what rank 0 refuses is refused on every rank
        y = root_driven_solve(lambda _: self._act(columns))
        return np.ascontiguousarray(y).reshape(x.shape)

    def _act(self, x):
        halves = [self.pairs.amplitudes(x[i:i + self.n_ov]) for i in range(0, self.dim, self.n_ov)] if self.n_ov else [x]
        out = [self.action.tamm_dancoff(*halves)] if self.tda else self.action.full(*halves)
        y = np.concatenate([self.pairs.from_amplitudes(half) for half in out])
        if self.dtype is complex:
            return y
        lost = float(np.abs(y.imag).max(initial=0.0))
        if lost > KPOINT_TIME_REVERSAL_TOL * max(1.0, float(np.abs(x).max(initial=0.0))):
            raise ValueError(f'the action is not real in the time-reversal basis (imaginary part up to {lost:.1e} Ha): it '
                             'belongs to other orbitals, or to a mean field without time-reversal symmetry')
        return y.real

    @classmethod
    def from_integrals(cls, dfints, pairs=None, energies=None, spin='singlet',
                       screening=None, head=False, numerics=None, tda=True,
                       matrix_free=False):
        """From the integrals of the mean field the pairs were localized from, or, with
        pairs=None, over all pairs of its orbitals (`CanonicalPairs`).

        energies: (nkpts, nmo) quasiparticle energies, with the constant of
        the integrals (module docstring), default `mean_field_levels`. The operator
        holds their mean over k and -k (`_levels_with_time_reversal`).
        screening: the static W of every transfer, default the random-phase one
        of the mean field's own levels.
        head: add the q -> 0 head of W (module docstring), of the mean field's own
        levels as W is, so `screening` is refused beside it. Energies of the caller's
        then hold the constant of the exchange, as G0W0 with its head has it. The fit of
        the head takes pbc_scgw.head_shells of `numerics`. For a metal slab the average of W
        around zero transfer, which has no such setting.
        tda: A alone, or the full problem (module docstring).
        matrix_free: no matrix; the factors are fitted on pbc_dlin.points_per_orbital
        points per orbital of `numerics`, and the error of the fit is flagged
        (`pbc_exchange_grid.GridExchange`). The full problem then needs orbitals with no
        relation between k and -k, while the dense B needs C(-k) = C(k)^* and is
        refused without it.

        Rank 0 alone compares, builds and refuses, from its own arguments, and
        every rank gets its energies and matrix: the integrals of two ranks
        with a mean field each differ by rounding and by phases.
        """
        if spin not in ('singlet', 'triplet'):
            raise ValueError(f"spin must be 'singlet' or 'triplet', got {spin!r}")
        built = []

        def build(_):
            own = CanonicalPairs(None, dfints.mo_energy, dfints.mo_occ) if pairs is None else pairs
            levels, paired, *parts = cls._interaction(dfints, pairs, energies, screening, head, numerics)
            if not tda and dfints.mf is not None:
                refuse_broken_time_reversal(dfints.mf, levels)
            if not (tda or matrix_free):
                _refuse_unpaired_orbitals(dfints)
            if matrix_free:
                built.append(cls._point_action(dfints, own, levels, *parts, spin, numerics))
                if not tda:
                    built[0].refuse_unstable()
            else:
                built.append(cls._matrix(dfints, own, levels, *parts, spin, tda))
            return own, levels, paired

        own, levels, paired = root_driven_solve(build)
        if matrix_free:
            return cls(own, levels, None, spin, tda, built[0] if built else None, paired)
        size = own.n_ov if tda else 2 * own.n_ov
        kind = float if pairs is not None else complex
        return cls(own, levels, lockstep(built[0] if built else np.empty((size, size), kind)), spin, tda,
                   time_reversal=paired)

    @classmethod
    def from_points(cls, interaction, pairs=None, states=None, energies=None, spin='singlet', tda=True, numerics=None):
        """Matrix-free, from the `pbc_bse_action.PointInteraction` of a mean field.

        states: the mean field, or a copy of it with other orbitals, levels and occupations
        (`pbc_bse_action.quasiparticle_states`), that the pairs are made of; default that of the
        interaction. pairs: the `KPointPairs` localized from `states`, or None for all its pairs.
        energies: the levels of the orbitals of `states`; default its own, and for the mean
        field itself those of `from_integrals`. numerics: pbc_dlin.convolution_gb is the memory
        of one batch of vectors. Rank 0 alone holds the interaction."""
        if spin not in ('singlet', 'triplet'):
            raise ValueError(f"spin must be 'singlet' or 'triplet', got {spin!r}")
        built = []

        def build(_):
            mf = interaction.mf if states is None else without_placeholders(states)
            f = np.asarray(mf.mo_occ)
            own = CanonicalPairs(None, mf.mo_energy, f) if pairs is None else pairs
            if pairs is not None:
                _refuse_other_pairs(pairs, f, mf.mo_coeff, np.count_nonzero(~np.isnan(mf.mo_energy), axis=1))
            levels = energies
            if levels is None:
                levels = mf.mo_energy if states is not None or interaction.head is not None else _levels_on_points(interaction)
            levels = np.asarray(levels_of(mf, levels)[0], float)
            levels, paired = _levels_with_time_reversal(pairs, mf, levels, mf.mo_energy)
            if not is_integer_occupation(f):
                check_occupation_monotonic(levels, f)
            if not tda:
                refuse_broken_time_reversal(mf, levels, interaction.w)
            cell, kernel = mf.cell, interaction.coulG_fn
            if interaction.head is None:
                warn_of_missing_head('pbc_bse_no_head', cell, mf.kpts, kernel, BSE_WITHOUT_HEAD)
            points = PointExchange(cell, mf.kpts, interaction.kconserv_pair, interaction.orbitals_on_points(mf.mo_coeff),
                                   interaction.w, numerics_or_default(numerics).pbc_dlin.convolution_gb)
            built.append(PairAction(points, interaction.exchange if spin == 'singlet' else None, levels, f,
                                    interaction.head or 0.0))
            if not tda:
                built[0].refuse_unstable()
            return own, levels, paired

        own, levels, paired = root_driven_solve(build)
        return cls(own, levels, None, spin, tda, built[0] if built else None, paired)

    @staticmethod
    def _interaction(dfints, pairs, energies, screening, head, numerics):
        """(energies, whether they have time reversal, W of every transfer, the static head or None), on one rank."""
        if pairs is not None:
            _refuse_other_pairs(pairs, dfints.mo_occ, None if dfints.mf is None else dfints.mf.mo_coeff, dfints.norb)
        if head and screening is not None:
            raise ValueError('the q -> 0 head is made for the screening of the mean field\'s own levels: leave `screening` out')
        if energies is None:
            bare = getattr(dfints, 'coulG_fn', 'fitted') is not None
            energies = dfints.mo_energy if head and bare else mean_field_levels(dfints)
        energies, term = np.asarray(levels_of(dfints, energies)[0], float), None
        energies, paired = _levels_with_time_reversal(pairs, dfints.mf, energies, dfints.mo_energy)
        if head and takes_the_average(dfints.cell, dfints.mo_occ):
            if dfints.mf is None:
                raise ValueError('the average of W around q = 0 of a metal slab needs the mean field of the integrals')
            at_zero = metal_slab(dfints.mf, slab_or_own_kernel(dfints)).static_on_integrals(dfints)
            screening = build_static_W_all_Q(dfints)
            screening[zero_transfer(dfints)] = at_zero
        elif head:
            term = one_shot_head(dfints, 'ewald', numerics)
            screening = build_static_W_all_Q(dfints)
        elif screening is None:
            screening = build_static_W_all_Q(dfints)
            warn_of_missing_head(
                'pbc_bse_no_head', dfints.cell, dfints.kpts, slab_or_own_kernel(dfints), BSE_WITHOUT_HEAD +
                ' The default levels of a Hartree-Fock reference are without the constant. That is right where nothing '
                'screens (eps = 1), as for an exciton of a molecule on a weakly screening slab, and wrong in a solid.')
        return energies, paired, screening, term

    @staticmethod
    def _matrix(dfints, pairs, energies, screening, term, spin, tda):
        """K over the vectors of `pairs`, on one rank."""
        if term is not None:
            dfints, screening, _ = with_static_head(dfints, screening, term)
        zero = zero_transfer(dfints)
        blocks = build_bse_matrices(dfints, zero, screening, mo_energy=energies)[:1 if tda else 2]
        if spin == 'triplet':
            m = exchange_factors(dfints, zero)[0]
            v = (2.0 / dfints.nkpts) * m.conj().T @ m
            blocks = [block - v for block in blocks]
        blocks = [pairs.real_matrix(block) for block in blocks]
        if tda:
            return blocks[0]
        a, b = blocks
        for name, half in (('A + B', a + b), ('A - B', a - b)):
            lowest = np.linalg.eigvalsh(half)[0] if len(half) else 1.0
            if lowest <= 0.0:
                raise CasidaInstability(f'periodic Bethe-Salpeter equation: {name} is not positive definite (lowest eigenvalue '
                                        f'{lowest:.3e} Ha); the reference is unstable with this W')
        return np.block([[a, b], [b, a]])

    @staticmethod
    def _point_action(dfints, pairs, energies, screening, term, spin, numerics):
        """The `PairAction` of these integrals on interpolation points, on one rank."""
        settings = numerics_or_default(numerics).pbc_dlin
        if settings.points_per_orbital is None:
            raise ValueError('matrix_free=True needs a number of interpolation points: set pbc_dlin.points_per_orbital of `numerics`')
        if not is_integer_occupation(dfints.mo_occ):
            check_occupation_monotonic(energies, dfints.mo_occ)
        orbitals = pairs.mo_coeff if pairs.mo_coeff is not None else dfints.mf.mo_coeff
        # localized pairs have a k-point's own number of orbitals, the factors a place for as many as the largest
        orbitals = [c if c.shape[1] == dfints.nmo else np.pad(c, ((0, 0), (0, dfints.nmo - c.shape[1]))) for c in orbitals]
        points = GridExchange(dfints, screening, orbitals, uniform_points(dfints.cell, settings.exchange_spacing), settings)
        return PairAction(points, points.hartree_kernel() if spin == 'singlet' else None, energies, dfints.mo_occ,
                          0.0 if term is None else term.static_limit()[1])


def _refuse_other_pairs(pairs, mo_occ, mo_coeff, norb):
    """Refuses localized pairs that were not made from the occupied and virtual levels `mo_occ` of the orbitals `mo_coeff`, of
    which the first norb[k] are there."""
    if not is_integer_occupation(mo_occ):
        raise ValueError('the fragment pairs join occupied and virtual '
                         'orbitals; the mean field has partly filled levels')
    shapes = [(int(no), int(n - no)) for no, n in zip((np.asarray(mo_occ) > 1.0).sum(axis=1), norb)]
    if shapes != pairs.shapes or (mo_coeff is not None and not all(
            np.array_equal(a[:, :n], b[:, :n]) for a, b, n in zip(mo_coeff, pairs.mo_coeff, norb))):
        raise ValueError('the integrals and the pairs belong to different '
                         'orbitals')


def _levels_with_time_reversal(pairs, mf, levels, own):
    """(levels, True) as the real vectors of localized pairs and the diabats among all pairs need the `levels` (nk, nmo),
    H(-k) = H(k)^*. Quasiparticle levels continued from imaginary frequencies at k and at -k miss it by the error of the
    continuation: their mean is taken, and in a set of equal levels `own` of the mean field, whose orbitals at k and -k may be
    other combinations, that of the set. Levels that have it are returned as they are.

    Where they miss it by more than PBC_QP_CONTINUATION_SPREAD localized pairs are refused. All pairs (`pairs` None, of the
    orbitals of `mf`) have a Tamm-Dancoff problem without it: (levels as given, False). Without `mf` nothing tells:
    (levels as given, None)."""
    if pairs is None and mf is None:
        return levels, None

    def against(x):
        return pairs.against_time_reversal(x) if pairs is not None else against_time_reversal(
            mf, mf.mo_coeff, [np.diag(at_k).astype(complex) for at_k in x])

    missed = against(levels)
    enough = 0.5 * KPOINT_TIME_REVERSAL_TOL                  # a pair has two levels
    if np.abs(missed).max() <= enough:
        return levels, True
    if np.abs(missed).max() > PBC_QP_CONTINUATION_SPREAD:
        if pairs is None:
            return levels, False
        raise ValueError(f'the energies at k and -k differ by up to {np.abs(missed).max() * HARTREE_TO_EV:.3f} eV, more than the '
                         f'{PBC_QP_CONTINUATION_SPREAD * HARTREE_TO_EV:.2f} eV that are taken for the error of their continuation: '
                         'localized pairs need time reversal')
    mean = levels - 0.5 * np.einsum('knn->kn', missed).real
    if np.abs(against(mean)).max() > enough:
        for k, at in equal_levels(own):
            mean[k, at] = mean[k, at].mean()
    return mean, True


def _refuse_unpaired_orbitals(dfints):
    """ValueError where the matrix B of `build_bse_matrices`, which reads the orbitals stored at -k, would not be that of the
    complex conjugates of the orbitals at k."""
    remedy = 'matrix_free=True needs no such relation, nor does the Tamm-Dancoff approximation.'
    if dfints.mf is None:
        raise ValueError(f'integrals without their mean field do not say whether C(-k) = C(k)^*, which the matrix B needs. {remedy}')
    c = dfints.mf.mo_coeff
    off = max(np.abs(c[m] - c[k].conj()).max() for k, m in enumerate(conj_mapping(dfints.cell, dfints.kpts)))
    if off > KPOINT_TIME_REVERSAL_TOL:
        raise ValueError(f'the matrix B of the full problem needs orbitals with C(-k) = C(k)^*; these miss it by {off:.1e}, by their '
                         f'phases or inside equal levels. {remedy}')


def _levels_on_points(interaction):
    """`mean_field_levels` for the Coulomb kernel of a `PointInteraction`."""
    mf, kernel = interaction.mf, interaction.coulG_fn
    if kernel is None:
        def kernel(cell, q, Gv):
            return tools.get_coulG(cell, k=q, mesh=cell.mesh, Gv=Gv)
    return mean_field_levels(SimpleNamespace(mf=mf, cell=mf.cell, kpts=np.asarray(mf.kpts), nkpts=len(mf.kpts), coulG_fn=kernel,
                                             mo_energy=mf.mo_energy, mo_occ=np.asarray(mf.mo_occ)))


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
