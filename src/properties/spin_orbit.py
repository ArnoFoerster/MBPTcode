"""Spin-orbit coupling between excited states: <S_I|H_SO|T_J>.

The element the reverse-intersystem-crossing rate needs, and the last of the
five inputs `photophysics/rates.py` was written around. It is computed from the Casida
eigenvectors and the mean field alone:

    <S_I|H_SO^eta|T_J> = Tr[ h_SO^eta . gamma^IJ ]

so NOTHING in the GW step enters. W, the quasiparticle energies and the
self-energy matter only in producing those eigenvectors, which has already
happened by the time this module is called. The self-energy never appears in
the coupling.

WHICH ROUTE PRODUCED THE EIGENVECTORS IS NOT THIS MODULE'S BUSINESS. Every BSE
mode in the repo -- Davidson or dense, ISDF or DF or the full four-centre
tensor, gas phase or solvated, `solve_bse_isdf` or `ExcitedStateChain` or
`CasidaSolver` on `build_casida_matrices`, singlet-triplet or the periodic
Casida -- hands back the same (omega, X, Y) with X, Y of shape
(n_ov, nroots), and that is the whole interface. The signature deliberately
mirrors `BSE.solve.oscillator_strengths(mf, mol, nocc, omega, X, Y)`, the
codebase's other property over Casida vectors, for the same reason.

NORMALIZATION IS THE REPO'S, AND IT IS CHECKED. Every solver here returns
<X|X> - <Y|Y> = 1 per root: `bse_solve`, `CasidaSolver.solve`,
`solve_casida_davidson` (which says so in its own docstring), and the TDA
branches of all three. pySCF instead returns 1/2, which is a FACTOR OF TWO in
the rate. Vectors are validated against the repo convention on the way in and
refused otherwise -- silently rescaling would hide exactly the mistake that
matters. `linear_response.from_pyscf` converts, in one visible line.

THE OPERATOR IS TWO PIECES WITH DIFFERENT PROVENANCE. The one-electron part
is the spin-orbit remainder of pySCF's X2C core Hamiltonian, exact within that
decoupling and carrying its own normalization; `int1e_pnucxp` scaled by
alpha^2/4 is its leading Breit-Pauli term and remains available. The
two-electron part is the spin-orbit mean-field reduction of Neese
(J. Chem. Phys. 122, 034107 (2005), Eq. 19),

    (alpha^2/4) [ J^eta[P] - (3/2) K^eta[P] ] ,

over `int2e_p1vxp1`, which SCREENS the nuclear term and removes about 38% of
it. alpha^2/4 is the prefactor of the PAULI MATRIX, not of the spin operator
sigma/2, and the spin factors below carry the 2 that follows from that.

The array carried here is REAL AND ANTISYMMETRIC: it is the imaginary part of a
Hermitian operator, and the i lives in the spin algebra below.

THE DENSITY is the UNRELAXED interstate transition density: products of the
Casida amplitudes, with no orbital relaxation. That is the approximation every
published TD-DFT spin-orbit number carries, so it is also the consistent choice
for comparing against them.

WHAT COMES OUT is the rotational invariant

    |V|^2 = sum_M |<S_I|H_SO|T_J,M>|^2 = T_x^2 + T_y^2 + T_z^2 ,

which is what the golden rule wants (the sum over the three degenerate triplet
sublevels) and which, being a rotational invariant of a real vector, is free of
the phase convention the literature disagrees about for the M = +-1 pair. The
per-sublevel elements are available through `sublevel_elements`. `photophysics/rates.py` is
handed |V|, not a rate: it averages a crossing out of a triplet over the three
thermalized initial sublevels (|V|^2 / 3; Bredas 2017 keeps the sum).
"""
import copy

import numpy as np
from pyscf.data import nist

from src.Base.numerics.constants import (HEAVY_ATOM_Z, QDPT_HERMITICITY_TOL,
                                         SOC_MANIFOLD_CONV_TOL,
                                         SOC_OPERATOR_FD_STEP,
                                         SOC_OPERATOR_RICHARDSON_FLOOR,
                                         SOC_OPERATOR_RICHARDSON_FLOOR_X2C,
                                         SOC_OPERATOR_RICHARDSON_STEP,
                                         SOC_OPERATOR_RICHARDSON_STEP_X2C)
from src.Base.utils.finite_difference import central_differences
from src.Base.geometry.geometry import molecule_at
from src.Base.utils.parallel.mpi_grid import lockstep
from src.Base.numerics.numerics import (Numerics, Stamped, numerics_identity,
                                        require_one_stamp)
from src.Base.utils.linear_algebra.diagonalization import diagonalize_matrix
from src.Base.orbital_spaces import get_occ_virt_indices
from src.SingleReference.LinearResponse.davidson import (
    davidson_flags, solve_casida_davidson)
from src.SingleReference.BSE.solve import solve_bse_isdf
from src.SingleReference.LinearResponse.linear_response import (
    LinearResponseSolver, check_normalization)
from src.Base.pyscf.x2c_spin_orbit import one_electron_term
from src.Base.pyscf.spin_orbit_mean_field import (TWO_ELECTRON_TERMS,
                                                  mean_field_term)
from src.Base.numerics.constants import EXCITED_SPIN_FACTOR, GROUND_SPIN_FACTOR

# alpha^2/4, the Breit-Pauli prefactor of the PAULI MATRIX: H_SO =
# (alpha^2/2) (r x p).s with s = sigma/2 is (alpha^2/4) (r x p).sigma. So the
# array this scales is the coefficient of sigma, not of s, and the spin factors
# below carry the 2 -- gated element-wise against pySCF's two-component
# operator, where reading it as the coefficient of s halves every element.
SOC_PREFACTOR = nist.ALPHA ** 2 / 4


def koseki_charge(z):
    """Koseki effective nuclear charge for a one-electron-only SOC operator.

    Transcribed from `pyscf/properties` `prop/zfs/uhf.py`, which cites
    J. Phys. Chem. 96, 10768; 99, 12764; J. Phys. Chem. A 102, 10430. It is an
    alternative to computing the two-electron term at all, and is offered only
    because `int2e_p1vxp1` is nao^4 x 3 and eventually stops being affordable;
    `two_electron='amfi'` is the better answer to that and is the reason this
    stays a fallback rather than a default.
    """
    if z <= 2:
        return float(z)
    if z <= 10:
        return z * (.3 + z * .05)
    if z <= 18:
        return z * (1.05 - z * .0125)
    if z <= 30:
        return z * (0.385 + 0.025 * (z - 20))
    if z < 48:
        return z * (4.680 + 0.060 * (z - 38))
    return float(z)


def x2c_one_electron(mol):
    """(3, nao, nao) one-electron spin-orbit operator from the exact
    two-component Hamiltonian, Hartree.

    The SOC remainder of the X2C core Hamiltonian is i sum_eta h^eta sigma^eta
    in the spin-orbital basis; spin-major, its alpha-alpha block is i h_z and
    its alpha-beta block i h_x + h_y, which resolves the three real
    antisymmetric spatial components. `int1e_pnucxp` is only the leading term
    of this, so nothing here is scaled by SOC_PREFACTOR -- the X2C operator
    carries its own normalization, which is the reason to prefer it.

    PICTURE CHANGE: this operator belongs to the X2C-transformed picture, so it
    is consistent with a scalar-relativistic reference (`sfx2c1e`) and only
    approximately with a non-relativistic one. The mismatch is negligible for
    first-row atoms and is not for a 5d metal.

    Built once over the ranks, the same bits on every rank
    (`Base.pyscf.x2c_spin_orbit`). Collective under ranks (`current_comm()`);
    serial where there is none.
    """
    return one_electron_term(mol)


def one_electron_operator(mol, one_electron):
    """(3, nao, nao) the one-electron term of `soc_operator`: 'x2c',
    'breit-pauli' or 'koseki' (there)."""
    if one_electron == 'koseki':
        h1 = np.zeros((3, mol.nao_nr(), mol.nao_nr()))
        for ia in range(mol.natm):
            with mol.with_rinv_origin(mol.atom_coord(ia)):
                h1 -= koseki_charge(mol.atom_charge(ia)) * \
                    mol.intor_asymmetric('int1e_prinvxp', 3)
        return h1 * SOC_PREFACTOR
    if one_electron == 'x2c':
        return x2c_one_electron(mol)
    if one_electron == 'breit-pauli':
        return mol.intor_asymmetric('int1e_pnucxp', 3) * SOC_PREFACTOR
    raise ValueError(f"one_electron={one_electron!r}: 'x2c', "
                     f"'breit-pauli' or 'koseki'")


def soc_operator(mol, dm=None, *, two_electron, one_electron, auxbasis=None):
    """(3, nao, nao) real antisymmetric spin-orbit operator, Hartree.

    dm: the ground-state AO density the mean field is built at. Required
        unless two_electron is None.
    one_electron: 'x2c' (the exact two-component operator, which carries its
        own normalization), 'breit-pauli' (`int1e_pnucxp` scaled by alpha^2/4,
        its leading term; the two differ by 0.17% on formaldehyde and by more
        as Z rises), or 'koseki' (effective nuclear charges, which absorb the
        screening INTO the one-electron term and therefore take
        two_electron=None and need no density).
    two_electron: 'somf' (Neese Eq. 19, J - 3/2 K, exact two-electron
        integrals), 'ri-somf' (the same operator with its density side
        fitted in `auxbasis`: nao^2 naux three-centre integrals in place of
        the nao^4 pass, divided over the ranks), 'amfi' (one-centre blocks
        only), or None (the one-electron operator alone, for diagnostics only
        -- it overestimates by about 38%, which is what the two-electron term
        screens away).
    auxbasis: the fitting basis of 'ri-somf', None its orbital basis's
        JK-fitting set (`mean_field_term`).
    """
    if two_electron == 'koseki':
        raise ValueError(
            "two_electron='koseki' names a ONE-electron approximation: it "
            "replaces the nuclear term with effective charges rather than "
            "adding a mean-field term to it. Pass one_electron='koseki', "
            "two_electron=None.")
    if one_electron == 'koseki':
        if two_electron is not None:
            raise ValueError(
                f"one_electron='koseki' already carries the two-electron "
                f"screening inside its effective charges, so "
                f"two_electron={two_electron!r} would count it twice. Pass "
                f"two_electron=None.")
        return one_electron_operator(mol, one_electron)
    h1 = one_electron_operator(mol, one_electron)
    if two_electron is None:
        return h1
    if dm is None:
        raise ValueError(f"two_electron={two_electron!r} is a MEAN-FIELD "
                         f"reduction and needs the ground-state density; pass "
                         f"dm=mf.make_rdm1(). Only two_electron=None and "
                         f"one_electron='koseki' do not.")
    if two_electron not in TWO_ELECTRON_TERMS:
        raise ValueError(f"two_electron={two_electron!r}: one of "
                         f"{TWO_ELECTRON_TERMS} or None")
    # the mean-field term stays Breit-Pauli whichever one-electron operator
    # is used, which is the standard x2c-plus-mean-field compromise; it is
    # built once over the ranks, the same bits on every rank
    return h1 + mean_field_term(mol, dm, two_electron,
                                auxbasis=auxbasis) * SOC_PREFACTOR


def soc_operator_mo(mf, mol=None, *, two_electron, one_electron,
                    auxbasis=None):
    """(3, nmo, nmo) spin-orbit operator in the mean field's orbital basis
    (`soc_operator`'s terms; a run passes `declared_operator(numerics)`).

    Built once per geometry; every root pair then costs two small contractions.
    """
    mol = mf.mol if mol is None else mol
    if (one_electron == 'x2c' and getattr(mf, 'with_x2c', None) is None
            and (mol.atom_charges() > HEAVY_ATOM_Z).any()):
        raise ValueError(
            'the X2C spin-orbit operator is asked of a mean field that is not '
            'scalar-relativistic, and this molecule carries an element '
            'heavier than Kr: the two are in different pictures. Build the '
            'reference with .x2c() (or sfx2c1e), or pass '
            "one_electron='breit-pauli'.")
    h_ao = soc_operator(mol, mf.make_rdm1(), two_electron=two_electron,
                        one_electron=one_electron, auxbasis=auxbasis)
    mo = np.asarray(mf.mo_coeff)
    return np.einsum('xpq,pi,qj->xij', h_ao, mo, mo, optimize=True)


def _blocks(h_mo, nocc):
    """(h_oo, h_vv, h_ov) of the spin-orbit operator, the only pieces used."""
    norb = np.asarray(h_mo).shape[-1]
    occ, virt = get_occ_virt_indices(np.zeros(norb), nocc)
    return (h_mo[:, occ[:, None], occ[None, :]],
            h_mo[:, virt[:, None], virt[None, :]],
            h_mo[:, occ[:, None], virt[None, :]])


def interstate_element(h_mo, nocc, xs, xt, ys=None, yt=None):
    """T_eta = Tr[h_SO^eta . gamma^IJ], the (3,) real vector, for ONE root pair.

        gamma_ji = - sum_a (X^S_ia X^T_ja + Y^S_ia Y^T_ja)     occupied block
        gamma_ab = + sum_i (X^S_ia X^T_ib + Y^S_ia Y^T_ib)     virtual block

    the interstate generalization of the unrelaxed excited-state difference
    density. The diagonal needs no masking: h_SO is antisymmetric, so h_ii and
    h_aa vanish identically and the i = j, a = b terms cost nothing.

    Outside the Tamm-Dancoff approximation this (XX + YY) form is a choice.
    PySOC instead contracts (X + Y), which is the transition-moment
    normalization rather than the density one; Holzer names exactly that as one
    of the two things previous TD-DFT implementations get wrong.

    xs, xt, ys, yt are single roots, shape (nocc, nvir) or flat (n_ov,).
    """
    h_oo, h_vv, _ = _blocks(np.asarray(h_mo), nocc)
    xs, xt = np.reshape(xs, (nocc, -1)), np.reshape(xt, (nocc, -1))
    ys = np.zeros_like(xs) if ys is None else np.reshape(ys, (nocc, -1))
    yt = np.zeros_like(xt) if yt is None else np.reshape(yt, (nocc, -1))
    return (-np.einsum('xji,ia,ja->x', h_oo, xs, xt, optimize=True)
            - np.einsum('xji,ia,ja->x', h_oo, ys, yt, optimize=True)
            + np.einsum('xab,ia,ib->x', h_vv, xs, xt, optimize=True)
            + np.einsum('xab,ia,ib->x', h_vv, ys, yt, optimize=True))


def ground_state_element(h_mo, nocc, xt, yt=None):
    """T_eta between the ground state and one triplet root, (3,) real.

    Only the occupied-virtual block, and (X - Y) rather than (X + Y): the
    spatial part of h_SO is real antisymmetric, the same class as the magnetic
    dipole and the velocity operator, whose ground-to-excited moments take the
    minus combination. (`oscillator_strengths` takes the plus combination for
    the electric dipole, which is symmetric -- the contrast is the point.)
    """
    _, _, h_ov = _blocks(np.asarray(h_mo), nocc)
    xt = np.reshape(xt, (nocc, -1))
    yt = np.zeros_like(xt) if yt is None else np.reshape(yt, (nocc, -1))
    return np.einsum('xia,ia->x', h_ov, xt - yt, optimize=True)


def sublevel_elements(t_vec, spin_factor):
    """(3,) complex <S|H_SO|T,M> for M = -1, 0, +1.

        M = 0    :  c T_z
        M = +-1  :  -+ (c/sqrt 2) (T_x -+ i T_y)

    The overall i of the Hermitian operator is carried here, since h_SO is the
    IMAGINARY part of it. The relative phase of the M = +-1 pair is convention;
    `coupling` below, which is what the rate is given, does not depend on it.
    """
    tx, ty, tz = (complex(v) for v in t_vec)
    c = spin_factor
    return 1j * np.array([+(c / np.sqrt(2.0)) * (tx + 1j * ty),
                          c * tz,
                          -(c / np.sqrt(2.0)) * (tx - 1j * ty)], complex)


def coupling(t_vec, spin_factor):
    """|V| = sqrt(sum_M |<S|H_SO|T,M>|^2) in Hartree -- what `photophysics/rates.py` takes.

    A rotational invariant of a real three-vector, so no phase convention and
    no molecular orientation can move it.
    """
    return float(spin_factor * np.linalg.norm(np.asarray(t_vec, float)))


def interstate_vectors(h_mo, nocc, x_s, y_s, x_t, y_t):
    """(n_s, n_t, 3) `interstate_element` of every singlet-triplet root
    pair, before the spin factor. X, Y are the solver's (n_ov, nroots)
    arrays; Y None is Tamm-Dancoff."""
    out = np.zeros((x_s.shape[1], x_t.shape[1], 3))
    for i in range(x_s.shape[1]):
        for j in range(x_t.shape[1]):
            out[i, j] = interstate_element(
                h_mo, nocc, x_s[:, i], x_t[:, j],
                None if y_s is None else y_s[:, i],
                None if y_t is None else y_t[:, j])
    return out


def soc_vectors(h_mo, nocc, singlet, triplet):
    """The spin-factored real T_eta = <S|H_SO^eta|T> (Hartree) whose norm is
    the spin-orbit coupling (`coupling`), the one place the spin factor is
    applied to a vector: singlet (X, Y) of the singlet roots, or None for the
    ground state (GROUND_SPIN_FACTOR); triplet (X, Y) of the triplet roots
    (EXCITED_SPIN_FACTOR between excited states). One root of each, as
    vectors, gives (3,) (`interstate_element`, `ground_state_element`);
    roots as the solver's (n_ov, nroots) columns give (n_s, n_t, 3)
    (`interstate_vectors`). Y None is Tamm-Dancoff."""
    xt, yt = triplet
    if singlet is None:
        xt, yt = (None if a is None else np.asarray(a, float).ravel()
                  for a in (xt, yt))
        return GROUND_SPIN_FACTOR * ground_state_element(h_mo, nocc, xt, yt)
    xs, ys = singlet
    if np.ndim(xs) == 2:
        return interstate_vectors(h_mo, nocc, xs, ys, xt, yt) * EXCITED_SPIN_FACTOR
    xs, ys, xt, yt = (None if a is None else np.asarray(a, float).ravel()
                      for a in (xs, ys, xt, yt))
    return EXCITED_SPIN_FACTOR * interstate_element(h_mo, nocc, xs, xt, ys, yt)


def element_weight(nocc, xs, xt):
    """(norb, norb) G with <S|H_SO^eta|T> = sum_pq G_pq h^eta_pq between two
    Tamm-Dancoff roots, xs and xt (n_ov,) or (nocc, nvir): the spin factor
    and the signs of `interstate_element` in one matrix, nonzero on the
    occupied-occupied and virtual-virtual blocks only."""
    xs = np.reshape(np.asarray(xs, float), (nocc, -1))
    xt = np.reshape(np.asarray(xt, float), (nocc, -1))
    norb = nocc + xs.shape[1]
    g = np.zeros((norb, norb))
    g[:nocc, :nocc] = -xt @ xs.T
    g[nocc:, nocc:] = xs.T @ xt
    return EXCITED_SPIN_FACTOR * g


def element_rhs(h_mo, nocc, xs, xt):
    """((3, n_ov), (3, n_ov)): d<S|H_SO^eta|T>/dX_S and d<S|H_SO^eta|T>/dX_T
    of two Tamm-Dancoff roots at a fixed operator (`soc_vectors`), so that
    the element is either one dotted with its root."""
    h_oo, h_vv, _ = _blocks(np.asarray(h_mo), nocc)
    xs = np.reshape(np.asarray(xs, float), (nocc, -1))
    xt = np.reshape(np.asarray(xt, float), (nocc, -1))
    b_s = (-np.einsum('xji,ja->xia', h_oo, xt, optimize=True)
           + np.einsum('xab,ib->xia', h_vv, xt, optimize=True))
    b_t = (-np.einsum('xji,ia->xja', h_oo, xs, optimize=True)
           + np.einsum('xab,ia->xib', h_vv, xs, optimize=True))
    return (EXCITED_SPIN_FACTOR * b_s.reshape(3, -1),
            EXCITED_SPIN_FACTOR * b_t.reshape(3, -1))


def operator_derivative(mol, dm, P, term, step=SOC_OPERATOR_FD_STEP):
    """(natm, 3, 3) sum_mn P_mn dh^eta_mn/dR_{A,x} of the AO spin-orbit
    operator `term` (`declared_operator`) at the fixed AO density dm:
    central differences, each build shared over the current ranks as
    `soc_operator` shares it; a collective."""
    coords = mol.atom_coords()

    def contracted(job):
        k, sign = job
        c = coords.copy()
        c[divmod(k, 3)] += sign * step
        return np.einsum('xmn,mn->x', soc_operator(molecule_at(mol, c), dm, **term), P)

    slopes, _ = central_differences(contracted, range(3 * mol.natm), step,
                                    signs=(1.0, -1.0))
    return lockstep(np.array(slopes).reshape(mol.natm, 3, 3))


def operator_steps(term, numerics):
    """{'one_electron': (step, floor), 'two_electron': (step, floor) or
    None} of `richardson_operator_derivative` for the operator `term`, the
    steps (Bohr) the run's `numerics` names (`PropertiesNumerics`
    soc_operator_step*: the X2C one-electron term on its own) and the
    relative floor measured at each default step (None at a step named
    otherwise, which nothing measured)."""
    p = numerics.properties
    x2c = term['one_electron'] == 'x2c'
    one = p.soc_operator_step_x2c if x2c else p.soc_operator_step
    floor_one = ((SOC_OPERATOR_RICHARDSON_FLOOR_X2C
                  if one == SOC_OPERATOR_RICHARDSON_STEP_X2C else None) if x2c else
                 (SOC_OPERATOR_RICHARDSON_FLOOR
                  if one == SOC_OPERATOR_RICHARDSON_STEP else None))
    two = None
    if term['two_electron'] is not None:
        two = (p.soc_operator_step,
               SOC_OPERATOR_RICHARDSON_FLOOR
               if p.soc_operator_step == SOC_OPERATOR_RICHARDSON_STEP else None)
    return {'one_electron': (one, floor_one), 'two_electron': two}


def richardson_operator_derivative(mol, dm, weights, term, numerics):
    """({'one_electron': (nw, natm, 3, 3), 'two_electron': ... or None},
    numerics record): sum_mn W_mn dh^eta_mn/dR_{A,x} of each term of the AO
    spin-orbit operator `term` at the fixed AO density dm, for each AO weight
    of `weights` (nw, nao, nao), every weight off the same builds.

    Each term is differenced apart, Richardson over (h, 2h) on the step the
    run's `numerics` names for it (`operator_steps`): (4 D(h) - D(2h)) / 3,
    D the central difference, an error O(h^4). This is the one piece of the
    element's derivative that is not analytic: neither the X2C one-electron
    operator nor the two-electron spin-orbit integrals have nuclear
    derivative integrals here. Each build is shared over the current ranks
    as `soc_operator` shares it; a collective.

    The record: per term {'term', 'step_bohr', 'richardson_steps_bohr'
    (h, 2h), 'floor_relative' (the measured scatter at that step, None at a
    step not measured)}, None for an operator without that term."""
    steps = operator_steps(term, numerics)
    w = np.asarray(weights, float)
    coords = mol.atom_coords()
    natm = mol.natm

    def build(part, m):
        if part == 'one_electron':
            return one_electron_operator(m, term['one_electron'])
        return mean_field_term(m, dm, term['two_electron'],
                               auxbasis=term['auxbasis']) * SOC_PREFACTOR

    out, record = {}, {}
    for part, held in steps.items():
        if held is None:
            out[part] = record[part] = None
            continue
        h, floor = held
        d = {}
        for scale in (1.0, 2.0):
            def contracted(job, part=part, delta=scale * h):
                k, sign = job
                c = coords.copy()
                c[divmod(k, 3)] += sign * delta
                return np.einsum('xmn,wmn->wx', build(part, molecule_at(mol, c)), w,
                                 optimize=True)

            slopes, _ = central_differences(contracted, range(3 * natm),
                                            scale * h, signs=(1.0, -1.0))
            d[scale] = np.array(slopes)           # (3 natm, nw, 3)
        rich = (4.0 * d[1.0] - d[2.0]) / 3.0
        out[part] = lockstep(np.moveaxis(rich.reshape(natm, 3, w.shape[0], 3), 2, 0))
        record[part] = {'term': term[part], 'step_bohr': h,
                        'richardson_steps_bohr': [h, 2.0 * h],
                        'floor_relative': floor}
    return out, record


def density_vector(h_mo, gamma):
    """T_eta = sum_pq h^eta_pq gamma_pq, the (3,) real vector of one SPIN
    transition density gamma_pq = <S|a^dag_pa a_qa - a^dag_pb a_qb|T, M = 0>
    (alpha minus beta of the Ms = 0 component; S a singlet or the ground
    state), both in the MO basis of h_mo. Its norm is the coupling |V|
    (Hartree) with no spin factor: the Ms = 0 component meets sigma_z alone,
    and the two other sublevels follow from the same three numbers
    (`sublevel_elements` with spin factor 1). The Casida elements above read
    the amplitudes instead, which between two excited states ARE this
    density (EXCITED_SPIN_FACTOR 1) and for the ground state are it over
    sqrt 2 (GROUND_SPIN_FACTOR). Any method that supplies the density, of
    any order and with or without relaxation, takes this route."""
    return np.einsum('xpq,pq->x', np.asarray(h_mo, float),
                     np.asarray(gamma, float), optimize=True)


def socme_table_from_densities(h_mo, ground, pairs):
    """(n_singlet + 1, n_triplet) table of |<S_I|H_SO|T_J>| in Hartree from
    spin transition densities (`density_vector`), row 0 the ground state:
    ground[j] = gamma^(0, T_j), pairs[i][j] = gamma^(S_i, T_j), each in the
    MO basis of h_mo."""
    n_t = len(ground)
    out = np.zeros((len(pairs) + 1, n_t))
    for j in range(n_t):
        out[0, j] = np.linalg.norm(density_vector(h_mo, ground[j]))
        for i, row in enumerate(pairs):
            out[i + 1, j] = np.linalg.norm(density_vector(h_mo, row[j]))
    return out


def slope_from_squares(v2_plus, v2_minus, v2_centre, dq):
    """|dV/dq| from V^2 at +dq, -dq and the centre:

        |dV/dq|^2 = (V(+dq)^2 + V(-dq)^2 - 2 V(0)^2) / (2 dq^2)

    exact for V linear in q, Condon term included. |V| is a norm and passes
    through zero linearly for a forbidden pair, so a central difference of
    the modulus is identically zero however large the slope; V^2 is smooth
    there."""
    dv2 = (v2_plus + v2_minus - 2.0 * v2_centre) / (2.0 * dq ** 2)
    return float(np.sqrt(max(0.0, dv2)))


def socme_table(h_mo, nocc, x_s, y_s, x_t, y_t, nroots=None):
    """(n_singlet + 1, n_triplet) table of |<S_I|H_SO|T_J>| in Hartree.

    Row 0 is the ground state. X, Y are the solver's own (n_ov, nroots) arrays,
    from ANY of the BSE routes; `nroots` truncates both manifolds.
    """
    x_s, y_s = check_normalization(x_s, y_s)
    x_t, y_t = check_normalization(x_t, y_t)
    n_s = x_s.shape[1] if nroots is None else min(nroots, x_s.shape[1])
    n_t = x_t.shape[1] if nroots is None else min(nroots, x_t.shape[1])
    out = np.zeros((n_s + 1, n_t))
    pairs = interstate_vectors(h_mo, nocc, x_s[:, :n_s], y_s[:, :n_s],
                               x_t[:, :n_t], y_t[:, :n_t])
    for j in range(n_t):
        out[0, j] = coupling(
            ground_state_element(h_mo, nocc, x_t[:, j], y_t[:, j]),
            GROUND_SPIN_FACTOR)
        for i in range(n_s):
            out[i + 1, j] = coupling(pairs[i, j], EXCITED_SPIN_FACTOR)
    return out


def qdpt_hamiltonian(h_mo, nocc, omega_s, x_s, y_s, omega_t, x_t, y_t,
                     nroots=None):
    """The effective relativistic Hamiltonian H_rel = H_0 + H_SOC, complex Hermitian.

    Basis, in order: the ground state, then the singlet roots, then each triplet
    root as its three sublevels M = -1, 0, +1. H_0 is diagonal in the excitation
    energies with the three sublevels still degenerate; H_SOC fills the
    singlet-triplet blocks.

    The singlet-singlet block is zero by Wigner-Eckart -- H_SO is a rank-one
    spin tensor and cannot connect two spin-zero states. The triplet-triplet
    block is NOT zero; it is the zero-field-splitting-like term, it does not
    couple singlets to triplets at first order, and it is omitted here. That
    omission is visible in the spectrum as unsplit sublevels, not hidden.
    """
    x_s, y_s = check_normalization(x_s, y_s)
    x_t, y_t = check_normalization(x_t, y_t)
    n_s = x_s.shape[1] if nroots is None else min(nroots, x_s.shape[1])
    n_t = x_t.shape[1] if nroots is None else min(nroots, x_t.shape[1])
    dim = 1 + n_s + 3 * n_t
    h = np.zeros((dim, dim), complex)
    h[1:1 + n_s, 1:1 + n_s] = np.diag(np.asarray(omega_s, float)[:n_s])
    for j in range(n_t):
        k = 1 + n_s + 3 * j
        h[k:k + 3, k:k + 3] = np.eye(3) * float(omega_t[j])
        h[0, k:k + 3] = sublevel_elements(
            ground_state_element(h_mo, nocc, x_t[:, j], y_t[:, j]),
            GROUND_SPIN_FACTOR)
        for i in range(n_s):
            h[1 + i, k:k + 3] = sublevel_elements(
                interstate_element(h_mo, nocc, x_s[:, i], x_t[:, j],
                                   y_s[:, i], y_t[:, j]),
                EXCITED_SPIN_FACTOR)
    return h + h.conj().T - np.diag(np.diag(h))


def qdpt_spectrum(h_rel):
    """(energies, vectors) of H_rel, through the solver the Casida step uses.

    `diagonalize_matrix` is complex-Hermitian through scipy's `eigh` and picks
    up the distributed path above its own threshold; H_rel is a handful of
    states, so this is always the local solve, and reusing it is what keeps the
    module from carrying an eigensolver of its own.
    """
    h_rel = np.asarray(h_rel)
    hermiticity = float(abs(h_rel - h_rel.conj().T).max())
    if hermiticity > QDPT_HERMITICITY_TOL:
        raise ValueError(f'H_rel is not Hermitian to {hermiticity:.2e}; the '
                         f'spin-orbit blocks were assembled inconsistently')
    energies, vectors, _, _, _ = diagonalize_matrix(h_rel)
    return energies, vectors


def declared_operator(numerics):
    """{'two_electron', 'one_electron', 'auxbasis'}: the spin-orbit operator
    a run declares (`numerics.properties`), as the keywords of
    `soc_operator(_mo)` and as the records it enters name it ('soc_term'; a
    record without one holds the exact SOMF with X2C, the pass before the
    declaration existed)."""
    p = numerics.properties
    return {'two_electron': p.soc_two_electron,
            'one_electron': p.soc_one_electron, 'auxbasis': p.soc_auxbasis}


def spin_orbit_couplings(mf, mol, nocc, singlet, triplet, nroots=None, *,
                         numerics):
    """|<S_I|H_SO|T_J>| for a singlet and a triplet manifold of the SAME geometry.

    The one-call entry, and the only one a caller normally needs:

        singlet, triplet = isdf_manifolds(mf, mol, nocc)
        out = spin_orbit_couplings(mf, mol, nocc, singlet, triplet,
                                   numerics=numerics)
        k = marcus_levich_jortner_rate(out['socme'][1, 0], ...)

    or, with the manifolds already in hand from any other route,

        out = spin_orbit_couplings(mf, mol, nocc, (om_s, X_s, Y_s),
                                   (om_t, X_t, Y_t), numerics=numerics)

    `singlet` and `triplet` are (omega, X, Y) triples exactly as any solver in
    the repo returns them -- Davidson or dense, ISDF or DF or full ERIs, gas
    phase or solvated. Y may be None for a Tamm-Dancoff run.

    Two manifolds stamped with different numerics are refused
    (`NumericsMismatch`): a coupling of the vectors of two Casida matrices
    built on different grids or tolerances is not a matrix element of either.
    A plain triple carries no stamp and is taken as it is. The operator is the
    one `numerics` declares (`declared_operator`).

    Returns a dict: 'socme' the (n_s + 1, n_t) table in Hartree with the ground
    state in row 0, 'h_mo' the operator, 'soc_term' its declaration
    (`declared_operator`), 'h_rel' the effective relativistic
    Hamiltonian, the two energy arrays and, for manifolds that name them
    (`isdf_manifolds`), 'davidson_flags' {spin: the roots their Davidson left
    unconverged or unconfirmed, `davidson_flags`}, empty when clean.
    """
    require_one_stamp((singlet, triplet), 'spin-orbit coupling')
    om_s, x_s, y_s = singlet
    om_t, x_t, y_t = triplet
    term = declared_operator(numerics)
    h_mo = soc_operator_mo(mf, mol, **term)
    return {'socme': socme_table(h_mo, nocc, x_s, y_s, x_t, y_t, nroots),
            'h_mo': h_mo, 'soc_term': term,
            'h_rel': qdpt_hamiltonian(h_mo, nocc, om_s, x_s, y_s,
                                      om_t, x_t, y_t, nroots),
            'omega_singlet': np.asarray(om_s, float),
            'omega_triplet': np.asarray(om_t, float),
            'davidson_flags': {
                spin: flags for spin, flags in (
                    ('singlet', getattr(singlet, 'davidson_flags', None)),
                    ('triplet', getattr(triplet, 'davidson_flags', None)))
                if flags}}


def isdf_manifolds(mf, mol, nocc, numerics=None, **kwargs):
    """((omega, X, Y) singlet, (omega, X, Y) triplet) from ONE GW and ONE W.

    The adapter for the ISDF matrix-free route. `solve_bse_isdf` is
    singlet-only -- it takes no `spin` -- but it returns the quasiparticle
    energies, the separable factors and W in `info`, and the Davidson driver
    underneath it does take `spin`. So the triplet manifold costs one more
    Davidson and no second GW, and neither driver needs a line changed.

    A triplet BSE is where a singlet/triplet-unstable reference shows up. The
    dense route refuses such a case by name; the Davidson does not probe, so a
    triplet root that comes back below its own Tamm-Dancoff value is the signal
    to re-run with the TDA form rather than to trust the number.

    numerics: the Davidson's choices (`BSENumerics`) for both manifolds;
    None derives the defaults at SOC_MANIFOLD_CONV_TOL, looser than the
    gradient chains' because a coupling contracts the whole vector.
    """
    if numerics is None:
        numerics = Numerics().derive(
            'a spin-orbit coupling contracts the whole vector, which averages '
            'its residual down', bse={'conv_tol': SOC_MANIFOLD_CONV_TOL})
    om_s, x_s, y_s, info = solve_bse_isdf(mf, mol, nocc, numerics=numerics,
                                          **kwargs)
    lr = LinearResponseSolver(info['eps'], spin_mode='restricted')
    timings = {}
    om_t, x_t, y_t = solve_casida_davidson(
        lr, nocc, numerics=numerics, polarizability='BSE',
        W_aux=info['W_aux'], isdf_factors=info['factors'], spin='triplet',
        timings=timings)
    stamp = info['numerics_identity']
    singlet = Stamped((om_s, x_s, y_s), stamp)
    triplet = Stamped((om_t, x_t, y_t), stamp)
    # roots left unconverged are kept as solved, warned about and named here,
    # where `spin_orbit_couplings` copies them
    singlet.davidson_flags = info['davidson_flags']
    triplet.davidson_flags = davidson_flags(timings)
    return singlet, triplet


def chain_manifolds(chain, mol=None, mf=None, evaluation=None):
    """((omega, X, Y) singlet, (omega, X, Y) triplet) from ONE GW and ONE W.

    evaluation: a `StateEvaluation` holding both spectra
    (`StateManifold.evaluate` with a target of each spin); its spectra are
    returned as they are and nothing is evaluated.

    The adapter for `ExcitedStateChain`, whose spin channel is fixed at
    construction. `shared_forward` computes the quasiparticle set and the screening
    BEFORE the Casida step, and only the Casida step reads `chain.spin` -- so
    both manifolds come off a single pass, and neither the GW code nor the
    chain needs a line changed. The spin-flipped copy is shallow on purpose: it
    shares the mean field, the grids and every setting, and differs in exactly
    the one attribute that selects the kernel.

    The gate asserts these roots equal an
    independently constructed chain's. This varies SPIN, where `StateManifold`
    varies the root off one forward pass; the two fold together the day an
    interstate quantity needs both axes at once.
    """
    if evaluation is not None:
        missing = [s for s in ('singlet', 'triplet')
                   if s not in evaluation.spectrum]
        if missing:
            raise ValueError(f'the evaluation solved no {" or ".join(missing)} '
                             f'spectrum; give it a target of each spin')
        return evaluation.spectrum['singlet'], evaluation.spectrum['triplet']
    mol, mf = chain.mean_field(mol, mf)
    shared, sol_a = chain.follower.forward(mol, mf)
    other = copy.copy(chain)
    other.spin = 'triplet' if chain.spin == 'singlet' else 'singlet'
    # the other spin on the same quasiparticle Hamiltonian, where there is one
    sol_b = other.follower.solve_casida(shared, warm=False)
    stamp = numerics_identity(chain)
    a = Stamped((sol_a.omega, sol_a.x, sol_a.y), stamp)
    b = Stamped((sol_b.omega, sol_b.x, sol_b.y), stamp)
    return (a, b) if chain.spin == 'singlet' else (b, a)
