"""Infrared intensities and vibrational circular dichroism: the atomic polar
tensor, the atomic axial tensor and the rotational strength of every normal mode.

    P_ab(A) = d mu_b / d R_Aa                                polar tensor
    M_ab(A) = <d Psi/d R_Aa | d Psi/d B_b> + nuclei          axial tensor
    D_k = |P.S_k|^2 / (2 w_k),   R_k = (P.S_k).(Im M.S_k)    mode k

with S_k the Cartesian displacement of mode k for a unit step in its
mass-weighted coordinate. The axial tensor is the magnetic-field perturbation
theory of Stephens, J. Phys. Chem. 89, 748 (1985): for a determinant

    Im I_ab(A) = 2 sum_ia Q^b_ia K_ia ,   K_ia = <a | d i / d R_Aa> ,

K the nuclear response of the mean field and Q^b the magnetic response, which
any pair operator supplies (`LinearResponse.pair_response`): the mean field's
own, time-dependent Hartree-Fock's or the BSE's. An unrestricted reference has a
sum over the pairs of either spin in place of the factor 2.

At a vibrational frequency w the same response carries what a low-lying
excited state lends the band (Nafie, J. Phys. Chem. A 108, 7222 (2004)): the
static sum over states changes 1/O_n into O_n / (O_n^2 - w^2) in the axial
tensor, and the electronic polar tensor gains w^2 / (O_n^2 - w^2) of each
state's share. Both come from one solve per direction and frequency
(`TensorResponse.at`), no state being selected. The enhancement by a state a few
thousand wavenumbers up depends on its energy to about 0.02 eV, so that energy
can be set by hand, to the measured one, as Sapova et al. do (Angew. Chem. Int.
Ed. 65, e17979): `TensorResponse(states=FittedStates(omega, X, Y, fitted))`.
Its couplings, its electric moment and its magnetic moment about one centre stay
as computed. Its momentum is the electric moment times the new energy, without
which every nucleus would see another magnetic moment of the same state.

THE ORIGIN. Each nucleus takes its own position as the origin of its electronic
axial tensor, and the tensor is carried to the common origin with the
length-form polar tensor (distributed origins, Stephens, J. Phys. Chem. 91,
1712 (1987)). The rotational strengths then do not depend on where the molecule
sits, in any basis. The velocity-form polar tensor of the same magnetic response
is reported beside them: summed over the nuclei it is the molecule's charge in a
complete basis if the response keeps the relation between position and velocity
that makes a magnetic property independent of the origin
(`VibrationalTensors.velocity_charge`).

GROUND STATES. `TensorResponse` puts any response on the mean field's nuclear
motion. `direct_rpa_tensors` are the derivatives of the direct-RPA energy itself;
`VibrationalTensors.with_enhancement` adds the low-lying states of another
response to them.

Atomic units; the field B carries the 1/c.
"""
from dataclasses import dataclass

import numpy as np
from pyscf.scf import hf as pyscf_hf
from pyscf.scf import uhf as pyscf_uhf

from src.Base.factorization.isdf_jk import exchange_realization
from src.Base.numerics.constants import (DIPOLE_STRENGTH_CGS,
                                         INFRARED_KM_PER_MOL,
                                         ROTATIONAL_STRENGTH_CGS)
from src.Base.pyscf import cphf
from src.Base.pyscf.pyscf_interface import noccs_of, rsh_split
from src.gradients.orbital_tangents import MOTangents, density_tangent
from src.gradients.rpa.magnetic_curvature import MagneticGround
from src.SingleReference.BSE.unrestricted_response import (
    UnrestrictedMeanFieldPairs)
from src.SingleReference.LinearResponse.pair_response import (
    LEVI_CIVITA, MeanFieldPairs, field_operators, gauge_corrected, pairs_of,
    solve_pairs)


@dataclass(eq=False)
class NuclearResponse:
    """The mean field's response to its nuclei: K (natm, 3, *pairs), the
    occupied orbitals' derivative on the virtual ones, basis motion included,
    the pairs (nocc, nvir) or both spins' in one vector (`pair_response`),
    and the static electric polar tensor (natm, 3, 3), nuclei included."""

    overlap: np.ndarray
    polar: np.ndarray


def basis_motion(mol):
    """(<m|d n>, <m|r_b|grad_a n>) in the atomic orbitals, (3, nao, nao) and
    (3, 3, nao, nao): the overlap with a ket function displaced with its
    nucleus along x, y, z, and the position's with its gradient."""
    ket = -mol.intor('int1e_ipovlp', comp=3).transpose(0, 2, 1)
    with mol.with_common_orig((0.0, 0.0, 0.0)):
        moment = mol.intor('int1e_irp', comp=9)
    return ket, moment.reshape(3, 3, mol.nao, mol.nao)


def nuclear_response(mf, numerics, tangents=None):
    """`NuclearResponse` of a mean field. tangents: the `MOTangents`
    of a Hessian on the same restricted mean field, whose solves are then
    shared. An unrestricted Kohn-Sham one takes pyscf's Fock derivatives,
    which hold the integration grid still
    (`refuse_unrestricted_mean_field`)."""
    if np.ndim(mf.mo_coeff) == 3:
        return _unrestricted_nuclear_response(mf, numerics)
    mol, C = mf.mol, np.asarray(mf.mo_coeff, float)
    nocc = mol.nelectron // 2
    if tangents is None:
        tangents = MOTangents(mf, None, numerics)
    U = np.asarray(tangents.rotations, float)
    D = mf.make_rdm1()
    ket, moment = basis_motion(mol)
    with mol.with_common_orig((0.0, 0.0, 0.0)):
        r = mol.intor_symmetric('int1e_r', comp=3)
    overlap = np.array(U[:, :, nocc:, :nocc]).transpose(0, 1, 3, 2)
    polar = np.zeros((mol.natm, 3, 3))
    for atom, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        # an AO moves with its nucleus: d/dR = -d/dr of the function
        overlap[atom] += np.einsum('ma,xmn,ni->xia', C[:, nocc:],
                                   ket[:, :, p0:p1], C[p0:p1, :nocc],
                                   optimize=True)
        basis = -2.0 * np.einsum('bamn,mn->ab', moment[:, :, :, p0:p1],
                                 D[:, p0:p1])
        for a in range(3):
            dD = density_tangent(C, U[atom, a], nocc)
            polar[atom, a] = -np.einsum('bmn,mn->b', r, dD) - basis[a]
        polar[atom] += mol.atom_charge(atom) * np.eye(3)
    return NuclearResponse(overlap=overlap, polar=polar)


def refuse_unrestricted_mean_field(mf, what):
    """Refuse an unrestricted mean field whose Fock derivative pyscf's
    Hessian forms only in part: a continuum, a core Hamiltonian of its own, a
    meta-GGA or VV10 functional, interpolated exchange, the attenuated
    exchange of a density fit, or fewer orbitals than atomic ones."""
    ks = hasattr(mf, 'xc')
    fit = exchange_realization(mf)
    for refused, why in (
            (not isinstance(mf, pyscf_uhf.UHF), 'not a UHF or UKS object'),
            (getattr(mf, 'with_solvent', None) is not None, 'a continuum'),
            ('get_hcore' in vars(mf)
             or type(mf).get_hcore is not pyscf_hf.SCF.get_hcore,
             'a core Hamiltonian of its own'),
            (np.shape(mf.mo_coeff)[-1] != mf.mol.nao,
             'fewer orbitals than atomic ones'),
            (not np.isin(mf.mo_occ, (0.0, 1.0)).all(),
             'fractional occupations'),
            (ks and mf._numint._xc_type(mf.xc) not in ('HF', 'LDA', 'GGA'),
             'a functional beyond LDA and GGA'),
            (ks and mf.do_nlc(), 'a VV10 kernel'),
            (fit == 'isdf', 'interpolated exchange'),
            (ks and fit == 'df' and rsh_split(mf)[0] != 0.0,
             'range-separated exchange on a density fit')):
        if refused:
            raise NotImplementedError(f'{what}: {why}, on an unrestricted '
                                      'reference')


def _unrestricted_nuclear_response(mf, numerics):
    refuse_unrestricted_mean_field(mf, 'nuclear_response')
    mol, eps = mf.mol, np.asarray(mf.mo_energy, float)
    operator = UnrestrictedMeanFieldPairs(mf)
    ket, moment = basis_motion(mol)
    with mol.with_common_orig((0.0, 0.0, 0.0)):
        r = mol.intor_symmetric('int1e_r', comp=3)
    hessian = mf.Hessian()
    if getattr(mf, 'with_df', None) is not None:
        hessian.auxbasis_response = 2        # the fit's whole response
    h1 = hessian.make_h1(mf.mo_coeff, mf.mo_occ)
    n, D = 3 * mol.natm, sum(mf.make_rdm1())
    ds = np.zeros((mol.natm, 3, mol.nao, mol.nao))
    for atom, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        ds[atom][:, :, p0:p1] = ket[:, :, p0:p1]
    motion = ds.reshape(n, mol.nao, mol.nao)
    ds = motion + motion.transpose(0, 2, 1)
    # the density's change through the overlap of the occupied orbitals
    occupied = [occ @ occ.T for occ, _ in operator.orbitals]
    fixed = np.array([-P @ ds @ P for P in occupied])
    response = np.asarray(operator.real(fixed)).reshape(fixed.shape)
    rhs, overlaps = [], []
    for s, (occ, vir) in enumerate(operator.orbitals):
        f = np.asarray(h1[s], float).reshape(ds.shape) + response[s]
        e = eps[s][:occ.shape[1]]
        rhs.append(-np.einsum('ma,xmn,ni->xia', vir, f, occ, optimize=True)
                   + np.einsum('ma,xmn,ni->xia', vir, ds, occ,
                               optimize=True) * e[None, :, None])
        overlaps.append(np.einsum('ma,xmn,ni->xia', vir, motion, occ,
                                  optimize=True))

    def coupling(z):
        return operator.sum_and_difference(z, z)[0] - operator.gaps * z

    U = cphf.solve_many(coupling, operator.gaps, operator.flat(rhs), numerics)
    dD = fixed.sum(axis=0)
    for u, (occ, vir), P in zip(operator.space.split(U), operator.orbitals,
                                occupied):
        half = np.einsum('ma,xia,ni->xmn', vir, u, occ, optimize=True)
        dD += half + half.transpose(0, 2, 1)
    polar = -np.einsum('bmn,xmn->xb', r, dD).reshape(mol.natm, 3, 3)
    for atom, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        polar[atom] += (2.0 * np.einsum('bamn,mn->ab', moment[..., p0:p1],
                                        D[:, p0:p1])
                        + mol.atom_charge(atom) * np.eye(3))
    K = U + operator.flat(overlaps)
    return NuclearResponse(overlap=K.reshape(mol.natm, 3, -1), polar=polar)


@dataclass(eq=False)
class VibrationalTensors:
    """The tensors at one frequency, (natm, 3, 3) each, nuclear direction
    first: `polar` (length form) and `axial`, Im M about the common origin
    from distributed origins, nuclei included; `velocity_polar` the
    velocity-form polar tensor of the same magnetic response, equal to `polar`
    in a complete basis for a gauge-consistent response; `flags` of the
    solves."""

    omega: float
    polar: np.ndarray
    axial: np.ndarray
    velocity_polar: np.ndarray
    flags: list

    def with_enhancement(self, response, omega):
        """These static tensors with what `response` (`TensorResponse`) adds
        between frequency zero and omega: a ground state's own tensors, and the
        low-lying excited states of another response."""
        at, static = response.at(omega), response.at()
        return VibrationalTensors(
            omega=float(omega), polar=self.polar + at.polar - static.polar,
            axial=self.axial + at.axial - static.axial,
            velocity_polar=(self.velocity_polar + at.velocity_polar
                            - static.velocity_polar),
            flags=self.flags + at.flags + static.flags)

    def velocity_charge(self):
        """The mean diagonal of the summed velocity-form polar tensor minus
        the molecule's charge as `polar` sums to it: zero in a complete basis
        for a gauge-consistent response."""
        return float(np.trace((self.velocity_polar - self.polar).sum(axis=0))
                     / 3.0)


def distributed_origins(mol, omega, polar, about_origin, linear, flags):
    """`VibrationalTensors` of a length-form polar tensor and the electronic
    axial tensors (natm, 3, 3) of the perturbations l / 2 about the common
    origin and grad / 2."""
    R = mol.atom_coords()
    axial = (about_origin
             - np.einsum('bcd,Ac,Aad->Aab', LEVI_CIVITA, R, linear)
             + 0.25 * np.einsum('bcd,Ac,Aad->Aab', LEVI_CIVITA, R, polar))
    velocity = 4.0 * linear + mol.atom_charges()[:, None, None] * np.eye(3)
    return VibrationalTensors(omega=float(omega), polar=polar, axial=axial,
                              velocity_polar=velocity, flags=flags)


class TensorResponse:
    """Polar and axial tensors of one mean field on one pair operator.

    operator: `pair_response.PairOperator`, default the mean field's own
    response; remainder: `pair_response.unscreened_remainder` of a
    quasiparticle Hamiltonian, whose own coupling to the field then enters the
    magnetic and the velocity perturbation; nuclear: `nuclear_response`;
    states: `pair_response.FittedStates` of that operator, whose enhancement
    reads the energies given there. The static tensors do not change; centre
    (Bohr): the point about which a fitted state keeps its magnetic moment,
    default the centre of mass, the metal's position for a transition within its
    d shell. It matters as far as the state has an electric moment."""

    def __init__(self, mf, numerics, operator=None, remainder=None,
                 nuclear=None, states=None, centre=None):
        self.mol, self.numerics = mf.mol, numerics
        unrestricted = np.ndim(mf.mo_coeff) == 3
        if operator is None:
            operator = (UnrestrictedMeanFieldPairs if unrestricted
                        else MeanFieldPairs)(mf)
        self.operator, self.states = operator, states
        if states is None and centre is not None:
            raise ValueError('TensorResponse: a centre without fitted states')
        if states is not None:
            states.check(operator)
        masses = mf.mol.atom_mass_list(isotope_avg=True)
        self.centre = (masses @ mf.mol.atom_coords() / masses.sum()
                       if centre is None else np.asarray(centre, float))
        #: electrons a pair stands for
        self.electrons = 1.0 if unrestricted else 2.0
        self.nuclear = (nuclear_response(mf, numerics) if nuclear is None
                        else nuclear)
        spins = (zip(mf.mo_coeff, noccs_of(mf), remainder or (None, None))
                 if unrestricted
                 else [(mf.mo_coeff, mf.mol.nelectron // 2, remainder)])
        blocks = []
        for C, nocc, rest in spins:
            r, grad, angular = field_operators(mf.mol, C)
            if rest is not None:
                grad, angular = gauge_corrected(r, grad, angular, rest)
            blocks.append([pairs_of(o, nocc) for o in (r, grad, angular)])
        self.r, self.grad, self.angular = (
            UnrestrictedMeanFieldPairs.flat(b) if unrestricted else b[0]
            for b in zip(*blocks))

    def at(self, omega=0.0):
        """`VibrationalTensors` at the frequency omega (Hartree)."""
        mol, K, flags = self.mol, self.nuclear.overlap, []
        zero = np.zeros_like(self.r)
        h_imag = 0.5 * np.concatenate([self.angular, self.grad, zero])
        h_real = np.concatenate([zero, zero, self.r])
        if omega == 0.0:
            h_imag, h_real = h_imag[:6], h_real[:6]
        if self.states is None or omega == 0.0:
            Q, _ = solve_pairs(self.operator, h_imag, h_real, omega,
                               self.numerics, flags=flags)
        else:
            # l about the common origin is l about the centre + centre x grad
            momentum = 0.5 * np.concatenate([
                np.einsum('bcd,c,d...->b...', LEVI_CIVITA, self.centre,
                          self.grad), self.grad, zero])
            Q = self.states.solve(self.operator, h_imag, h_real, omega,
                                  self.numerics, momentum, flags)
        on_nuclei = self.electrons * np.einsum(
            'Axp,np->Axn', K.reshape(mol.natm, 3, -1),
            Q.reshape(len(Q), -1), optimize=True)
        about_origin, linear = on_nuclei[..., :3], on_nuclei[..., 3:6]
        polar = np.array(self.nuclear.polar)
        if omega != 0.0:
            polar -= 2.0 * omega * on_nuclei[..., 6:]
        return distributed_origins(mol, omega, polar, about_origin, linear,
                                   flags)


def direct_rpa_tensors(chain, mol=None, mf=None):
    """The static `VibrationalTensors` of E_0 = E_HF + E_c^dRPA, every one a
    derivative of that energy: the relaxed dipole's, and the curvature of its
    action between a nucleus and the field (`rpa.magnetic_curvature`).

    chain: an `RPAGroundStateChain`, separable or density-fitted, on a fitted
    Hartree-Fock or Kohn-Sham mean field in the gas phase; what its analytic
    Hessian refuses is refused here. Nine field directions on the nuclear
    tangents that Hessian takes."""
    mol, mf = chain.mean_field(mol, mf)
    gamma = chain.correlation_density(mol, mf)[0]
    ground = MagneticGround(chain, mol, mf, gamma)
    with mol.with_common_orig((0.0, 0.0, 0.0)):
        r = mol.intor_symmetric('int1e_r', comp=3)
        angular = mol.intor('int1e_cg_irxp', comp=3)
    grad = mol.intor('int1e_ipovlp', comp=3).transpose(0, 2, 1)
    curvature, columns = ground.curvature(
        -0.5 * np.concatenate([angular, grad]), operators=r)
    # the correlation's relaxed dipole beside the mean field's own
    moment = basis_motion(mol)[1]
    polar = nuclear_response(mf, chain.settings).polar - np.moveaxis(
        columns, 0, -1)
    for atom, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        polar[atom] += 2.0 * np.einsum('bamn,mn->ab', moment[..., p0:p1],
                                       gamma[:, p0:p1])
    tensors = np.moveaxis(curvature, 0, -1)
    return distributed_origins(mol, 0.0, polar, tensors[..., :3],
                               tensors[..., 3:],
                               list(getattr(mf, 'flags', None) or []))


@dataclass(eq=False)
class VibrationalBands:
    """Per real mode: omega (Hartree), dipole strength (1e-40 esu^2 cm^2) and
    rotational strength (1e-44 esu^2 cm^2)."""

    omega: np.ndarray
    dipole_strength: np.ndarray
    rotational_strength: np.ndarray


def infrared_intensities(polar, modes, masses):
    """(k,) integrated infrared absorption coefficients in km/mol of the normal
    modes (modes, masses: `vibronic.normal_modes`) of any state, from its
    dipole's derivative `polar` (natm, 3, 3), d mu_b / dR_Aa in e
    (`VibrationalTensors.polar`, or the 'dipole_derivative' of a solvated state's
    Hessian, `gradients.solvated_hessian`)."""
    S = np.asarray(modes, float) / np.sqrt(np.repeat(masses, 3))[:, None]
    along = S.T @ np.asarray(polar, float).reshape(-1, 3)
    return np.einsum('kb,kb->k', along, along) * INFRARED_KM_PER_MOL


def vibrational_bands(tensors_at, omega, modes, masses, enhanced=False):
    """`VibrationalBands` of the normal modes (omega, modes, masses:
    `vibronic.normal_modes`).

    tensors_at: omega -> `VibrationalTensors` (`TensorResponse.at`); enhanced:
    every mode reads the tensors at its own frequency, else all the static
    ones. An imaginary mode is refused."""
    omega = np.asarray(omega, float)
    if np.any(omega <= 0.0):
        raise ValueError('vibrational_bands: an imaginary mode has no band')
    S = np.asarray(modes, float) / np.sqrt(np.repeat(masses, 3))[:, None]
    static = None if enhanced else tensors_at(0.0)
    dipole, rotational = np.zeros_like(omega), np.zeros_like(omega)
    for k, w in enumerate(omega):
        t = tensors_at(w) if enhanced else static
        electric = S[:, k] @ t.polar.reshape(-1, 3)
        magnetic = S[:, k] @ t.axial.reshape(-1, 3)
        dipole[k] = electric @ electric / (2.0 * w) * DIPOLE_STRENGTH_CGS
        rotational[k] = electric @ magnetic * ROTATIONAL_STRENGTH_CGS
    return VibrationalBands(omega, dipole, rotational)
