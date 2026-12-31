"""Polar and axial tensors, infrared intensities and vibrational circular
dichroism (`properties.vcd`) on the pair response
(`LinearResponse.pair_response`), on a twisted hydrogen peroxide.

  * the static polar tensor is the central difference of the dipole;
  * the axial tensor of Hartree-Fock is the overlap of the orbitals'
    derivatives, one side from displaced geometries, the other from complex
    orbitals in a magnetic field;
  * time-dependent Hartree-Fock as a block action gives the mean field's own
    response; the solve at a frequency is the sum over every root of the dense
    BSE;
  * the enhancement is the sum over states with the frequency factors written
    out;
  * fitted excitation energies: a state's computed energy changes nothing,
    another one moves its enhancement as the sum over states says, on a closed
    shell and on a radical, the roots taken from the Davidson solve; the
    strengths stay under a translation, and a frequency at the energy that was
    replaced is no resonance;
  * a rigid translation of the molecule leaves the rotational strengths;
  * the quasiparticle Hamiltonian's own coupling to the field restores the
    relation between position and velocity, exact on a site model;
  * the tensors of the direct-RPA energy: the polar one the central difference
    of its relaxed dipole (its axial one:
    `test_rpa_magnetic_curvature`);
  * an unrestricted reference: a closed shell carried as one gives the
    restricted tensors, mean field and BSE; a radical's are the derivatives.
"""
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import dft, gto, scf

from src.Base.factorization.isdf_jk import ISDFJK
from src.Base.numerics.constants import AMU_TO_ME
from src.Base.numerics.numerics import Numerics
from src.Base.pyscf.pyscf_interface import (get_density_fitting_coefficients,
                                            noccs_of)
from src.gradients.rpa.df_ground_state import DFRPAGroundStateChain
from src.properties import vcd
from src.SingleReference.BSE.solve import qp_diagonal, solve_bse
from src.SingleReference.BSE.unrestricted import (
    qp_diagonal_unrestricted, spin_factors, static_screening_unrestricted)
from src.SingleReference.BSE.unrestricted_response import (
    unrestricted_bse_pair_operator)
from src.SingleReference.LinearResponse.casida import casida_solve
from src.SingleReference.LinearResponse.linear_response import (
    LinearResponseSolver)
from src.SingleReference.LinearResponse.pair_response import (
    LEVI_CIVITA, FittedStateResonance, FittedStates, bse_pair_operator,
    gauge_corrected, pairs_of, solve_pairs, state_sum, unscreened_remainder)

PEROXIDE = 'O 0 0.7 0.1; O 0.1 -0.7 0; H 0.8 0.9 0.4; H -0.5 -0.95 0.75'
OMEGA = 0.1
FITTED = Numerics(isdf={'auxbasis': 'cc-pvdz-ri'})


def molecule(basis='6-31g', shift=0.0):
    mol = gto.M(atom=PEROXIDE, basis=basis, verbose=0)
    if shift:
        mol.set_geom_(mol.atom_coords() + shift, unit='Bohr')
    return mol


def mean_field(mol, xc=None, fitted=True):
    mf = scf.RHF(mol) if xc is None else dft.RKS(mol, xc=xc)
    if fitted:
        mf = mf.density_fit(auxbasis='cc-pvdz-ri')
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-8
    mf.kernel()
    assert mf.converged
    return mf


def bse(mf):
    """(pair operator, unscreened remainder) of BSE@G0W0 on mf."""
    mol, numerics = mf.mol, Numerics()
    nocc = mol.nelectron // 2
    B = get_density_fitting_coefficients(mol, mf, representation='spatial')
    W = LinearResponseSolver(mf.mo_energy,
                             coeff_df=B).static_screening_aux(nocc)
    eps = qp_diagonal(mf, mol, nocc, 'df', 'G0W0', 'G0W0', 'mean-field',
                      {'numerics': numerics})['eps']
    return (bse_pair_operator(eps, nocc, W, coeff_df=B),
            unscreened_remainder(mf, eps, W, B[:, :, :nocc]))


@pytest.fixture(scope='module')
def hartree_fock():
    mf = mean_field(molecule())
    return mf, vcd.TensorResponse(mf, Numerics())


@pytest.fixture(scope='module')
def pbe():
    mf = mean_field(molecule(), 'pbe')
    return mf, vcd.nuclear_response(mf, Numerics()), bse(mf)


def displaced(mol, atom, x, step):
    coords = mol.atom_coords().copy()
    coords[atom, x] += step
    return mol.set_geom_(coords, unit='Bohr', inplace=False)


def test_polar_tensor_is_the_dipole_derivative(hartree_fock):
    mf, response = hartree_fock
    step, polar = 1e-3, response.at().polar
    for x in range(3):
        plus, minus = (mean_field(displaced(mf.mol, 2, x, s)).dip_moment(
            unit='AU', verbose=0) for s in (step, -step))
        assert np.abs((plus - minus) / (2 * step) - polar[2, x]).max() < 1e-6
    assert np.abs(polar.sum(axis=0)).max() < 1e-7


def test_axial_tensor_is_the_overlap_of_the_derivatives():
    mol = molecule()
    mf = mean_field(mol, fitted=False)
    response = vcd.TensorResponse(mf, Numerics())
    Q, _ = solve_pairs(response.operator, 0.5 * response.angular,
                       np.zeros_like(response.r), 0.0, Numerics())
    axial = 2.0 * np.einsum('xia,bia->xb', response.nuclear.overlap[2], Q)
    nocc, S = mol.nelectron // 2, mol.intor('int1e_ovlp')
    occ, vir = mf.mo_coeff[:, :nocc], mf.mo_coeff[:, nocc:]
    with mol.with_common_orig((0.0, 0.0, 0.0)):
        angular = mol.intor('int1e_cg_irxp', comp=3)

    def virtual_part(overlap, C):
        return vir.T @ overlap @ C @ np.linalg.inv(occ.T @ overlap @ C)

    step, field, got = 1e-3, 2e-3, np.zeros((3, 3))
    magnetic = []
    for b in range(3):
        held = scf.RHF(mol)
        held.conv_tol, held.conv_tol_grad = 1e-11, 1e-7
        held.max_cycle = 200
        h = mf.get_hcore() - 0.5j * field * angular[b]
        held.get_hcore = lambda *args, h=h: h
        held.kernel(mf.make_rdm1().astype(complex))
        magnetic.append(virtual_part(S, held.mo_coeff[:, :nocc]).imag / field)
    for x in range(3):
        moved = 0.0
        for s in (step, -step):
            m = displaced(mol, 2, x, s)
            C = mean_field(m, fitted=False).mo_coeff[:, :nocc]
            moved = moved + virtual_part(
                gto.intor_cross('int1e_ovlp', mol, m), C) / (2.0 * s)
        got[x] = [2.0 * np.sum(moved * q) for q in magnetic]
    assert np.abs(got).max() > 0.01
    assert np.abs(got - axial).max() < 3e-5


def test_time_dependent_hartree_fock_is_the_mean_fields_response(hartree_fock):
    mf, own = hartree_fock
    B = get_density_fitting_coefficients(mf.mol, mf, representation='spatial')
    action = bse_pair_operator(mf.mo_energy, mf.mol.nelectron // 2, None,
                               coeff_df=B)
    got = vcd.TensorResponse(mf, Numerics(), operator=action,
                             nuclear=own.nuclear).at(OMEGA)
    ref = own.at(OMEGA)
    assert np.abs(got.axial - ref.axial).max() < 1e-9
    assert np.abs(got.polar - ref.polar).max() < 1e-9


def test_the_solve_is_the_sum_over_every_state(pbe):
    """And the enhancement carries w^2 / (O^2 - w^2) of each state's static
    axial share and electronic polar share."""
    mf, nuclear, (operator, _) = pbe
    response = vcd.TensorResponse(mf, Numerics(), operator=operator,
                                  nuclear=nuclear)
    unit = np.eye(operator.gaps.size).reshape((-1,) + operator.gaps.shape)
    s, d = (m.reshape(len(unit), -1)
            for m in operator.sum_and_difference(unit, unit))
    om, X, Y = casida_solve(0.5 * (s + d), 0.5 * (s - d))[:3]
    h, zero = 0.5 * response.angular, np.zeros_like(response.r)
    Q, P = solve_pairs(operator, h, response.r, OMEGA, Numerics())
    q, p = state_sum(om, X, Y, h, response.r, OMEGA)
    assert np.abs(q.sum(axis=0) - Q).max() < 1e-8
    assert np.abs(p.sum(axis=0) - P).max() < 1e-8
    # <e|d0/dR>, <0|m|e> and <0|mu|e> of every root
    K = nuclear.overlap.reshape(-1, om.size)
    nac = np.sqrt(2.0) * K @ (X - Y)
    m = np.sqrt(2.0) * h.reshape(3, -1) @ (X - Y)
    mu = -np.sqrt(2.0) * response.r.reshape(3, -1) @ (X + Y)
    factor = OMEGA ** 2 / (om ** 2 - OMEGA ** 2)
    axial = np.einsum('kn,bn,n->kb', nac, m, factor / om)
    polar = 2.0 * np.einsum('kn,bn,n->kb', nac, mu, factor)
    static, at = (solve_pairs(operator, h, zero, w, Numerics())[0]
                  for w in (0.0, OMEGA))
    got = 2.0 * K @ (at - static).reshape(3, -1).T
    assert np.abs(got - axial).max() < 1e-8
    got = (response.at(OMEGA).polar - response.at().polar).reshape(-1, 3)
    assert np.abs(got - polar).max() < 1e-8


def test_rotational_strengths_do_not_move_with_the_molecule(pbe):
    mf, nuclear, (operator, remainder) = pbe
    rng = np.random.default_rng(1)
    modes = np.linalg.qr(rng.standard_normal((12, 6)))[0]
    masses = mf.mol.atom_mass_list() * 1822.9
    omega = np.linspace(0.002, 0.02, 6)

    def strengths(mf, operator, remainder):
        response = vcd.TensorResponse(mf, Numerics(), operator=operator,
                                      remainder=remainder)
        return vcd.vibrational_bands(response.at, omega, modes, masses,
                                     enhanced=True).rotational_strength
    here = strengths(mf, operator, remainder)
    moved = mean_field(molecule(shift=2.0), 'pbe')
    there = strengths(moved, *bse(moved))
    assert np.abs(here).max() > 1.0
    assert np.abs(there - here).max() < 1e-3 * np.abs(here).max()


def lattice(n=6, nocc=2):
    """A site model: positions along x, y, z, a hopping matrix and a
    density-density interaction, with orbitals that diagonalize neither."""
    rng = np.random.default_rng(3)
    sites = rng.normal(size=(n, 3))
    d = np.linalg.norm(sites[:, None] - sites[None], axis=-1)
    h = rng.normal(size=(n, n))
    C = np.linalg.eigh(h + h.T)[1]
    return sites, h + h.T, 0.5 / np.sqrt(1.0 + d ** 2), C, nocc


def test_the_remainder_restores_the_relation_of_position_and_velocity():
    """(A - B) r = -grad between occupied and virtual orbitals, and the twist
    l moves with the origin as grad does, exactly where position is a
    multiplication: any energies on the diagonal, any fixed screened
    interaction W in the kernel."""
    sites, h, v, C, nocc = lattice()
    eps = np.linspace(-1.5, 1.2, len(h))
    root = np.linalg.cholesky(v).T                      # v = root^T root
    W_aux = np.diag(np.linspace(0.4, 0.9, len(h)))
    B = np.einsum('Pm,mp,mq->Ppq', root, C, C)
    mf = SimpleNamespace(
        mol=None, mo_coeff=C, get_hcore=lambda: h,
        make_rdm1=lambda: 2.0 * C[:, :nocc] @ C[:, :nocc].T,
        get_j=lambda mol, dm: np.diag(v @ np.diag(dm)))
    r = np.einsum('mp,mx,mq->xpq', C, sites, C)
    H = C.T @ h @ C
    grad = np.array([x @ H - H @ x for x in r])              # -[h, r]
    angular = np.einsum('bcd,cpq,dqs->bps', LEVI_CIVITA, r, grad)
    operator = bse_pair_operator(eps, nocc, W_aux, coeff_df=B)
    rest = unscreened_remainder(mf, eps, W_aux, B[:, :, :nocc])
    grad_c, angular_c = gauge_corrected(r, grad, angular, rest)
    x = pairs_of(r, nocc)
    _, left = operator.sum_and_difference(np.zeros_like(x), x)
    assert np.abs(left + pairs_of(grad, nocc)).max() > 0.1
    assert np.abs(left + pairs_of(grad_c, nocc)).max() < 1e-12
    shift = np.array([0.3, -0.7, 1.1])
    moved = r - shift[:, None, None] * np.eye(len(h))
    grad_m, angular_m = gauge_corrected(
        moved, grad, np.einsum('bcd,cpq,dqs->bps', LEVI_CIVITA, moved, grad),
        rest)
    assert np.abs(grad_m - grad_c).max() < 1e-12
    expected = angular_c - np.einsum('bcd,c,dpq->bpq', LEVI_CIVITA, shift,
                                     grad_c)
    assert np.abs(angular_m - expected).max() < 1e-12


def test_direct_rpa_polar_tensor_is_its_dipoles_derivative():
    chain = DFRPAGroundStateChain(
        molecule(), lambda mol: mean_field(mol, 'pbe'), numerics=FITTED)
    mol = molecule()
    tensors = vcd.direct_rpa_tensors(chain)

    def dipole(mol):
        mol, mf = chain.mean_field(mol, None)
        gamma = chain.correlation_density(mol, mf)[0]
        with mol.with_common_orig((0.0, 0.0, 0.0)):
            r = mol.intor_symmetric('int1e_r', comp=3)
        return (mf.dip_moment(unit='AU', verbose=0)
                - np.einsum('bmn,mn->b', r, gamma))
    step = 1e-3
    got = (dipole(displaced(mol, 2, 0, step))
           - dipole(displaced(mol, 2, 0, -step))) / (2.0 * step)
    assert np.abs(got - tensors.polar[2, 0]).max() < 1e-6
    assert np.abs(tensors.polar.sum(axis=0)).max() < 1e-10


def test_enhancement_adds_to_static_tensors(hartree_fock):
    _, response = hartree_fock
    got = response.at().with_enhancement(response, OMEGA)
    ref = response.at(OMEGA)
    assert np.abs(got.axial - ref.axial).max() < 1e-12
    assert np.abs(got.polar - ref.polar).max() < 1e-12


def unrestricted(mol, xc=None, start=None):
    mf = scf.UHF(mol) if xc is None else dft.UKS(mol, xc=xc)
    mf = mf.density_fit(auxbasis='cc-pvdz-ri')
    # iterated to the gradient's floor, which a difference of dipoles reads
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-20, 1e-11, 80
    mf.diis_space = 12
    mf.kernel(start)
    assert np.linalg.norm(mf.get_grad(mf.mo_coeff, mf.mo_occ)) < 1e-8
    return mf


def unrestricted_bse(mf):
    """(pair operator, unscreened remainders) of BSE@G0W0, both spins."""
    noccs = noccs_of(mf)
    B, factors = spin_factors(mf, mf.mol, 'df')
    eps = qp_diagonal_unrestricted(mf, mf.mol, 'df', 'G0W0',
                                   factors=factors)[0]
    W = static_screening_unrestricted(mf, 'df', B, noccs, factors=factors)
    return (unrestricted_bse_pair_operator(eps, noccs, B, W),
            unscreened_remainder(mf, eps, W, [
                b[:, :, :n] for b, n in zip(B, noccs)]))


def test_an_unrestricted_closed_shell_is_the_restricted_one(hartree_fock):
    mf, response = hartree_fock
    ref, own = response.at(OMEGA), unrestricted(molecule())
    got = vcd.TensorResponse(own, Numerics()).at(OMEGA)
    assert np.abs(got.polar - ref.polar).max() < 1e-6
    assert np.abs(got.axial - ref.axial).max() < 1e-6
    # the BSE with its field coupling: alpha and beta alike
    operator, remainder = bse(mf)
    ref = vcd.TensorResponse(mf, Numerics(), operator, remainder,
                             response.nuclear).at(OMEGA)
    got = vcd.TensorResponse(own, Numerics(), *unrestricted_bse(own)).at(OMEGA)
    assert np.abs(got.polar - ref.polar).max() < 1e-5
    assert np.abs(got.axial - ref.axial).max() < 1e-5


RADICAL = 'O 0 0.65 0.1; O 0.1 -0.7 0; H 0.8 1.0 0.3'


def test_a_radicals_tensors_are_derivatives():
    """The peroxyl radical: the polar tensor the dipole's difference, the axial
    one the overlap of the orbitals' derivatives in both spins, one side
    displaced, the other in a magnetic field."""
    mol = gto.M(atom=RADICAL, basis='6-31g', spin=1, verbose=0)
    mf = unrestricted(mol)
    response = vcd.TensorResponse(mf, Numerics())
    polar, step = response.at().polar, 4e-3
    moved = {s: unrestricted(displaced(mol, 2, 0, s), start=mf.make_rdm1())
             for s in (step, -step, 2.0 * step, -2.0 * step)}

    def richardson(f):
        """The derivative of f(displacement), error step^4."""
        d = [(f(s) - f(-s)) / (2.0 * s) for s in (step, 2.0 * step)]
        return (4.0 * d[0] - d[1]) / 3.0

    def virtual_part(s):
        """The displaced occupied orbitals on the virtual ones, both spins."""
        S = gto.intor_cross('int1e_ovlp', mol, displaced(mol, 2, 0, s))
        out = []
        for C, n, D in zip(mf.mo_coeff, noccs_of(mf), moved[s].mo_coeff):
            over = C.T @ S @ D[:, :n]
            out.append((over[n:] @ np.linalg.inv(over[:n])).T.ravel())
        return np.concatenate(out)
    fd = richardson(lambda s: moved[s].dip_moment(unit='AU', verbose=0))
    assert np.abs(fd - polar[2, 0]).max() < 1e-6
    assert np.abs(richardson(virtual_part)
                  - response.nuclear.overlap[2, 0]).max() < 5e-6
    # and the field's response: the orbitals in a complex mean field, whose
    # error goes with the square of the field
    with mol.with_common_orig((0.0, 0.0, 0.0)):
        angular = mol.intor('int1e_cg_irxp', comp=3)[2]

    def turned(field):
        held = scf.UHF(mol).density_fit(auxbasis='cc-pvdz-ri')
        held.conv_tol, held.conv_tol_grad, held.max_cycle = 1e-20, 1e-10, 120
        held.diis_space = 12
        h = mf.get_hcore() - 0.5j * field * angular
        held.get_hcore = lambda *args: h
        held.kernel(np.asarray(mf.make_rdm1()).astype(complex))
        out = []
        for C, n, D in zip(mf.mo_coeff, noccs_of(mf), held.mo_coeff):
            over = C.T @ mf.get_ovlp() @ D[:, :n]
            out.append((over[n:] @ np.linalg.inv(over[:n])).imag.T.ravel())
        return np.concatenate(out) / field
    Q, _ = solve_pairs(response.operator, 0.5 * response.angular[2:],
                       np.zeros_like(response.r[2:]), 0.0, Numerics())
    got = (4.0 * turned(1e-3) - turned(2e-3)) / 3.0
    assert np.abs(Q).max() > 1.0
    assert np.abs(got - Q[0]).max() < 1e-5


def test_refusals(hartree_fock):
    mf, response = hartree_fock
    with pytest.raises(ValueError, match='lowest orbital gap'):
        response.at(10.0)
    with pytest.raises(ValueError, match='imaginary mode'):
        vcd.vibrational_bands(response.at, [-0.01], np.zeros((12, 1)),
                              np.ones(4))
    with pytest.raises(ValueError, match='one of coeff_df and factors'):
        bse_pair_operator(mf.mo_energy, 9, None)


@pytest.mark.parametrize('xc, fitted, why', [
    ('wb97m-v', False, 'not LDA or GGA'), ('wb97x-v', False, 'VV10'),
    ('camb3lyp', True, 'range-separated'), ('isdf', True, 'interpolated')])
def test_unrestricted_mean_fields_differentiated_in_part_are_refused(
        xc, fitted, why):
    mol = gto.M(atom=RADICAL, basis='6-31g', spin=1, verbose=0)
    if xc == 'isdf':
        mf = scf.UHF(mol)
        mf.with_df = object.__new__(ISDFJK)
    else:
        mf = dft.UKS(mol, xc=xc)
        mf = mf.density_fit() if fitted else mf
    mf.mo_coeff = np.zeros((2, mol.nao, mol.nao))
    mf.mo_occ = np.zeros((2, mol.nao))
    with pytest.raises(NotImplementedError, match=why):
        vcd.nuclear_response(mf, Numerics())


def fitted_response(mf, nuclear, operator, remainder, eps, factor):
    """(tensors' response with the two lowest roots at factor times their
    energies, those roots, the response without a fit)."""
    roots = solve_bse(mf, integrals='df', qp=eps,
                      numerics=Numerics(bse={'nroots': 2, 'conv_tol': 1e-9}))[:3]
    plain, fitted = (vcd.TensorResponse(
        mf, Numerics(), operator, remainder, nuclear,
        states=states)
        for states in (None, FittedStates(*roots, factor * roots[0])))
    return fitted, roots, plain


@pytest.fixture(scope='module', params=['closed shell', 'radical'])
def fitting(request, pbe):
    if request.param == 'closed shell':
        mf, nuclear, (operator, remainder) = pbe
        eps = qp_diagonal(mf, mf.mol, mf.mol.nelectron // 2, 'df', 'G0W0',
                          'G0W0', 'mean-field', {'numerics': Numerics()})['eps']
    else:
        mf = unrestricted(gto.M(atom=RADICAL, basis='6-31g', spin=1,
                                verbose=0))
        nuclear = vcd.nuclear_response(mf, Numerics())
        operator, remainder = unrestricted_bse(mf)
        eps = qp_diagonal_unrestricted(mf, mf.mol, 'df', 'G0W0')[0]
    return mf, nuclear, operator, remainder, eps


def close(a, b, bar=1e-7):
    return all(np.abs(getattr(a, k) - getattr(b, k)).max() < bar
               for k in ('polar', 'axial', 'velocity_polar'))


def test_the_computed_energies_are_no_fit(fitting):
    fitted, _, plain = fitted_response(*fitting, 1.0)
    w = 0.5 * fitted.states.omega[0]
    assert close(fitted.at(w), plain.at(w))
    assert not close(plain.at(w), plain.at())


def test_a_fitted_energy_moves_its_states_enhancement(fitting):
    """The static tensors stay; at a frequency the change is the sum over the
    fitted states with the energies exchanged, below and above them: the
    electric moment mu and the magnetic one about the centre of mass held, the
    momentum the energy times mu."""
    fitted, (om, X, Y), plain = fitted_response(*fitting, 0.4)
    new = 0.4 * om
    assert close(fitted.at(), plain.at(), 1e-12)
    mol, unit = fitted.mol, np.sqrt(fitted.electrons)
    nac = unit * fitted.nuclear.overlap.reshape(-1, len(X)) @ (X - Y)
    m, g = (0.5 * unit * h.reshape(3, -1) @ (X - Y)
            for h in (fitted.angular, fitted.grad))
    mu = -unit * fitted.r.reshape(3, -1) @ (X + Y)
    masses = mol.atom_mass_list(isotope_avg=True)
    centre = masses @ mol.atom_coords() / masses.sum()

    def enhancement(e, w):
        """(polar, axial, velocity polar), (natm, 3, 3) each."""
        weight, p = w ** 2 / (e ** 2 - w ** 2), g * e / om
        about = m + np.cross(centre, (p - g).T).T
        on = [about + np.cross(R, (0.5 * e * mu - p).T).T
              for R in np.repeat(mol.atom_coords(), 3, axis=0)]
        return [x.reshape(-1, 3, 3) for x in (
            2.0 * np.einsum('kn,bn,n->kb', nac, mu, weight),
            np.einsum('kn,kbn,n->kb', nac, np.array(on), weight / e),
            4.0 * np.einsum('kn,bn,n->kb', nac, p, weight / e))]
    for w, resonant in ((0.5 * new[0], False), (1.5 * new[1], True)):
        got, ref = fitted.at(w), plain.at(w)
        assert any(f['flag'] == 'fitted_state_resonance'
                   for f in got.flags) == resonant
        for name, after, before in zip(('polar', 'axial', 'velocity_polar'),
                                       enhancement(new, w),
                                       enhancement(om, w)):
            assert np.abs(after - before).max() > 1e-4
            assert np.abs(getattr(got, name) - getattr(ref, name)
                          - (after - before)).max() < 1e-7
        assert close(plain.at().with_enhancement(fitted, w), got, 1e-10)


def test_a_frequency_at_a_computed_energy_that_was_fitted_away(pbe):
    """Vectors with an error of 1e-5, a frequency 1e-5 Ha from the root."""
    mf, nuclear, (operator, _) = pbe
    unit = np.eye(operator.gaps.size).reshape((-1,) + operator.gaps.shape)
    s, d = (x.reshape(len(unit), -1)
            for x in operator.sum_and_difference(unit, unit))
    om, X, Y = (x[..., :1] for x in
                casida_solve(0.5 * (s + d), 0.5 * (s - d))[:3])
    noise = 1e-5 * np.random.default_rng(5).normal(size=X.shape)
    noise /= np.linalg.norm(noise) / 1e-5
    exact, rough = (vcd.TensorResponse(
        mf, Numerics(), operator, None, nuclear,
        FittedStates(om, x, Y, 2.0 * om)).at(om[0] - 1e-5)
        for x in (X, X + noise))
    assert close(rough, exact, 1e-3)


def test_fitted_strengths_do_not_move_with_the_molecule(pbe):
    mf, nuclear, (operator, remainder) = pbe
    moved = mean_field(molecule(shift=2.0), 'pbe')
    rng = np.random.default_rng(1)
    modes = np.linalg.qr(rng.standard_normal((12, 6)))[0]
    masses = mf.mol.atom_mass_list() * 1822.9
    strengths = []
    for field, near, op, rest in ((mf, nuclear, operator, remainder),
                                  (moved, None, *bse(moved))):
        eps = qp_diagonal(field, field.mol, 9, 'df', 'G0W0', 'G0W0',
                          'mean-field', {'numerics': Numerics()})['eps']
        response = fitted_response(field, near, op, rest, eps, 0.4)[0]
        strengths.append(vcd.vibrational_bands(
            response.at, np.linspace(0.02, 0.07, 6), modes, masses,
            enhanced=True).rotational_strength)
    assert np.abs(strengths[0]).max() > 1.0
    assert np.abs(strengths[1] - strengths[0]).max() < 1e-3 * np.abs(
        strengths[0]).max()


def test_vectors_that_are_no_roots_are_refused(pbe):
    mf, _, (operator, _) = pbe
    n = operator.gaps.size
    with pytest.raises(ValueError, match='not normalized roots'):
        FittedStates([0.3], np.eye(n)[:, :1], np.zeros((n, 1)),
                     [0.2]).check(operator)
    with pytest.raises(ValueError, match='one positive fitted energy'):
        FittedStates([0.3], np.eye(n)[:, :1], np.zeros((n, 1)), [0.2, 0.1])
    states = FittedStates([0.3], np.eye(n)[:, :1], np.zeros((n, 1)), [0.2])
    h = np.zeros((1,) + operator.gaps.shape)
    with pytest.raises(ValueError, match='on a fitted energy'):
        states.rotation(h, h, 0.2)
    with pytest.warns(FittedStateResonance):
        states.rotation(h, h, 0.19)


def test_infrared_intensities_in_km_per_mol():
    """One unit charge of one atomic mass unit on a spring: 974.88 km/mol."""
    modes = np.eye(3)[:, :1]
    got = vcd.infrared_intensities(np.eye(3)[None], modes,
                                   np.array([AMU_TO_ME]))
    assert abs(got[0] - 974.880) < 1e-2
