"""The average of the screened interaction around q = 0 in the G0W0 levels and the quasiparticle Hamiltonian of a metal slab.

* A layer of lithium and one of sodium on a mesh, and the supercell on the mesh that folds onto it: the matrix between the bands.
* The same matrix and the levels from density-fitted integrals, for two layers without a mirror plane; and the charge along the normal in
  both sets of fitting functions.
* The screened interaction at q = 0 itself: static, the average of W with the whole static polarizability; at a frequency, a uniform potential
  is not screened, and the correction falls as the inverse square of the frequency.
* eps^-1_00 at a transfer of the mesh, against the pairs of orbitals in plane waves.
* The static W of the Bethe-Salpeter equation: from points, from integrals, with and without a matrix; and it is the W that the self-energy has
  at zero frequency.
* Atoms far apart, whose level lies at the Fermi level: flagged.
* Refusals, the same for the self-energy and the Bethe-Salpeter equation, a gap with a wide smearing among them; the order of the transfers.

Run: python tests/test_pbc_slab_metal_levels.py, or under pytest.
"""
import copy
import dataclasses
import functools
import os
import re
import sys
import warnings
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf.pbc import dft, gto, scf
from pyscf.pbc.df.ft_ao import ft_aopair_kpts

from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import HARTREE_TO_EV
from src.Base.numerics.numerics import Numerics
from src.SingleReference.Periodic import pbc_damped_integrals
from src.SingleReference.Periodic import pbc_qp_hamiltonian as qph
from src.SingleReference.Periodic import pbc_quasiparticle_mu as pqm
from src.SingleReference.Periodic import pbc_solvent_screening
from src.SingleReference.Periodic.pbc_bse_action import static_interaction
from src.SingleReference.Periodic.pbc_bse_operator import KPointBSE
from src.SingleReference.Periodic.pbc_casida import build_static_W_all_Q, exchange_factors
from src.SingleReference.Periodic.pbc_damped_integrals import FitNeedsManyWaves, build_dfintegrals_coulG, flag_cost
from src.SingleReference.Periodic.pbc_isdf import isdf_prepare, isdf_vq
from src.SingleReference.Periodic.pbc_isdf_gw import fermi_surface_polarizability_q, screened_interaction_tilde_q
from src.SingleReference.Periodic.pbc_isdf_rpa import polarizability_q_frequency
from src.SingleReference.Periodic.pbc_occupations import fermi_level
from src.SingleReference.Periodic.pbc_qp_hamiltonian import quasiparticle_hamiltonian
from src.SingleReference.Periodic.pbc_rpa import make_auxcell
from src.SingleReference.Periodic.pbc_slab_limit import make_coulG_slab
from src.SingleReference.Periodic.pbc_slab_metal import MetalSlab, ZeroTransfer, metal_slab

A, HEIGHT, T, ALPHA = 6.2, 24.0, 0.01, 20              # bohr, bohr, Ha
MEV = 1e3 * HARTREE_TO_EV


@functools.lru_cache(maxsize=None)
def lithium(mesh=(3, 3), fold=1, side=A, second=None):
    """`fold` cells of a square layer in one, side by side; side: the distance of the atoms; second: an atom above each, off its axis."""
    atoms = [('Li', (i * side, 0.0, 0.0)) for i in range(fold)]
    if second is not None:
        atoms += [(second, ((i + 0.4) * side, 0.5 * side, 4.0)) for i in range(fold)]
    cell = gto.M(atom=atoms, a=np.diag([fold * side, side, HEIGHT]), unit='B', basis='gth-szv', pseudo='gth-pade',
                 dimension=2, spin=None, verbose=0, precision=1e-8)
    mf = scf.addons.smearing_(dft.KRKS(cell, cell.make_kpts([*mesh, 1]), xc='lda,vwn').density_fit(), sigma=T, method='fermi')
    mf.conv_tol = 1e-9
    mf.kernel()
    assert mf.converged
    return mf


def kernel_of(mf, mesh=(3, 3)):
    return make_coulG_slab(mf.cell, [*mesh, 1])


def grid(fold=1):
    return [21 * fold, 21, 81]


@functools.lru_cache(maxsize=None)
def self_energy(mesh, fold, average):
    """(e + Sigma_c at the Fermi level, between the bands, Hermitian; sum of Sigma_c(mu + i w) over all levels and per cell; w; slab) of two layers
    of different atoms without a symmetry between them."""
    mf = lithium(mesh, fold, second='Na')
    kernel, nmo = kernel_of(mf, mesh), len(mf.mo_energy[0])
    beta, mu, slab = pqm.start_from_metal(mf, 'thc', kernel, average, 'slab')
    levels = [(k, m) for k in range(len(mf.kpts)) for m in range(nmo)]
    sigma, w, between = pqm.ROUTES['thc'](mf, levels, beta, mu, kernel, dict(alpha=ALPHA, mesh=grid(fold)), pairs=[], slab=slab)
    whole = between.at_mu[0] + np.array([np.diag(e) for e in mf.mo_energy])
    return whole, sigma.sum(axis=0) / (len(mf.kpts) * fold), w, slab


def between_bands(mesh, fold):
    """(eigenvalues of i [e, D] over all k-points, sorted (Ha^2); largest element of D between bands), D what the average adds at the Fermi level. The
    commutator has the elements between bands alone, each times the distance of the two, and no choice of the orbitals changes its eigenvalues."""
    D = self_energy(mesh, fold, True)[0] - self_energy(mesh, fold, False)[0]
    e = np.asarray(lithium(mesh, fold, second='Na').mo_energy)
    turned = 1j * (e[:, :, None] - e[:, None, :]) * D
    return np.sort(np.linalg.eigvalsh(turned).ravel()), np.abs(D * (1.0 - np.eye(D.shape[1]))).max()


def test_a_mesh_folds_onto_its_supercell():
    """At q = 0 the supercell also holds what is another transfer of the small cell. Before the continuation, which magnifies what the
    points of the two cells differ by. The elements between bands move the levels in second order only, by 0.2 meV here, less than the two sets
    of points differ by, so they have a comparison of their own."""
    small, large, without = self_energy((4, 2), 1, True), self_energy((2, 2), 2, True), self_energy((4, 2), 1, False)
    static = [np.sort(np.linalg.eigvalsh(x[0]).ravel()) for x in (small, large, without)]
    off, moved = np.abs(static[0] - static[1]).max() * MEV, np.abs(static[0] - static[2]).max() * MEV
    assert np.allclose(small[2], large[2], rtol=1e-3)
    low = np.abs(small[2]) < 1.0
    along, moved_along = (np.abs(small[1] - x[1])[low].max() * MEV for x in (large, without))
    (apart, element), (folded, _) = between_bands((4, 2), 1), between_bands((2, 2), 2)
    size, apart_off = np.abs(apart).max(), np.abs(apart - folded).max()
    print(f'folding: at mu {off:.2f} meV of the {moved:.0f} that the average makes; along the imaginary axis {along:.2f} of {moved_along:.0f}; '
          f'between bands {element * MEV:.1f} meV, their commutator off by {apart_off / size:.3f} of itself')
    assert off < 10.0 and moved > 200.0
    assert apart_off < 0.2 * size
    assert along < 5.0 and moved_along > 200.0
    # the Drude weight is that of the same electrons
    a, b = small[3], large[3]
    assert b.motion.drude == pytest.approx(2.0 * a.motion.drude, rel=1e-3)
    assert b.motion.drude_levels == pytest.approx(2.0 * a.motion.drude_levels, rel=1e-2)
    assert a.flat == [] and without[3] is None


@functools.lru_cache(maxsize=None)
def layers(mesh=None):
    """(mean field, integrals, `MetalSlab`) of the layers of lithium and sodium on 4x2, the integrals on the plane waves of the points, `mesh` or
    `grid()`: the mesh of the cell resolves the 2s and 2p shells of sodium and has 6 million."""
    mf = lithium((4, 2), second='Na')
    return mf, build_dfintegrals_coulG(mf, kernel_of(mf, (4, 2)), mesh=list(mesh or grid())), MetalSlab(mf, T)


def test_the_cost_of_the_integrals_is_said(monkeypatch):
    """Before any of them is made, by the function that makes them. On pyscf's own mesh those of the two layers had taken 37 GB when they were stopped, and those of one layer on 4x4, of 1 GB, hours."""
    def said(cell, nkpts, aux=None, **kw):
        flags = []
        with warnings.catch_warnings(), collecting(flags):
            warnings.simplefilter('ignore')
            flag_cost(cell, aux or make_auxcell(cell), nkpts, **kw)
        return [entry['message'] for entry in flags if entry['flag'] == 'pbc_fit_cost']

    cells = [gto.M(atom=atom, a=np.diag([A, A, HEIGHT]), unit='B', basis='gth-szv', pseudo='gth-pade', dimension=2, spin=None, verbose=0,
                   precision=1e-8) for atom in ('Li 0 0 0; Na 2.48 3.1 4', 'Li 0 0 0')]
    (both,), (one,) = (said(cell, nk) for cell, nk in zip(cells, (8, 16)))
    print(both, one, sep='\n')
    assert 40.0 < float(re.search(r'about (\S+) GB', both)[1]) < 55.0 and '256 pairs of k-points' in one
    # more products (400) than fitting functions (100), as in a larger basis, on a million waves
    large, aux = SimpleNamespace(mesh=[100, 100, 100], nao_nr=lambda: 20), SimpleNamespace(nao_nr=lambda: 100)
    for nkpts, field, gb in ((1, False, 22.4), (1, True, 24.0), (2, False, 28.8), (2, True, 28.8)):
        (text,) = said(large, nkpts, aux, reaction_field=field)
        assert f'about {gb} GB' in text and 'hours' not in text

    def stop(*args, **kw):
        raise InterruptedError

    for module in (pbc_damped_integrals, pbc_solvent_screening):
        monkeypatch.setattr(module, 'gspace_ri_factors', stop)
    nao = cells[0].nao_nr()                             # the two layers at one k-point, for both functions that make integrals
    single = SimpleNamespace(cell=cells[0], kpts=np.zeros((1, 3)), mo_coeff=np.zeros((1, nao, nao)), mo_energy=np.zeros((1, nao)),
                             mo_occ=np.zeros((1, nao)))
    vacuum = pbc_solvent_screening.SlabDielectricEnvironment(cells[0], eps_top=1.0, eps_bot=1.0)
    for build, gb in ((build_dfintegrals_coulG, 37.6), (functools.partial(pbc_solvent_screening.build_dfintegrals_screened, env=vacuum), 42.7)):
        with pytest.warns(FitNeedsManyWaves, match=f'about {gb} GB'), pytest.raises(InterruptedError):
            build(single)
    cells[0].mesh = grid()
    assert said(cells[0], 8) == []
    nao = cells[1].nao_nr()
    layer = SimpleNamespace(cell=cells[1], kpts=cells[1].make_kpts([4, 4, 1]), mo_coeff=np.zeros((16, nao, nao)), mo_energy=np.zeros((16, nao)),
                            mo_occ=np.zeros((16, nao)))
    with pytest.warns(FitNeedsManyWaves, match='can take hours.*compare two meshes') as said_here, pytest.raises(InterruptedError):
        build_dfintegrals_coulG(layer)
    assert [w.filename for w in said_here if w.category is FitNeedsManyWaves] == [__file__]


def test_the_two_factorizations_give_one_average():
    """What the average moves, over all bands at the Fermi level and for the levels along the axis, from points and from the integrals. The
    rest of the two self-energies differs by the errors of the two fits, which the difference leaves out."""
    mf, d, slab = layers()
    kernel, nmo = kernel_of(mf, (4, 2)), len(mf.mo_energy[0])
    of_integrals = copy.copy(mf)                        # this route makes its integrals on the mesh of the cell
    of_integrals.cell = d.cell
    beta, mu, _ = pqm.start_from_metal(mf, 'gdf', kernel, True, 'slab')
    levels = [(k, m) for k in range(len(mf.kpts)) for m in range(nmo)]
    run = functools.partial(pqm.ROUTES['gdf'], of_integrals, levels, beta, mu, kernel, {})
    sigma, w, between = run(pairs=[], slab=slab)
    without = run(pairs=[])
    points = [self_energy((4, 2), 1, x) for x in (True, False)]
    moved, want = between.at_mu[0] - without[2].at_mu[0], points[0][0] - points[1][0]

    def lowest(values, frequencies):                    # every run has its own grid, and all of them the first frequency
        at = np.argmin(np.abs(frequencies - np.pi * T))
        assert np.isclose(frequencies[at], np.pi * T)
        return values[at]

    along = (lowest(sigma.sum(axis=0), w) - lowest(without[0].sum(axis=0), without[1])) / len(mf.kpts)
    want_along = lowest(*points[0][1:3]) - lowest(*points[1][1:3])
    size, off = np.abs(want).max(), np.abs(moved - want).max()
    apart = np.abs(want * (1.0 - np.eye(nmo))).max()
    print(f'the average moves up to {size * MEV:.0f} meV at mu, {apart * MEV:.0f} of them between bands; the routes differ by {off * MEV:.2f}; '
          f'along the axis {np.abs(want_along) * MEV:.0f} and {np.abs(along - want_along) * MEV:.2f}')
    assert size * MEV > 200.0 and off < 0.05 * size and off < 0.5 * apart
    assert abs(along - want_along) < 0.05 * abs(want_along)
    # levels alone, without the matrix
    alone = run(slab=slab)
    assert np.allclose(alone[1], w) and np.abs(alone[0] - sigma).max() * MEV < 1e-3


def test_the_charge_along_the_normal_is_not_mirrored():
    """The density of the electrons on the plane waves G_z, through the fitting functions of either kind. In the order of the points it is the
    complex conjugate of the Fourier transform; its mirror image is the transform itself."""
    mf, d, slab = layers()
    fit = isdf_prepare(mf.cell, mf.mo_coeff, mf.kpts, alpha=ALPHA, mesh=grid(), coulG_fn=kernel_of(mf, (4, 2)))
    L, filled = d.L[0], np.asarray(mf.mo_occ)
    fitted = np.einsum('kPnn,kn->P', L, filled).conj()
    on_points = sum((np.abs(x @ c.T) ** 2).sum(axis=1) for x, c in ((fit['X'][k], np.diag(np.sqrt(f))) for k, f in enumerate(filled)))
    zero = slab.on_points(fit, isdf_vq(fit, 0, coulG_fn=kernel_of(mf, (4, 2))))
    for name, screening, rho in (('integrals', slab.on_integrals(d).transfer.screening, fitted), ('points', zero.screening, on_points)):
        keep = np.abs(screening.gz) < 1.5
        got = (screening.B.conj().T @ rho * np.sqrt(mf.cell.vol) / filled.sum())[keep]
        want = slab.profile(screening.gz[keep])
        off, mirrored = np.abs(got - want.conj()).max(), np.abs(got - want).max()
        print(f'{name}: density along the normal off by {off:.1e}, its mirror image by {mirrored:.1e}')
        assert off < 0.02 and mirrored > 5.0 * off


def test_the_line_of_the_kernel_is_in_the_integrals():
    """B u B^+ is a part of the interaction between the fitting functions, which is one: what is left has no negative eigenvalue, and with the
    line taken out of the kernel the same functions have just that."""
    mf, d, slab = layers()
    gz, B = d.waves_along_normal
    rest = np.linalg.eigvalsh(np.eye(len(B)) - (B * slab.limit.slab.bare_line(gz)) @ B.conj().T)
    print(f'eigenvalues of what is left between {rest.min():.1e} and {rest.max():.6f}')
    assert rest.min() > -1e-8 and rest.max() < 1.0 + 1e-8 and (rest < 0.5).any()


def test_the_levels_are_those_of_the_hamiltonian(monkeypatch):
    """In three steps: the self-energies of the two builds on the imaginary axis, the levels of both functions from the first of them, and the levels
    of the two builds.

    THE BAR of the third step is what the code says of its own error. Two builds differ by rounding, some 1e-12 Ha, and the continuation magnifies
    that by up to 1e7 or more, by another factor in every run, so no fixed number of meV holds. The levels may differ by the `continuation` that is
    reported for them, plus that of the levels at the Fermi surface: the energies are relative to mu, which these levels fix, and mu has no spread of its own
    in the result."""
    mf, make, taken = lithium(), pqm.levels_from_sigma, []

    def recorded(mf, asked, *rest):
        taken.append(rest)
        return make(mf, asked, *rest)

    monkeypatch.setattr(pqm, 'levels_from_sigma', recorded)
    monkeypatch.setattr(qph, 'levels_from_sigma', recorded)
    settings = dict(coulG_fn=kernel_of(mf), head=True, alpha=ALPHA, mesh=grid())
    h = quasiparticle_hamiltonian(mf, **settings)
    clear = [(k, 0) for k in (0, 5)] + [(k, 1) for k in range(9) if h.weights[k, 1] > 0.55]
    got = pqm.quasiparticle_levels(mf, {k: [n for i, n in clear if i == k] for k in {k for k, _ in clear}}, **settings)
    assert len(clear) > 3 and len(taken) == 2
    (beta, mu0, x, sigma, w, _, slab), (_, _, _, other, w_other, _, _) = taken
    same = make(mf, got.levels, beta, mu0, x, sigma, w, [], slab)[0]
    want = np.array([h.energies[level] for level in got.levels])
    builds = np.abs(sigma - other).max() * MEV
    one, two = (max(np.abs(y.energies - want).max(), abs(y.mu - h.mu)) * MEV for y in (same, got))
    of_mu = max(got.continuation.max(), *(h.continuation[level] for level in got.surface))
    allowed = np.maximum(got.continuation, [h.continuation[level] for level in got.levels]) + of_mu
    print(f'two builds differ by {builds:.1e} meV on the imaginary axis; the levels and mu of one build by {one:.1e}, of the two by {two:.1e}; '
          f'allowed for the levels {allowed.min() * MEV:.1e} to {allowed.max() * MEV:.1e}, for mu {of_mu * MEV:.1e}')
    assert np.array_equal(w, w_other) and builds < 0.01
    assert one < 1e-6
    assert got.screening.drude == pytest.approx(h.screening.drude, rel=1e-6) and len(got.screening.transitions) > 5
    assert 'pbc_gw_no_head' not in [entry['flag'] for entry in got.numerical_flags + h.numerical_flags]
    assert np.all(np.abs(got.energies - want) <= allowed) and abs(got.mu - h.mu) <= of_mu


@functools.lru_cache(maxsize=None)
def points():
    """(mean field, interactions, `ZeroTransfer`, polarizability at a transfer, frequencies) of the layer over interpolation points."""
    mf = lithium((4, 4))
    fit = isdf_prepare(mf.cell, mf.mo_coeff, mf.kpts, alpha=ALPHA, mesh=grid(), coulG_fn=kernel_of(mf, (4, 4)))
    kernel = kernel_of(mf, (4, 4))
    V = [isdf_vq(fit, q, coulG_fn=kernel) for q in range(16)]
    slab = MetalSlab(mf, T)
    zero = slab.on_points(fit, V[0])
    e, f = np.asarray(mf.mo_energy), np.asarray(mf.mo_occ)

    def P(q, nu, row=None):
        out = polarizability_q_frequency(fit['X'], e, f, slab.kplus, q, nu, plane_wave=row)
        out[nu == 0.0] += fermi_surface_polarizability_q(fit['X'], e, f, slab.kplus, q, 1.0 / T, plane_wave=row)
        return out

    return mf, V, zero, P


def test_the_plane_waves_belong_to_the_interaction():
    """What the waves with G_par = 0 add to V^0 is its difference to a kernel without them."""
    mf, V, zero, _ = points()
    kernel = kernel_of(mf, (4, 4))
    fit = isdf_prepare(mf.cell, mf.mo_coeff, mf.kpts, alpha=ALPHA, mesh=grid(), coulG_fn=kernel)

    def others(cell, q, Gv):
        return kernel(cell, q, Gv) * (np.linalg.norm((q + Gv)[:, :2], axis=1) > 1e-8)

    want = isdf_vq(fit, 0, coulG_fn=others)
    assert np.abs(zero.screening.V_r - want).max() < 1e-10 * np.abs(V[0]).max()
    own = zero.raw.density.sum(axis=0)
    assert own.min() > 0.0


def test_static_average_and_charge():
    mf, V, zero, P = points()
    whole, screening = P(0, np.zeros(1)), zero.screening
    b = screening.B[:, screening.zero]
    raw = np.abs(b.conj() @ zero.raw.density * np.sqrt(mf.cell.vol) - 1.0).max()
    exact = np.abs(b.conj() @ screening.levels.density * np.sqrt(mf.cell.vol) - 1.0).max()
    print(f'charge of a level over the points: off by {raw:.1e}, then {exact:.1e}')
    assert exact < 1e-12 < raw < 0.02
    got, want = zero.correction(whole, np.zeros(1), {})[0], 0.0
    for k, w, u in zip(screening.slab.k, screening.slab.w, screening.u):
        now = screening.V_r + (screening.B * u) @ screening.B.conj().T
        want = want + w * screened_interaction_tilde_q(now, whole)[0]
    # the levels at the Fermi surface are in the static response once: W hardly tells, since the slab screens almost everything either way
    levels = (zero.raw.density * zero.raw.static) @ zero.raw.density.conj().T
    assert np.abs(zero.raw.others(whole[0], 0.0) - levels - whole[0]).max() < 1e-12 * np.abs(whole).max() < 1e-3 * np.abs(levels).max()
    density = zero.raw.density[:, ::7]                  # what a level feels of it
    a, b = (np.einsum('mi,mn,ni->i', density.conj(), x, density).real for x in (got, want))
    print('static average on the levels, Ha bohr^0:', a[:3], b[:3])
    assert np.allclose(a, b, rtol=5e-3)


def test_the_correction_at_a_frequency(monkeypatch):
    mf, V, zero, P = points()
    made, background = [], zero.screening.background
    monkeypatch.setattr(zero.screening, 'background', lambda P_b: made.append(background(P_b)) or made[-1])
    nu = 2.0 * np.pi * T * np.array([1.0, 400.0, 800.0])
    small = {}
    for q in zero.slab.used:
        row = zero.plane_wave(q)
        with_row = P(q, nu, row)
        Wt = screened_interaction_tilde_q(V[q], with_row[:, :-1, :-1])
        small[q] = zero.share(q, with_row, V[q], Wt)
        assert np.all(small[q] < 0.0) and np.all(small[q] > -1.0)
    whole = P(0, nu)
    at = zero.screening.zero
    loose = background(whole[0])
    assert np.abs(loose.p[at]).max() > 1e-9 * np.abs(loose.p).max()
    got = zero.correction(whole, nu, small)
    # a potential that is constant along the normal does not polarize what the correction was made of
    assert len(made) == 3 and all(np.abs(ground.p[at]).max() < 1e-11 * np.abs(ground.p).max() for ground in made)
    plain = screened_interaction_tilde_q(V[0], whole)
    size = [np.abs(x).max() for x in got]
    print('correction', size, 'without the average', [np.abs(x).max() for x in plain])
    assert np.abs(got - got.conj().swapaxes(1, 2)).max() < 1e-10 * size[0]
    assert size[1] / size[2] == pytest.approx(4.0, rel=0.05)
    level = zero.raw.density[:, 0]
    # a charge at the Fermi surface: most of the constant 2 pi/k of the average is screened, and nothing of it without
    assert (level @ got[0] @ level).real < (level @ plain[0] @ level).real - 1.0


def test_the_response_at_a_transfer_against_plane_waves():
    """`ZeroTransfer.share` against chi = R (g^-1 - R^+ v R/V)^-1 R^+ over the pairs (m k, n k+q), R their plane waves q + G: no points, no
    fitting functions and nothing of the code under test. A constant factor in `share` passes every other test. The potential that is constant
    along the normal acts through the interaction 2 pi/q of a layer, as in `share`; the waves of the cell interact through the kernel."""
    mf, V, zero, P = points()
    cell, q = mf.cell, zero.slab.used[0]
    qv, to = zero.slab.limit.qvec[q], zero.slab.kplus[q]
    e, f = np.asarray(mf.mo_energy), np.asarray(mf.mo_occ)
    Gv = cell.get_Gv(grid())
    ao = ft_aopair_kpts(cell, Gv, q=qv, kptjs=np.asarray(mf.kpts)[to])
    R = np.concatenate([np.einsum('gpr,pm,rn->gmn', x, mf.mo_coeff[k].conj(), mf.mo_coeff[to[k]], optimize=True).reshape(len(Gv), -1)
                        for k, x in enumerate(ao)], axis=1)
    filled = np.concatenate([(f[k][:, None] - f[to[k]]).ravel() for k in range(16)])
    gap = np.concatenate([(e[k][:, None] - e[to[k]]).ravel() for k in range(16)])
    v = kernel_of(mf, (4, 4))(cell, qv, Gv) / cell.vol
    K, one = R.conj().T @ (v[:, None] * R), int(np.argmin(np.linalg.norm(Gv, axis=1)))
    layer = 2.0 * np.pi / np.linalg.norm(qv) * HEIGHT / cell.vol
    nu, want = 2.0 * np.pi * T * np.array([1.0, 10.0]), []
    for x in nu:
        g = filled / (gap + 1j * x) / 16
        want.append((layer * R[one] @ np.linalg.solve(np.eye(len(g)) - g[:, None] * K, g * R[one].conj())).real)
    with_row = P(q, nu, zero.plane_wave(q))
    got = zero.share(q, with_row, V[q], screened_interaction_tilde_q(V[q], with_row[:, :-1, :-1]))
    print('eps^-1_00 - 1 at', nu, 'Ha:', got, 'plane waves', want)
    assert want[0] < -0.1 and np.allclose(got, want, rtol=2e-3, atol=0.0)


@pytest.mark.parametrize('average', [False, True])
def test_the_order_of_the_transfers(monkeypatch, average):
    """Zero comes last where its correction needs the others, and first as ever where it does not: the order of a sum moves its last bits. And
    the correction gets the responses of the others as they were made. The levels of these layers do not tell: the transitions between bands, for which
    alone they are used, come out negative on such meshes and count as zero."""
    mf, seen, make = lithium(), [], pqm.matsubara_polarizability
    made, given, share, correction = {}, [], ZeroTransfer.share, ZeroTransfer.correction
    monkeypatch.setattr(ZeroTransfer, 'share', lambda self, q, *rest: made.setdefault(q, share(self, q, *rest)))
    monkeypatch.setattr(ZeroTransfer, 'correction', lambda self, P, nu, change: given.append(change) or correction(self, P, nu, change))

    def recorded(*args, **kw):
        Pi = make(*args, **kw)
        return lambda q: (seen.append(q), Pi(q))[1]

    monkeypatch.setattr(pqm, 'matsubara_polarizability', recorded)
    beta, mu, slab = pqm.start_from_metal(mf, 'thc', kernel_of(mf), average, 'slab')
    pqm.ROUTES['thc'](mf, [(0, 0)], beta, mu, kernel_of(mf), dict(alpha=ALPHA, mesh=grid()), slab=slab)
    assert seen == ([*range(1, 9), 0] if average else list(range(9)))
    assert len(given) == average and bool(made) == average
    for change in given:
        assert set(change) == set(made) == set(slab.used) and all(np.array_equal(change[q], made[q]) for q in made)


def test_a_metal_whose_mesh_misses_the_fermi_level():
    """Lithium on a rectangle with 4x2 k-points, at a narrow smearing: half of the eight 2s levels are filled, so their number changes with k,
    and none lies near the Fermi level. It is a metal on a poor mesh and is told so, by whichever check of the mesh comes first; it has no gap. Red
    where the number of filled levels is left out of the condition for a gap."""
    width = 1e-3
    cell = gto.M(atom='Li 0 0 0', a=np.diag([A, 7.4, HEIGHT]), unit='B', basis='gth-szv', pseudo='gth-pade', dimension=2, spin=None,
                 verbose=0, precision=1e-8)
    mf = scf.addons.smearing_(dft.KRKS(cell, cell.make_kpts([4, 2, 1]), xc='lda,vwn').density_fit(), sigma=width, method='fermi')
    mf.kernel()
    e, f = np.asarray(mf.mo_energy), np.asarray(mf.mo_occ)
    away = np.abs(e - fermi_level(e, width, 3.0)).min() / width
    print(f'the nearest level is {away:.1f} widths from the Fermi level; filled {(f > 1.0).sum(axis=1)}')
    assert mf.converged and np.ptp((f > 1.0).sum(axis=1)) == 1 and away > 6.0
    with pytest.raises(RuntimeError, match='finer (k-)?mesh or a wider smearing'):
        pqm.quasiparticle_levels(mf, head=True, coulG_fn=kernel_of(mf, (4, 2)), alpha=8, mesh=[21, 25, 81])


def exchange_through_the_fit(d, points):
    """(K, the same through the fit of `points`, the relative error of the factors m of each pair), K the electron-hole exchange (2/nk) m^+ m
    between the pairs."""
    factors = d.L[0] if getattr(d, 'zero_exchange', None) is None else d.zero_exchange
    zeta, _ = points._fit(0, [x @ x.conj().T for x in points.phi], factors)
    fitted = copy.copy(d)
    fitted.zero_exchange = np.stack([np.einsum('Pm,mp,mq->Ppq', zeta, x.conj(), x, optimize=True) for x in points.phi])
    m, n = (exchange_factors(x, 0)[0] for x in (d, fitted))
    return *((2.0 / d.nkpts) * x.conj().T @ x for x in (m, n)), np.linalg.norm(n - m, axis=0) / np.linalg.norm(m, axis=0)


@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
def test_the_static_interaction_of_the_bethe_salpeter_equation(spin):
    """Three ways to one matrix A over all pairs, and what the average changes in it. The change is compared by itself: a metal screens the constant
    of W with the average as without it, so it is a few meV, no more than the two factorizations differ by in the elements with the 2s and 2p
    shells of sodium, whose densities the grid of the points samples coarsely.

    The singlet through the fit is tested in two parts. The screened part has the bar of the triplet, 1 meV. THE BAR OF THE EXCHANGE is the accuracy
    asked of it, 1 % of an element. An element is the product m_K^+ m_J of the factors of two pairs, so it has that accuracy if each factor is right to
    5e-3: this is asked of the two pairs of the element that is off the most. The second statement follows from the errors a, b of the two factors
    by Cauchy-Schwarz, |change| <= (a + b + a b) |m_K| |m_J|. It holds for any fit, and says only that these are the factors in the matrix, up to
    the bar of the screened part."""
    mf, d, _ = layers()
    kernel, flags = kernel_of(mf, (4, 2)), []
    with collecting(flags):
        dense = KPointBSE.from_integrals(d, spin=spin, head=True)
        interaction = static_interaction(mf, coulG_fn=kernel, head=True, alpha=ALPHA, mesh=grid())
        points = KPointBSE.from_points(interaction, energies=mf.mo_energy, spin=spin)
        fit = KPointBSE.from_integrals(d, spin=spin, head=True, matrix_free=True,
                                       numerics=Numerics(pbc_dlin={'per_orbital': 8, 'points_per_orbital': 30, 'exchange_spacing': 0.25}))
    assert 'pbc_bse_no_head' not in [entry['flag'] for entry in flags]
    assert interaction.head == 0.0 and np.allclose(dense.eps, mf.mo_energy, atol=1e-7)
    plain = KPointBSE.from_integrals(d, spin=spin, screening=build_static_W_all_Q(d), energies=mf.mo_energy)
    without = static_interaction(mf, coulG_fn=kernel, alpha=ALPHA, mesh=grid())
    plain_points = KPointBSE.from_points(interaction.with_zero_transfer(without.w[0], 0.0), energies=mf.mo_energy, spin=spin)
    one = np.eye(dense.dim, dtype=complex)
    change, on_points = dense.dense - plain.dense, points.apply(one)
    moved, apart = np.abs(change).max() * MEV, np.abs(on_points - plain_points.apply(one) - change).max() * MEV
    screened = fit.apply(one) - dense.dense             # the exchange of a singlet is taken out below
    off = [np.abs(x).max() * MEV for x in (screened, on_points - dense.dense)]
    print(f'{spin}: {dense.dim} pairs, the average moves an element by up to {moved:.2f} meV, on the points by the same to {apart:.2f}; '
          f'the elements off by {off[0]:.3f} (fit) and {off[1]:.2f} (points)')
    if spin == 'singlet':
        exchange, fitted, error = exchange_through_the_fit(d, fit.action.points)
        by_fit, in_matrix = np.abs(fitted - exchange), np.abs(screened)
        i, j = np.unravel_index(np.argmax(by_fit), exchange.shape)
        size = np.sqrt((exchange[i, i] * exchange[j, j]).real)
        allowed = (error[i] + error[j] + error[i] * error[j]) * size * MEV + 1.0
        screened = screened - (fitted - exchange)
        print(f'the exchange: the fit moves an element of {np.abs(exchange[i, j]) * MEV:.0f} meV the most, by {by_fit[i, j] * MEV:.3f} meV; the factors of its pairs are '
              f'off by {error[i]:.1e} and {error[j]:.1e}, those of all pairs by up to {error.max():.1e}; in the matrix it is off by {in_matrix[i, j] * MEV:.3f} meV of '
              f'{allowed:.3f} that this allows; the screened part is off by {np.abs(screened).max() * MEV:.3f} meV')
        assert max(error[i], error[j]) < 5e-3
        assert in_matrix[i, j] * MEV < allowed
    assert moved > 1.0 and apart < 0.25 * moved
    assert np.abs(screened).max() * MEV < 1.0 and off[1] < 20.0


def test_the_bethe_salpeter_equation_has_the_w_of_the_self_energy():
    """Zero transfer alone is replaced, by one plus what the self-energy takes at zero frequency, in both factorizations. On a grid that resolves
    the densities of the 2s and 2p shells of sodium: the points sample them, the integrals have their Fourier transforms, and on `grid()` the bare
    interaction between two of them differs by up to 0.1 eV for that."""
    fine = (31, 31, 121)
    mf, d, slab = layers(fine)
    kernel = kernel_of(mf, (4, 2))
    W, own = build_static_W_all_Q(d), slab.static_on_integrals(d)
    assert np.allclose(own - np.eye(len(own)), slab.on_integrals(d).correction([0.0, 2.0 * np.pi * T])[0], atol=1e-12)
    assert np.abs(own - own.conj().T).max() < 1e-12
    with_it, without = (static_interaction(mf, coulG_fn=kernel, head=x, alpha=ALPHA, mesh=list(fine)) for x in (True, False))
    assert all(np.array_equal(a, b) for a, b in zip(with_it.w[1:], without.w[1:])) and without.head is None
    # between the densities of the levels, through either set of functions
    L = np.concatenate([np.einsum('Pnn->Pn', x) for x in d.L[0]], axis=1)
    rho = np.concatenate([np.abs(x) ** 2 for x in with_it.phi], axis=1)
    got, got_before = ((rho.T @ x.w[0] @ rho).real for x in (with_it, without))
    want, before = (np.einsum('Pm,PQ,Qn->mn', L.conj(), x, L).real for x in (own, W[0]))
    off, moved, apart = (np.abs(x).max() / len(mf.kpts) * MEV for x in (got - want, want - before, got - got_before - (want - before)))
    print(f'W of zero transfer between levels: off by {off:.2f} meV, the average moves it by {moved:.2f}, on the points by the same to {apart:.2f}')
    assert moved > 1.0 and apart < 0.25 * moved
    assert off < 20.0


def test_a_flat_level_at_the_fermi_level_is_said():
    """The half filled 2s level of atoms 16 bohr apart, which is flat, and that of the layer, which is not."""
    slab = MetalSlab(lithium(), T)
    assert slab.flat == [] and (slab.motion.static > 0.0).any()
    # nor is a level at an extremum of its band, which has no speed either: its neighbours lie elsewhere
    slab.motion = dataclasses.replace(slab.motion, speed2=np.zeros_like(slab.motion.speed2))
    assert slab._flat_levels(T) == []
    mf = lithium(side=16.0)
    with pytest.warns(RuntimeWarning, match='do not move with k'):
        slab = MetalSlab(mf, T)
    print('width of the band', np.ptp(np.asarray(mf.mo_energy)[:, 1]), 'Ha, filled with', np.asarray(mf.mo_occ)[:, 1])
    assert slab.flat == [(k, 1) for k in range(9)]


def test_refusals():
    mf = lithium((4, 4))
    kernel, run = kernel_of(mf, (4, 4)), functools.partial(pqm.quasiparticle_levels, mf, head=True)
    with pytest.raises(ValueError, match='make_coulG_slab'):
        run()
    for call in (pqm.quasiparticle_levels, metal_slab):                         # a mean field that was never run
        with pytest.raises(ValueError, match='Fermi smearing'):
            call(dft.KRKS(mf.cell, mf.kpts), coulG_fn=kernel)
    with pytest.raises(ValueError, match="points of route='thc'"):
        run(route='gdf', coulG_fn=kernel, alpha=8)
    few = [15, 15, 45]                                  # plane waves of integrals that are refused anyway
    other = build_dfintegrals_coulG(mf, kernel, mesh=few)
    del other.waves_along_normal                        # as those with a reaction field are
    with pytest.raises(ValueError, match='build_dfintegrals_coulG'):
        MetalSlab(mf, T).on_integrals(other)
    with pytest.raises(ValueError, match='same Coulomb kernel in Sigma_x'):
        run(coulG_fn=kernel, exchange_minus_vxc=np.zeros((16, 2)))
    pair = gto.M(atom='H 0 0 -0.7; H 0 0 0.7', a=np.diag([8.0, 8.0, HEIGHT]), unit='B', basis='gth-szv', pseudo='gth-pade', dimension=2, verbose=0)
    gap = scf.addons.smearing_(dft.KRKS(pair, pair.make_kpts([2, 2, 1]), xc='lda,vwn').density_fit(), sigma=T, method='fermi').run()
    with pytest.raises(ValueError, match='has a gap'):
        pqm.quasiparticle_levels(gap, head=True, coulG_fn=make_coulG_slab(pair, [2, 2, 1]))
    # a smearing whose tail reaches the edges of the gap: a metal for `is_metal`, but no level responds at zero frequency
    e = np.asarray(gap.mo_energy)
    width = 0.5 * (e[:, 1].min() - e[:, 0].max()) / 8.0
    wide = scf.addons.smearing_(dft.KRKS(pair, pair.make_kpts([2, 2, 1]), xc='lda,vwn').density_fit(), sigma=width, method='fermi').run()
    e, f = np.asarray(wide.mo_energy), np.asarray(wide.mo_occ)
    mu = fermi_level(e, width, 2.0)
    assert 5.5 * width < np.abs(e - mu).min() and pqm.is_metal(e, f, mu, width)
    with pytest.raises(ValueError, match='has a gap'):
        pqm.quasiparticle_levels(wide, head=True, coulG_fn=make_coulG_slab(pair, [2, 2, 1]))
    # the Bethe-Salpeter equation refuses the same, on points and on integrals
    of_pair = make_coulG_slab(pair, [2, 2, 1])
    hybrid = copy.copy(mf)
    hybrid.xc = 'pbe0'
    for case, own_kernel, error, text in ((wide, of_pair, ValueError, 'has a gap'), (mf, None, ValueError, 'make_coulG_slab'),
                                          (hybrid, kernel, NotImplementedError, 'without exact exchange')):
        with pytest.raises(error, match=text):
            pqm.quasiparticle_levels(case, head=True, coulG_fn=own_kernel, exchange_minus_vxc=None)
        with pytest.raises(error, match=text):
            static_interaction(case, coulG_fn=own_kernel, head=True, alpha=8)
        integrals = build_dfintegrals_coulG(case, own_kernel or kernel, mesh=few)
        if own_kernel is None:
            integrals.coulG_fn = None
        with pytest.raises(error, match=text):
            KPointBSE.from_integrals(integrals, energies=integrals.mo_energy, head=True)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-v', '-s']))
