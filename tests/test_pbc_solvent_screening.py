"""Planar-interface screening for periodic GW-BSE: v -> v + vtilde on a slab.

src/SingleReference/Periodic/pbc_solvent_screening.py -- the periodic analogue
of environments/solvent_screening.py's reaction term, with the closed-cavity PCM
replaced by an image-charge boundary condition at a planar interface, which is
what a slab with electrolyte above (and optionally a metal electrode below)
actually is.

Checks:
  1. Kernel algebra, exact: the rank-2 factorization reproduces the closed-form
     three-layer solution; one dielectric side collapses to a single image
     charge; the thin-sheet limit gives v + vtilde = (2pi/k) 2/(eps1 + eps2);
     eps = 1 gives identically zero.
  2. A metal electrode is eps = inf, i.e. reflection coefficient exactly 1;
     two facing conductors are refused (the factorization loses all precision
     there, see the class docstring).
  3. Measure and factorization together, against an INDEPENDENT evaluation in
     the mixed (G_par, z) representation with numerical z-quadrature -- the
     one place a silent prefactor error could hide.
  4. The reaction-field metric is Hermitian and negative semi-definite, and
     eps = 1 leaves the three-center factor L as it is, up to the rounding of
     a build with threads.
  5. IN-PLANE SUPERCELL FOLDING: a 2x2 in-plane supercell at Gamma must
     reproduce the primitive cell on a 2x2 k-mesh, per unit cell, for the
     SCREENED kernel as exactly as for the bare one. This is the decisive
     normalization test -- a 2D cell introduces a second
     family of normalization conventions (in-plane BZ area against cell
     volume) and this is what would catch an error there.
  6. Sigma^solv has the image-charge sign structure (occupied up, virtual
     down) and a metal substrate screens harder than water.
  7. An over-tight cavity is refused rather than silently over-screening.
  8. Partly filled levels, on random factors of a three-point mesh (there q and
     -q differ): Sigma^solv is the sum over all levels with weight
     (1 - f)/2, and a level with f = 1 contributes nothing.
  9. The unit of the lattice does not matter: the same slab in Angstrom and in
     bohr gives the same factors, and the builder's reaction field of a Gaussian
     beside one conductor is that of the image charge, area included.
 10. The default cavity has the van der Waals radii of the elements, with a
     pseudopotential as without.
 11. The sum over the k-mesh, zero in-plane momentum included, is the whole energy
     of the image charge, at any height in the cavity. A damped bare kernel, or that
     of another mesh, is refused.
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
from pyscf.pbc import gto as pgto, scf as pscf
from pyscf.pbc.df import ft_ao
from scipy.special import erf

from src.SingleReference.Periodic.pbc_integrals import PBCDFIntegrals
from src.SingleReference.Periodic.pbc_rpa import EVEN_TEMPERED, make_auxcell, ri_rpa_ecorr_from_dfints
from src.SingleReference.Periodic.pbc_rpa_damping import make_coulG_damped, nyquist_params
from src.SingleReference.Periodic.pbc_damped_integrals import build_dfintegrals_coulG
from src.SingleReference.Periodic import pbc_solvent_screening
from src.SingleReference.Periodic.pbc_slab_limit import SlabInteraction, make_coulG_slab
from src.SingleReference.Periodic.pbc_smallq import inplane_cell_area
from src.SingleReference.Periodic.pbc_solvent_screening import (
    DensityOutsideCavity, SlabDielectricEnvironment, build_dfintegrals_screened, solvent_cohsex_kpts,
    reaction_kernel_mixed, reaction_field_form, _planar_grid)

from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import (BOHR_TO_ANGSTROM, HARTREE_TO_EV, PBC_CAVITY_LEAK_MAX,
                                         PBC_CAVITY_LEAK_WARN)


def check(ok, label, detail=''):
    print(f"[{'OK  ' if ok else 'FAIL'}] {label}{(' -- ' + detail) if detail else ''}")
    return ok


def make_slab(nrep, kmesh, mesh):
    """A layer of H2 units, vacuum along z. Small enough to fold in-plane."""
    cell = pgto.Cell()
    atoms = []
    for i in range(nrep):
        for j in range(nrep):
            atoms += [f'H {4.0 * i} {4.0 * j} -0.37', f'H {4.0 * i} {4.0 * j} 0.37']
    cell.atom = '; '.join(atoms)
    cell.a = np.diag([4.0 * nrep, 4.0 * nrep, 24.0])
    cell.basis = 'gth-szv'
    cell.pseudo = 'gth-pade'
    cell.dimension = 2
    cell.mesh = mesh
    cell.verbose = 0
    cell.build()
    mf = pscf.KRHF(cell, cell.make_kpts(kmesh), exxdiv=None).density_fit()
    mf.kernel()
    return cell, mf


# --- fixtures -------------------------------------------------------------
#
# Runs both ways: `pytest` collects these, and
# `python tests/test_pbc_solvent_screening.py` runs them in order with a
# summary. Without the fixtures pytest reads `cell`, `mf` and `coulG` as
# missing and ERRORS on five of the six tests -- a silent hole in an
# unattended run rather than a failure anyone would notice.
#
# Module-scoped: `make_slab` is an SCF, built once and shared.

KMESH = [2, 2, 1]
MESH = [13, 13, 72]


@pytest.fixture(scope='module')
def _slab():
    return make_slab(1, KMESH, MESH)


@pytest.fixture(scope='module')
def cell(_slab):
    return _slab[0]


@pytest.fixture(scope='module')
def mf(_slab):
    return _slab[1]


@pytest.fixture(scope='module')
def coulG(cell):
    return make_coulG_slab(cell, KMESH)


def test_kernel_algebra(cell):
    k = np.array([0.05, 0.3, 1.0, 3.0])
    z0, zc = 3.0, 0.6
    z = np.linspace(zc - z0, zc + z0, 7)
    env = SlabDielectricEnvironment(cell, solvent='water', z_center=zc, z_half_width=z0)

    M = env.rank2_matrix(k)
    u = np.stack([np.exp(k[:, None] * ((z - zc)[None, :] - z0)),
                  np.exp(-k[:, None] * ((z - zc)[None, :] + z0))], axis=1)
    rank2 = np.einsum('kmn,kmz,knw->kzw', M, u, u)
    exact = reaction_kernel_mixed(env, k, z, z)
    ok = check(np.abs(rank2 - exact).max() / np.abs(exact).max() < 1e-13,
               'rank-2 factorization == closed-form three-layer kernel',
               f'{np.abs(rank2 - exact).max() / np.abs(exact).max():.1e}')

    one = SlabDielectricEnvironment(cell, eps_top=4.0, eps_bot=1.0,
                                    z_center=0.0, z_half_width=z0)
    zz = z - zc
    got = reaction_kernel_mixed(one, k, zz, zz)
    beta = (4.0 - 1) / (4.0 + 1)
    img = -(2 * np.pi / k)[:, None, None] * beta * np.exp(
        -k[:, None, None] * (2 * z0 - zz[None, :, None] - zz[None, None, :]))
    ok &= check(np.abs(got - img).max() / np.abs(img).max() < 1e-13,
                'one dielectric side == a single image charge',
                f'{np.abs(got - img).max() / np.abs(img).max():.1e}')

    for ea, eb in ((1.7764, 1.7764), (2.5, 1.0), (4.0, 9.0)):
        sheet = SlabDielectricEnvironment(cell, eps_top=ea, eps_bot=eb, z_center=0.0,
                                          z_half_width=1e-7, allow_static_eps=True)
        total = 2 * np.pi / k + reaction_kernel_mixed(sheet, k, np.zeros(1), np.zeros(1))[:, 0, 0]
        ref = (2 * np.pi / k) * 2.0 / (ea + eb)
        err = np.abs(total / ref - 1).max()
        ok &= check(err < 1e-5, f'thin-sheet limit eps=({ea}, {eb}) -> 2/(eps1+eps2)',
                    f'rel {err:.1e}')

    vac = SlabDielectricEnvironment(cell, eps=1.0, z_center=0.0, z_half_width=z0)
    ok &= check(np.abs(reaction_kernel_mixed(vac, k, z, z)).max() == 0.0,
                'eps = 1 gives an identically zero kernel')
    assert ok


def test_metal_substrate(cell):
    env = SlabDielectricEnvironment(cell, solvent='water', eps_bot=np.inf,
                                    z_center=0.0, z_half_width=3.0)
    b_top, b_bot = env.beta
    ok = check(b_bot == 1.0 and abs(b_top - (1.7764 - 1) / (1.7764 + 1)) < 1e-3,
               'a metal electrode is eps = inf, reflection coefficient 1',
               f'beta = ({b_top:.4f}, {b_bot:.4f})')
    try:
        SlabDielectricEnvironment(cell, eps_top=np.inf, eps_bot=np.inf, z_half_width=3.0)
    except ValueError:
        ok &= check(True, 'two facing conductors are refused')
    else:
        ok &= check(False, 'two facing conductors are refused')
    assert ok


def test_measure(cell):
    """reaction_field_form against a mixed-representation numerical evaluation."""
    aux = make_auxcell(cell)
    Gv, Gvbase, kws = cell.get_Gv_weights(cell.mesh)
    gpar, gz, wz, shape = _planar_grid(cell, cell.mesh)
    area = inplane_cell_area(cell)
    env = SlabDielectricEnvironment(cell, solvent='water', z_center=0.0, z_half_width=3.5)

    q = np.zeros(3)
    auxG = ft_ao.ft_ao(aux, Gv, kpt=q)
    fast = reaction_field_form(env, auxG, auxG, q, gpar, gz, wz, area, np.zeros((len(gz), len(gz))))

    n_par, n_z, naux = len(gpar), len(gz), auxG.shape[1]
    wq = wz * 2 * np.pi * area                      # the G_z quadrature weight itself
    zgrid = np.linspace(-env.z_half_width, env.z_half_width, 601)
    simp = np.ones(len(zgrid))
    simp[1:-1:2], simp[2:-1:2] = 4, 2
    simp *= (zgrid[1] - zgrid[0]) / 3
    chi3 = auxG.reshape(n_par, n_z, naux)
    kpar = np.linalg.norm(q[None, :2] + gpar[:, :2], axis=1)
    slow = np.zeros((naux, naux), dtype=complex)
    for g in range(n_par):
        if kpar[g] < 1e-8:
            continue                                # zero momentum: left out in both
        chi_z = np.einsum('z,zP,zg->gP', wq / (2 * np.pi), chi3[g],
                          np.exp(1j * np.outer(gz, zgrid)))
        vt = reaction_kernel_mixed(env, kpar[g:g + 1], zgrid, zgrid)[0]
        slow += (1 / area) * np.einsum('gP,g,gh,h,hQ->PQ',
                                       chi_z.conj(), simp, vt, simp, chi_z)
    scale = np.abs(fast).max()
    ok = check(np.abs(fast - slow).max() / scale < 1e-7,
               'measure + factorization == independent mixed-representation route',
               f'{np.abs(fast - slow).max() / scale:.1e}')
    ok &= check(np.abs(fast - fast.conj().T).max() / scale < 1e-12,
                'the reaction-field metric is Hermitian')
    w = np.linalg.eigvalsh(0.5 * (fast + fast.conj().T))
    ok &= check(w.max() < 1e-10 * scale,
                'the reaction-field metric is negative semi-definite',
                f'largest eigenvalue {w.max():.1e} vs |dJ|max {scale:.1f}')
    assert ok


def _cohsex_pattern(dfints):
    """The (sum_virt - sum_occ) contraction of ONE integral set, unsymmetrized
    -- the reference for how non-Hermitian the underlying G-space build already
    is at this mesh (see solvent_cohsex_kpts)."""
    nk, nmo = dfints.nkpts, dfints.nmo
    out = np.zeros((nk, nmo, nmo), dtype=complex)
    for kn in range(nk):
        for kp in range(nk):
            L1, L2 = dfints.Lblock(kn, kp), dfints.Lblock(kp, kn)
            o, v = slice(0, dfints.nocc[kp]), slice(dfints.nocc[kp], nmo)
            out[kn] += 0.5 * (np.einsum('Ppa,Paq->pq', L1[:, :, v], L2[:, v, :])
                              - np.einsum('Ppi,Piq->pq', L1[:, :, o], L2[:, o, :])) / nk
    return out


def test_vacuum_and_signs(cell, mf, coulG):
    bare = build_dfintegrals_coulG(mf, coulG_fn=coulG)
    ref = _cohsex_pattern(bare)
    bare_asym = max(np.abs(ref[k] - ref[k].conj().T).max()
                    for k in range(bare.nkpts)) / np.abs(ref).max()
    vac_env = SlabDielectricEnvironment(cell, eps=1.0, z_center=0.0, z_half_width=4.0)
    vac = build_dfintegrals_screened(mf, vac_env, coulG_fn=coulG)
    d = max(np.abs(vac.L[q] - bare.L[q]).max() for q in range(bare.nkpts))
    ok = check(d < 1e-13, 'eps = 1 leaves L equal to the bare build', f'{d:.1e}')

    shifts = {}
    for tag, kw in (('water', dict(solvent='water')),
                    ('water|metal', dict(solvent='water', eps_bot=np.inf))):
        env = SlabDielectricEnvironment(cell, z_center=0.0, z_half_width=4.0, **kw)
        scr = build_dfintegrals_screened(mf, env)
        sigma = solvent_cohsex_kpts(bare, scr)
        herm = max(np.abs(sigma[k] - sigma[k].conj().T).max() for k in range(bare.nkpts))
        ok &= check(herm < 1e-14 * np.abs(sigma).max(),
                    f'{tag}: Sigma^solv is Hermitian', f'{herm:.1e}')
        # ... and the pre-symmetrization asymmetry must stay at the level the
        # bare G-space build already has at this mesh, not exceed it by an
        # order of magnitude -- that would mean the screening introduced its own.
        raw = _cohsex_pattern(scr)
        raw_asym = max(np.abs(raw[k] - raw[k].conj().T).max()
                       for k in range(bare.nkpts)) / np.abs(raw).max()
        ok &= check(raw_asym < 10 * bare_asym,
                    f'{tag}: screening adds no non-Hermiticity of its own',
                    f'{raw_asym:.1e} vs bare {bare_asym:.1e}')
        nocc = bare.nocc[0]
        diag = np.array([np.diag(sigma[k]).real for k in range(bare.nkpts)])
        ok &= check((diag[:, :nocc] > 0).all() and (diag[:, nocc:] < 0).all(),
                    f'{tag}: occupied up, virtual down (image-charge signs)',
                    f'occ {diag[:, :nocc].mean() * HARTREE_TO_EV:+.3f}, '
                    f'virt {diag[:, nocc:].mean() * HARTREE_TO_EV:+.3f} eV')
        shifts[tag] = abs(diag[:, :nocc].mean())
    ok &= check(shifts['water|metal'] > 1.5 * shifts['water'],
                'a metal electrode screens harder than water',
                f"{shifts['water|metal'] / shifts['water']:.2f}x")
    assert ok


def test_inplane_folding():
    """The in-plane-BZ-area vs cell-volume normalization test."""
    prim, mf_p = make_slab(1, [2, 2, 1], [13, 13, 72])
    sup, mf_s = make_slab(2, [1, 1, 1], [26, 26, 72])
    cg_p, cg_s = make_coulG_slab(prim, [2, 2, 1]), make_coulG_slab(sup, [1, 1, 1])
    ok = check(abs(cg_p.slab_constant - cg_s.slab_constant) < 1e-8,
               'folded pair shares one constant', f'{cg_p.slab_constant:.8f} Ha')
    ok &= check(abs(mf_p.e_tot - mf_s.e_tot / 4) < 1e-6,
                'mean field folds', f'{abs(mf_p.e_tot - mf_s.e_tot / 4):.1e}')

    rel = {}
    for tag, kw in (('bare', None),
                    ('screened', dict(solvent='water', eps_bot=np.inf))):
        ec = []
        for cell, mf, cg, n in ((prim, mf_p, cg_p, 1), (sup, mf_s, cg_s, 4)):
            if kw is None:
                dfints = build_dfintegrals_coulG(mf, coulG_fn=cg)
            else:
                env = SlabDielectricEnvironment(cell, z_center=0.0,
                                                z_half_width=4.0, **kw)
                dfints = build_dfintegrals_screened(mf, env, coulG_fn=cg)
            ec.append(ri_rpa_ecorr_from_dfints(dfints, nw=24) / n)
        rel[tag] = abs(ec[0] - ec[1]) / abs(ec[0])
        print(f'       {tag:9s}: Ec/cell primitive {ec[0]:.10f}  supercell {ec[1]:.10f}')
    # The screened kernel must fold as well as the bare one does; the bare
    # number is the SCF/mesh floor, not a property of the screening.
    assert ok & check(rel['screened'] < 3 * max(rel['bare'], 1e-12),
                      'the SCREENED kernel folds as exactly as the bare one',
                      f"screened {rel['screened']:.1e} vs bare {rel['bare']:.1e}")


def _cavity(cell, half_width):
    return SlabDielectricEnvironment(cell, solvent='water', eps_bot=np.inf, z_center=0.0, z_half_width=half_width)


def test_overtight_cavity_is_refused(cell, mf, coulG):
    """By the density outside, before any integral: whether the metric turns indefinite as well depends on
    the fitting basis."""
    with mock.patch.object(pbc_solvent_screening, 'gspace_ri_factors', side_effect=AssertionError('integrals were built')):
        for half_width in (0.9, 1.6):
            env = _cavity(cell, half_width)
            leak = env.leaked_density_fraction(mf)
            for basis in (EVEN_TEMPERED, 'weigend'):
                with pytest.raises(ValueError, match='outside the cavity') as err:
                    build_dfintegrals_screened(mf, env, coulG_fn=coulG, auxbasis=basis)
            assert check(leak > PBC_CAVITY_LEAK_MAX and f'{leak:.1%}' in str(err.value) and 'z_half_width' in str(err.value),
                         'an over-tight cavity is refused, not silently over-screened', f'leaked density {leak:.1%}')


def test_a_tight_cavity_warns_and_a_wide_one_does_not(cell, mf, coulG):
    flags, tight = [], _cavity(cell, 1.8)
    leak = tight.leaked_density_fraction(mf)
    with collecting(flags), pytest.warns(DensityOutsideCavity, match='outside the cavity'):
        got = build_dfintegrals_screened(mf, tight, coulG_fn=coulG)
    assert np.isfinite(got.L[0]).all() and [entry['flag'] for entry in flags] == ['slab_density_outside_cavity']
    assert check(0.09 < leak < PBC_CAVITY_LEAK_MAX and f'{leak:.1%}' in flags[0]['message'],
                 'just below the bar it runs and says so', f'leaked density {leak:.1%}')
    wide = _cavity(cell, 4.0)
    with collecting(flags), warnings.catch_warnings():
        warnings.simplefilter('error', DensityOutsideCavity)
        build_dfintegrals_screened(mf, wide, coulG_fn=coulG)
    leak = wide.leaked_density_fraction(mf)
    assert check(len(flags) == 1 and leak < 0.1 * PBC_CAVITY_LEAK_WARN, 'a wide one says nothing', f'leaked density {leak:.2%}')


def test_a_cavity_without_a_dielectric_is_not_asked_for_its_width(cell, mf, coulG):
    """eps = 1 on both sides: no reaction field, so none that leaves anything out."""
    env = SlabDielectricEnvironment(cell, eps=1.0, z_center=0.0, z_half_width=1.6)
    assert env.leaked_density_fraction(mf) > PBC_CAVITY_LEAK_MAX
    flags = []
    with collecting(flags):
        got = build_dfintegrals_screened(mf, env, coulG_fn=coulG)
    assert flags == []
    bare = build_dfintegrals_coulG(mf, coulG_fn=coulG)
    assert check(all(np.array_equal(a, b) for a, b in zip(got.L, bare.L)), 'a tight cavity in vacuum gives the bare integrals')


def test_the_density_outside_counts_both_spins(cell, mf):
    env, whole = _cavity(cell, 1.8), np.asarray(mf.mo_occ)
    want = env.leaked_density_fraction(mf)
    both = mf.to_uhf()
    assert np.ndim(both.mo_occ) == 3
    got = env.leaked_density_fraction(both)
    assert check(abs(got - want) < 1e-12, 'a spin-unrestricted copy has the same density outside', f'{got:.6f}')
    # filled differently: spin up as the closed shell, spin down in the next level
    up, down = 0.5 * whole, 0.5 * whole[:, ::-1]
    c = np.asarray(mf.mo_coeff)
    apart = SimpleNamespace(cell=cell, kpts=mf.kpts, mo_coeff=(c, c), mo_occ=(up, down))
    together = SimpleNamespace(cell=cell, kpts=mf.kpts, mo_coeff=c, mo_occ=up + down)
    got, want = (env.leaked_density_fraction(x) for x in (apart, together))
    assert check(abs(got - want) < 1e-12, 'and so has one with other levels in each spin', f'{got:.6f}')


def _two_atoms(distance, height=30.0):
    return pgto.M(atom=[('H', (0, 0, 0)), ('H', (0, 0, distance))], a=np.diag([8.0, 8.0, height]), unit='B', dimension=2,
                  basis='gth-szv', pseudo='gth-pade', verbose=0, mesh=[13, 13, 61])


def test_a_cavity_kept_while_the_atoms_move():
    """Two hydrogen atoms 1.4 bohr apart fill the cavity; pulled to 4.6 bohr in the same cavity a fifth of the density is
    outside, and it is refused as with an environment made there. One made for another height of the cell is refused."""
    moved = _two_atoms(4.6)
    kpts = moved.make_kpts([1, 1, 1])
    s, c = np.linalg.eigh(moved.pbc_intor('int1e_ovlp', kpts=kpts)[0])
    bonding = (c / np.sqrt(s))[:, ::-1]
    mf = SimpleNamespace(cell=moved, kpts=kpts, mo_coeff=np.array([bonding]), mo_occ=np.array([[2.0, 0.0]]),
                         mo_energy=np.array([[-0.5, 0.1]]))
    kept, new, other = (SlabDielectricEnvironment(cell, solvent='water', z_center=0.7, z_half_width=4.0)
                        for cell in (_two_atoms(1.4), moved, _two_atoms(4.6, height=34.0)))
    leak = kept.leaked_density_fraction(mf)
    assert check(leak == new.leaked_density_fraction(mf) and 0.2 < leak < 0.22, 'the atoms are those of the mean field', f'{leak:.1%}')
    with mock.patch.object(pbc_solvent_screening, 'gspace_ri_factors', side_effect=AssertionError('integrals were built')):
        with pytest.raises(ValueError, match='outside the cavity'):
            build_dfintegrals_screened(mf, kept)
        with pytest.raises(ValueError, match='lattice vectors') as err:
            build_dfintegrals_screened(mf, other)
    assert '34.0' in str(err.value) and '30.0' in str(err.value)


def test_the_density_outside_a_cavity_in_closed_form():
    """Two Gaussian orbitals exp(-r^2) at two heights, filled differently at each k-point. The density of each along z is
    a Gaussian of exponent 2, whose part between two planes is a difference of error functions. The cavity is around neither
    of them, and around another image of the slab as well."""
    heights, height = (17.0, 21.0), 40.0
    cell = pgto.M(atom=[('He', (0.0, 0.0, z)) for z in heights], a=np.diag([9.0, 9.0, height]), unit='B', dimension=2,
                  basis={'He': [[0, [1.0, 1.0]]]}, mesh=[11, 11, 61], verbose=0)
    kpts = cell.make_kpts([2, 1, 1])
    norms = [np.sqrt(np.diag(s).real) for s in cell.pbc_intor('int1e_ovlp', kpts=kpts)]
    occupations = np.array([[2.0, 0.6], [1.4, 0.0]])
    mf = SimpleNamespace(cell=cell, kpts=kpts, mo_coeff=np.array([np.diag(1.0 / n) for n in norms]), mo_occ=occupations)

    def inside(z, center, half_width):
        return 0.5 * (erf(np.sqrt(2.0) * (center + half_width - z)) - erf(np.sqrt(2.0) * (center - half_width - z)))

    weights = occupations.sum(axis=0) / occupations.sum()
    for center, half_width in ((18.0, 1.5), (17.0, 2.0), (19.0, 2.5)):
        want = 1.0 - sum(w * inside(z, center, half_width) for w, z in zip(weights, heights))
        for image in (0.0, -height):
            env = SlabDielectricEnvironment(cell, eps=2.0, z_center=center + image, z_half_width=half_width, allow_static_eps=True)
            got = env.leaked_density_fraction(mf)
            assert check(abs(got - want) < 1e-8, 'the density outside, in closed form', f'{got:.8f}, {want:.8f}')


def test_angstrom_and_bohr_give_the_same_factors(cell, mf, coulG):
    in_bohr = pgto.M(atom=[(cell.atom_symbol(i), r) for i, r in enumerate(cell.atom_coords())],
                     a=cell.lattice_vectors(), unit='B', basis=cell.basis, pseudo=cell.pseudo,
                     dimension=2, mesh=cell.mesh, verbose=0)
    same_orbitals = SimpleNamespace(cell=in_bohr, kpts=mf.kpts, mo_coeff=mf.mo_coeff,
                                    mo_energy=mf.mo_energy, mo_occ=mf.mo_occ)
    L = [build_dfintegrals_screened(
             m, SlabDielectricEnvironment(m.cell, solvent='water', z_center=0.0,
                                          z_half_width=4.0), coulG_fn=coulG).L
         for m in (mf, same_orbitals)]
    err = max(np.abs(a - b).max() / np.abs(a).max() for a, b in zip(*L))
    assert check(err < 1e-7, 'one slab in Angstrom and in bohr: the same factors', f'{err:.1e}')


def test_reaction_field_of_a_gaussian_is_the_image_charge():
    """One conductor at z = z0. The function exp(kz) averages over a Gaussian to its
    value at the centre times exp(k^2/4a), and the in-plane transform of the Gaussian
    is exp(-k^2/4a), so per in-plane momentum k a Gaussian of charge Q at distance d
    from the conductor has the reaction energy -(2 pi/k) exp(-2 k d) Q^2 / A."""
    side, height, z0, z = 8.0, 40.0, 5.0, 1.5                       # bohr
    cell = pgto.M(atom=[('He', (0.0, 0.0, z * BOHR_TO_ANGSTROM))],
                  a=np.diag([side, side, height]) * BOHR_TO_ANGSTROM, dimension=2,
                  basis={'He': [[0, [2.0, 1.0]]]}, mesh=[13, 13, 161], verbose=0)
    mf = SimpleNamespace(cell=cell, kpts=np.zeros((1, 3)), mo_coeff=np.ones((1, 1, 1)),
                         mo_energy=np.zeros((1, 1)), mo_occ=np.full((1, 1), 2.0))
    env = SlabDielectricEnvironment(cell, eps_top=np.inf, eps_bot=1.0, z_center=0.0,
                                    z_half_width=z0)
    q = 0.25 * cell.reciprocal_vectors()[0]
    Gv = cell.get_Gv_weights(cell.mesh)[0]
    seen = {}

    def one_transfer(cell, aux, mo_coeff, kpts, coulG_fn, extra, inv_sqrt):
        auxG = ft_ao.ft_ao(aux, Gv, kpt=q)
        seen['dJ'] = extra(auxG, np.zeros((len(Gv), 1, 1)), q)[0]
        seen['charge'] = ft_ao.ft_ao(aux, np.zeros((1, 3)))[0, 0].real
        return iter(())

    with mock.patch.object(pbc_solvent_screening, 'gspace_ri_factors', one_transfer):
        build_dfintegrals_screened(mf, env, auxbasis={'He': [[0, [2.0, 1.0]]]})
    k = np.linalg.norm(q[:2] + _planar_grid(cell, cell.mesh)[0][:, :2], axis=1)
    image = -np.sum(2 * np.pi / k * np.exp(-2 * k * (z0 - z))) / side ** 2
    got = seen['dJ'][0, 0].real / seen['charge'] ** 2
    assert check(abs(got / image - 1) < 1e-4, 'a Gaussian beside a conductor sees its image',
                 f'{got:.8f} against {image:.8f} Ha')


def test_the_default_cavity_knows_the_elements():
    widths = []
    for kw in (dict(basis='sto-3g'), dict(basis='gth-szv', pseudo='gth-pade')):
        for symbol in ('C', 'O'):
            cell = pgto.M(atom=f'{symbol} 0 0 0', a=np.diag([4.0, 4.0, 20.0]), dimension=2,
                          mesh=[5, 5, 5], spin=0, verbose=0, **kw)
            widths.append(SlabDielectricEnvironment(cell, eps=1.0).z_half_width)
    # 1.2 times the radii of Bondi, 1.70 and 1.52 Angstrom
    want = 1.2 * np.array([1.70, 1.52, 1.70, 1.52]) / BOHR_TO_ANGSTROM
    assert check(np.abs(widths - want).max() < 1e-3,
                 'the default cavity is that of the elements, pseudopotential or not',
                 str(np.round(widths, 3)))


def _gaussian_shift(n, z, eps_top):
    """(energy, image, without zero momentum) of a Gaussian charge at height z in a cavity
    of half width 5 bohr with a dielectric above, on an n x n mesh: the reaction energy
    per charge squared, that of the point image, and the sum without q + G_par = 0."""
    side, z0 = 8.0, 5.0
    cell = pgto.M(atom=[('He', (0.0, 0.0, z))], a=np.diag([side, side, 40.0]), unit='B', dimension=2,
                  basis={'He': [[0, [2.0, 1.0]]]}, mesh=[13, 13, 161], verbose=0)
    env = SlabDielectricEnvironment(cell, eps_top=eps_top, eps_bot=1.0, z_center=0.0, z_half_width=z0,
                                    allow_static_eps=True)
    aux = make_auxcell(cell, {'He': [[0, [2.0, 1.0]]]})
    Gv = cell.get_Gv_weights(cell.mesh)[0]
    gpar, gz, wz, _ = _planar_grid(cell, cell.mesh)
    line = SlabInteraction(cell, [n, n, 1], env).reaction_line(gz)
    charge = ft_ao.ft_ao(aux, np.zeros((1, 3)))[0, 0].real
    total = np.zeros(2)
    for q in cell.make_kpts([n, n, 1]):
        auxG = ft_ao.ft_ao(aux, Gv, kpt=q)
        for i, kernel in enumerate((line, np.zeros_like(line))):
            dJ = reaction_field_form(env, auxG, auxG, q, gpar, gz, wz, inplane_cell_area(cell), kernel)
            total[i] += dJ[0, 0].real / charge ** 2 / n ** 2
    return total[0], -env.beta[0] / (2 * (z0 - z)), total[1]


def test_the_mesh_sum_is_the_whole_image_charge():
    ok = True
    for eps_top in (2.0, np.inf):
        for z in (0.0, 1.5):
            off = []
            for n in (1, 2, 3):
                got, image, without = _gaussian_shift(n, z, eps_top)
                off.append(abs(got / image - 1))
                print(f'       eps {eps_top} z {z} {n}x{n}: {got:.6f}, image {image:.6f}, '
                      f'without zero momentum {without:.6f} Ha')
            ok &= check(off[2] < 5e-3 and off[2] < off[0] and off[0] < 0.1,
                        f'eps {eps_top}, height {z}: the mesh sum is the image charge', f'{off}')
            ok &= check(_gaussian_shift(1, z, eps_top)[2] / image < 0.5,
                        'and without zero momentum most of it is missing')
    assert ok


def test_a_damped_kernel_beside_a_reaction_field_is_refused(cell, mf):
    env = SlabDielectricEnvironment(cell, solvent='water', z_center=0.0, z_half_width=4.0)
    r0, beta, _ = nyquist_params(cell, KMESH)
    for kernel, text in ((make_coulG_damped(r0, beta), 'undamped Coulomb kernel of the same slab'),
                         (make_coulG_slab(cell, [3, 3, 1]), 'made for a 3x3x1 k-mesh')):
        with pytest.raises(ValueError, match=text):
            build_dfintegrals_screened(mf, env, coulG_fn=kernel)


def random_factors(mo_occ, seed, naux=60):
    """PBCDFIntegrals with random L^{k1,k2} on a ring of k-points, k2 = k1 + q,
    that obey L^{k2,k1}_{P,qp} = conj(L^{k1,k2}_{P,pq}) exactly."""
    rng = np.random.default_rng(seed)
    nk, nmo = mo_occ.shape
    L = np.zeros((nk, nk, naux, nmo, nmo), dtype=complex)       # [q, k1]
    for k1 in range(nk):
        for k2 in range(k1, nk):
            A = rng.normal(size=(naux, nmo, nmo)) + 1j * rng.normal(size=(naux, nmo, nmo))
            if k1 == k2:
                A = A + A.conj().transpose(0, 2, 1)
            L[(k2 - k1) % nk, k1] = A
            L[(k1 - k2) % nk, k2] = A.conj().transpose(0, 2, 1)
    ring = (np.arange(nk)[:, None] + np.arange(nk)) % nk
    energies = np.tile(np.arange(nmo, dtype=float), (nk, 1))
    return PBCDFIntegrals(list(L), ring, energies, mo_occ, np.zeros((nk, 3)))


def test_fractional_occupations_match_the_sum_over_all_levels():
    # a metal's k-points: some levels partly filled, all full, an empty level
    # below a partly filled one
    mo_occ = np.array([[2.0, 1.6, 0.3, 0.0], [2.0, 2.0, 2.0, 2.0], [1.9, 0.0, 0.7, 0.0]])
    bare, screened = random_factors(mo_occ, 1), random_factors(mo_occ, 2)
    nk, nmo = mo_occ.shape
    ref = np.zeros((nk, nmo, nmo), dtype=complex)
    for k in range(nk):
        for kp in range(nk):
            for m in range(nmo):
                for dfints, sign in ((screened, 1.0), (bare, -1.0)):
                    pm = dfints.L[(kp - k) % nk][k][:, :, m]
                    mq = dfints.L[(k - kp) % nk][kp][:, m, :]
                    ref[k] += sign * 0.5 * (1.0 - mo_occ[kp, m]) / nk * (pm.T @ mq)
    err = np.abs(solvent_cohsex_kpts(bare, screened) - ref).max() / np.abs(ref).max()
    assert check(err < 1e-12, 'Sigma^solv == the sum over all levels, weight (1 - f)/2',
                 f'{err:.1e}')


def test_a_half_filled_level_contributes_nothing():
    mo_occ = np.array([[2.0, 2.0, 0.0, 0.0], [2.0, 1.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]])
    k_half, m_half = 1, 1
    bare, screened = random_factors(mo_occ, 3), random_factors(mo_occ, 4)
    sigma = solvent_cohsex_kpts(bare, screened)
    for dfints in (bare, screened):                  # take the level out of every sum
        for k in range(len(mo_occ)):
            dfints.Lblock(k, k_half)[:, :, m_half] = 0.0
            dfints.Lblock(k_half, k)[:, m_half, :] = 0.0
    diff = np.abs(sigma - solvent_cohsex_kpts(bare, screened))
    diff[k_half, m_half, :] = diff[k_half, :, m_half] = 0.0     # its own elements went too
    err = diff.max() / np.abs(sigma).max()
    assert check(err < 1e-12, 'a level with f = 1 contributes nothing to Sigma^solv',
                 f'{err:.1e}')


def _run(label, fn, *args):
    """Run one check, report, and KEEP GOING -- see the note in
    tests/test_pbc_occupations.py: which checks fail TOGETHER is the diagnosis,
    so one failure must not hide the rest."""
    print(f'\n-- {label}')
    try:
        fn(*args)
        return True
    except AssertionError as err:
        print(f'   FAILED: {err}' if str(err) else '   FAILED')
        return False


if __name__ == '__main__':
    cell_, mf_ = make_slab(1, KMESH, MESH)
    coulG_ = make_coulG_slab(cell_, KMESH)

    all_ok = True
    all_ok &= _run('1. kernel algebra', test_kernel_algebra, cell_)
    all_ok &= _run('2. metal electrode', test_metal_substrate, cell_)
    all_ok &= _run('3. measure and factorization', test_measure, cell_)
    all_ok &= _run('4/6. vacuum invariant and Sigma^solv signs',
                   test_vacuum_and_signs, cell_, mf_, coulG_)
    all_ok &= _run('7. over-tight cavity',
                   test_overtight_cavity_is_refused, cell_, mf_, coulG_)
    all_ok &= _run('7. a tight and a wide cavity', test_a_tight_cavity_warns_and_a_wide_one_does_not, cell_, mf_, coulG_)
    all_ok &= _run('7. no dielectric', test_a_cavity_without_a_dielectric_is_not_asked_for_its_width, cell_, mf_, coulG_)
    all_ok &= _run('7. both spins', test_the_density_outside_counts_both_spins, cell_, mf_)
    all_ok &= _run('7. the density outside', test_the_density_outside_a_cavity_in_closed_form)
    all_ok &= _run('9. the unit of the lattice', test_angstrom_and_bohr_give_the_same_factors,
                   cell_, mf_, coulG_)
    all_ok &= _run('9. image charge', test_reaction_field_of_a_gaussian_is_the_image_charge)
    all_ok &= _run('10. default cavity', test_the_default_cavity_knows_the_elements)
    all_ok &= _run('11. the whole image charge', test_the_mesh_sum_is_the_whole_image_charge)
    all_ok &= _run('11. a damped kernel', test_a_damped_kernel_beside_a_reaction_field_is_refused,
                   cell_, mf_)
    all_ok &= _run('8. partly filled levels',
                   test_fractional_occupations_match_the_sum_over_all_levels)
    all_ok &= _run('8. a half-filled level', test_a_half_filled_level_contributes_nothing)
    all_ok &= _run('5. in-plane supercell folding', test_inplane_folding)

    print('\nALL PASSED' if all_ok else '\nFAILURES DETECTED')
    sys.exit(0 if all_ok else 1)
