"""H2, water and ammonia for the scGW vertex tests: mean fields, RI tensors, and G of a mean field
on an `IRPair`, all in the MO basis."""
import numpy as np
from pyscf import dft, gto, scf

from src.Base.utils.grids.ir_pair import IRPair
from src.Base.utils.grids.time_frequency import TimeFrequencyGrid
from src.SingleReference.GW.dyson import build_G_from_F, ir_grid_rule
from src.SingleReference.GW.scgw_sigma import build_B_ri

AUX = 'cc-pvdz-ri'
GEOMETRY = {'h2': 'H 0 0 0; H 0 0 0.74',
            'water': 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692',
            'ammonia': [('N', (0.0, 0.0, 0.0))] + [
                ('H', (0.9377 * np.cos(phi), 0.9377 * np.sin(phi), -0.3816))
                for phi in 2.0 * np.pi * np.arange(3) / 3.0]}


def mean_field(name, basis='cc-pvdz', xc=None, fitted=False):
    """A tightly converged RHF (or RKS with xc) of a molecule of GEOMETRY, fitted: J and K on AUX."""
    mol = gto.M(atom=GEOMETRY[name], basis=basis, verbose=0)
    mf = scf.RHF(mol) if xc is None else dft.RKS(mol, xc=xc)
    if fitted:
        mf = mf.density_fit(auxbasis=AUX)
    mf.conv_tol = 1e-12
    mf.kernel()
    assert mf.converged
    return mf


def ri_tensor(mf, auxbasis=AUX):
    return build_B_ri(mf.mol, mf.mo_coeff, auxbasis)


def midgap(mf):
    nocc = mf.mol.nelectron // 2
    return 0.5 * (mf.mo_energy[nocc - 1] + mf.mo_energy[nocc])


def ir_grids(mf, beta, factor=3.0):
    """The fermion and boson IR grids at omega_max = factor max|eps - mu|, with
    the Matsubara sampling of the scGW cycle."""
    omega_max = factor * np.abs(mf.mo_energy - midgap(mf)).max()
    reach = ir_grid_rule(mf.mo_energy, mf.mol.nelectron // 2, beta, omega_max)[2]
    return tuple(TimeFrequencyGrid.ir(beta, omega_max, statistics=stat, n_matsubara_factor=reach)
                 for stat in ('fermion', 'boson'))


def mean_field_g(mf, beta, factor=3.0):
    """(grids, IRPair, G(i.omega), G(tau)) of the mean field, G(tau) in closed form."""
    grids = ir_grids(mf, beta, factor)
    ir = IRPair(*grids)
    e = mf.mo_energy - midgap(mf)
    G = build_G_from_F(0.0, ir.iw['fermion'],
                       np.zeros((ir.nw('fermion'), len(e), len(e)), dtype=complex), np.diag(e))
    # G(tau) = -exp(-e tau) / (1 + exp(-beta e))
    g = -np.exp(-np.multiply.outer(ir.tau, e) - np.logaddexp(0.0, -beta * e))
    return grids, ir, G, np.einsum('kp,pq->kpq', g, np.eye(len(e)))
