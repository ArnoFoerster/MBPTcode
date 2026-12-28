"""The analytic nuclear Hessian of a state equilibrated in a continuum, the
second derivative of `solvation_loop`'s G_eq, and the derivative of the
state's dipole moment.

At the loop's charges q the state sees a one-electron operator h(q). With its
matrix over the atomic orbitals held, the state's energy is one function of the
nuclei whose Hessian the gas-phase code takes (`hessian_engine`). What is left
enters along each nuclear coordinate y as a one-electron operator: the total
change of h(q),

    w^y = h(q)^[y] + h(Q v dD^y) ,

[y] the derivative at the fixed relaxed density D, v the potential of a density
on the cavity's sites and dD^y the total change of D. The density answers
linearly,

    dD^y = R_y + R[w^y] ,

R_y along the nuclei at the held operator and R[w] along an operator, which
gives one linear equation for the induced charges p^y = Q v dD^y,

    p^y - Q v R[h(p^y)] = Q v (R_y + R[h(q)^[y]]) ,

solved for every coordinate in one space (`cphf.solve_many`). Then

    G^xy = E^xy|h + S^xy[D] + F^x[w^y] + B^x[D, dD^y] ,

S the continuum's energy at the fixed density D, F^x[w] the change of the
state's force with the operator w and B^x[D, dD] that of the continuum's force
with the density (`pcm_second_derivatives`).

response 'equilibrium': every charge follows, the derivative of G_eq's force.
'fast': the orientational charges are held and only the electronic ones, at
eps_inf, follow: the curvature a molecular vibration feels, the one to compare
with infrared spectra and to take rates on. It is the second derivative of
`solvation_loop`'s G_fast, whose convention is that each site's charge is held
and rides with its atom. At a stationary point of G_eq both gradients vanish,
and with K = d2G/dq_s2 > 0 and C = d2G/dq_s dR

    H_eq = H_fast - C^T K^-1 C :

no curvature of the fast one is the smaller, and only the equilibrium one tells
a minimum of G_eq from a saddle.

The dipole's derivative comes from the same densities,

    dmu/dR = Z - Tr[r dD^y] - Tr[D r^y] ,

the solute's own moment, without the field the cavity adds to the light's.

States: a state model with `held_operator_response`: the mean field
(`state_models.HFState`) and a GW-BSE state or its ground state
(`gwbse.state_model.GWBSEState`), a singlet's linear-response term included
(`rpa.dressed_exchange`).

Over several ranks the coordinates are divided (`Base.utils.parallel
.shared_columns`): each rank holds the state whole.
"""
import numpy as np

from src.Base.numerical_flags import flag
from src.Base.pyscf import cphf
from src.Base.utils.parallel.mpi_grid import lockstep
from src.Base.utils.parallel.shared_columns import in_step, shared
from src.environments.pcm_second_derivatives import CURVATURES
from src.environments.solvation_loop import (SolvationNotConverged,
                                             require_field_lr)
from src.gradients.hessian_engine import (mean_field_hessian,
                                          reference_columns)
from src.gradients.isdf_second_derivative import ranks_share_mean_field_columns
from src.gradients.orbital_tangents import density_tangent

WHAT = 'the Hessian of a solvated state'


class HeldOperatorResponse:
    """A state at the held operator of its last call: its Hessian there, and
    the changes of its force and relaxed density along nuclear directions and
    one-electron operators. A state model builds it
    (`held_operator_response`).

    mf: its mean field; raw: the `MOTangents` of mf; held: the correlated
    part's `LagrangianColumns` and tangents the canonical ones it stands on,
    None for a mean field alone; record: what the diagnostics carry."""

    def __init__(self, mf, raw, tangents=None, held=None, record=None):
        self.mf, self.mol = mf, mf.mol
        self.nocc = self.mol.nelectron // 2
        self.n = 3 * self.mol.natm
        self.raw, self.held = raw, held
        self.tangents = raw if tangents is None else tangents
        self.record = {} if record is None else record

    def hessian(self):
        """The pieces that need no response: (natm, natm, 3, 3)."""
        out = mean_field_hessian(self.mf, self.raw)
        return out if self.held is None else out + self.held.fixed()

    def nuclear(self):
        """(columns (3 natm, natm, 3), dD (3 natm, nao, nao)) along every
        nuclear coordinate; the mean field's columns are in `hessian`."""
        unit = np.eye(self.n).reshape(-1, self.mol.natm, 3)
        return shared(lambda part: self._along(
            [(v, self.tangents.nuclear(v)) for v in part], mean_field=False),
            unit)

    def operators(self, ws):
        """(columns (k, natm, 3), dD (k, nao, nao)) along k real symmetric
        operators over the atomic orbitals."""
        still = np.zeros((self.mol.natm, 3))
        return shared(lambda part: self._along([(still, self.tangents.field(
            w, WHAT, canonical=self.held is not None)) for w in part]), ws)

    def _along(self, along, mean_field=True):
        C = self.mf.mo_coeff
        dD = np.array([density_tangent(C, f.rotation, self.nocc)
                       for _, f in along])
        columns = (reference_columns(self.mf, self.tangents,
                                     [f for _, f in along])
                   if mean_field else np.zeros((len(along), self.mol.natm, 3)))
        if self.held is not None:
            relaxed = []
            columns = columns + self.held.columns(along, relaxed)
            dD = dD + np.array(relaxed)
        return columns, dD


def _operators(field, charges):
    return [field.operator(q)[0] for q in charges]


def dipole_derivative(mol, dm, dD):
    """(natm, 3, 3), d mu_b / dR_Aa in e, of the density dm, dD (3 natm, nao,
    nao) its total change along each coordinate."""
    with mol.with_common_orig((0.0, 0.0, 0.0)):
        r = mol.intor_symmetric('int1e_r', comp=3)
        moment = mol.intor('int1e_irp', comp=9).reshape(3, 3, mol.nao, mol.nao)
    out = -np.einsum('bmn,kmn->kb', r, dD, optimize=True).reshape(
        mol.natm, 3, 3)
    for atom, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        # an AO moves with its nucleus: d/dR = -d/dr of the function
        out[atom] += 2.0 * np.einsum('bamn,mn->ab', moment[:, :, :, p0:p1],
                                     dm[:, p0:p1])
        out[atom] += mol.atom_charge(atom) * np.eye(3)
    return out


def solvated_hessian(state, field, result, numerics, response='equilibrium'):
    """(d2G/dR dR (natm, natm, 3, 3), diagnostics) of `state` at its converged
    loop `result` in `field` (module docstring), unsymmetrized. diagnostics:
    'response', 'dipole_derivative' (natm, 3, 3) and the excited chain's
    record."""
    return solvated_hessians(state, field, result, numerics,
                             (response,))[response]


def solvated_hessians(state, field, result, numerics, responses):
    """{response: `solvated_hessian` of it}: the state's own part and its
    response to the nuclei are formed once, the continuum's equation is solved
    for each."""
    for response in responses:
        if response not in CURVATURES:
            raise ValueError(
                f'response={response!r}: one of {sorted(CURVATURES)}')
    if not result.converged:
        flag('solvation_hessian_on_unconverged_loop',
             'the Hessian of G_eq is taken on a solvation loop that did not '
             'converge (its last cycle)', SolvationNotConverged)
    build = getattr(state, 'held_operator_response', None)
    if build is None:
        raise NotImplementedError(
            f'{WHAT}: {type(state).__name__} has no analytic Hessian; a mean '
            'field and a GW-BSE state do')
    require_field_lr(state, field)
    D = state(*field.operator(result.q)).dm_eff
    with ranks_share_mean_field_columns(state.mf):
        at = build(numerics, WHAT)
        held = at.hessian(), *at.nuclear()
        out = {response: _second_derivative(at, held, field, D, numerics,
                                            response)
               for response in responses}
    return {response: lockstep((hess, dict(at.record, response=response,
                                           dipole_derivative=polar)))
            for response, (hess, polar) in out.items()}


def _second_derivative(at, held, field, D, numerics, response):
    """(Hessian, dipole derivative) of `solvated_hessian` from the state's
    `HeldOperatorResponse`, what it gives without the continuum (its Hessian,
    the columns and the densities along the nuclei) and its relaxed density."""
    hess, nuclear, dD = held
    natm = at.mol.natm
    if field.nsites:
        medium = CURVATURES[response](field, D)
        w = medium.operator().reshape(at.n, *D.shape)

        def induced(densities):
            return shared(lambda part: (np.array(
                [medium.answer(d) for d in part]),), densities)[0]

        p = induced(dD + at.operators(w)[1])
        with in_step():
            p = cphf.solve_many(
                lambda x: -induced(at.operators(_operators(field, x))[1]),
                np.ones(field.nsites), p, numerics)
        columns, answered = at.operators(w + np.array(_operators(field, p)))
        dD = dD + answered
        nuclear = nuclear + columns + shared(lambda part: (np.array(
            [medium.force_change(d) for d in part]),), dD)[0]
        hess = hess + medium.fixed()
    # columns[y] is the force along x: the second index pair is the direction
    hess = hess + nuclear.reshape(natm, 3, natm, 3).transpose(2, 0, 3, 1)
    return hess, dipole_derivative(at.mol, D, dD)
