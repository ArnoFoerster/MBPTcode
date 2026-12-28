"""The environment side of state-specific solvation: a polarizable medium seen
through its induced charges, with no knowledge of the electronic structure.

The self-consistent loops of `src.environments.solvation_loop` talk to the medium only
through this contract (`ReactionField`); the electronic-structure side only
through the state models of `src.gradients.state_models`. A medium is a
set of sites carrying induced charges q that answer the solute's potential V on
those sites linearly,

    q = Q V,        Q symmetric negative semi-definite,

in two parts on two time scales: the fast response (the medium's electrons,
optical) and the static one (fast plus the slow reorientation). The solute sees
the charges as a one-electron operator plus a constant (their interaction with
the nuclei). Nothing else is asked of a medium, so a continuum (here), a
polarizable embedding (induced dipoles on sites) or any other linear medium
plugs into the same loops.

The contract:

    nsites                         number of response sites
    site_keys()                    one integer per site naming the place it
                                   stands for, the same at every geometry
                                   (a continuum: its atom and the point of
                                   that atom's angular grid), so charges
                                   carried to another geometry go to the
                                   sites they were found on
                                   (src.environments.solvation_loop.carried)
    potential(dm)                  V_tot on the sites: nuclei minus the
                                   electrons of the AO density dm (spin-summed)
    electronic_potential(dm)       the electrons' part alone (density differences)
    charges(V, response)           Q V, response 'static' or 'fast'
    operator(q)                    (h, e): the AO one-electron operator of the
                                   charges q and their interaction with the nuclei
    response_matrix(response)      the dense Q (gates, first-order terms)
    response_solve(q, response)    Q^-1 q (the free energy's quadratic term),
                                   Q factorized once per field and response
    interaction(response)          the medium at one response as a dressing of
                                   the Coulomb interaction (v + vtilde,
                                   `SolventScreening`), or None for a medium
                                   that answers nothing
    transition_environment()       the object a method's linear-response term
                                   (the fast answer to a transition density)
                                   reads, or None when the method has none
    identity()                     what the medium is (model, eps, cavity sites),
                                   the key a loop's checkpoint is written for
    force(dm)                      d/dR [(1/2) V(dm)^T Q_s V(dm)] at a fixed AO
                                   density (sites, nuclei and basis moving)
    transition_force(dm)           d/dR [(1/2) V_e(dm)^T Q_f V_e(dm)] of the
                                   electrons of dm alone (a transition density)
    charge_force(dm, q)            d/dR [q . V_tot(dm)] at fixed charges q and
                                   AO density dm (the sites moving with their
                                   atoms): the electrostatic force of given
                                   charges, e.g. a loop's residual; nuclei
                                   False: of the electrons of dm alone
    response_force(a, b, response) d/dR [a^T Q b] at fixed site vectors a, b:
                                   the medium's own geometry dependence
    scf_continuum()                the medium at eps_static as a solvated
                                   SCF's continuum (pyscf's), for the
                                   response of a ground state equilibrated
                                   in it (src.gradients.scf_loop_response)

force, transition_force and charge_force take a symmetric AO density (a
non-symmetric one is refused,
src.environments.pcm_derivatives.potential_integral_gradient) and are refused
on a medium whose sites do not move with the atoms (a continuum around an
enclosing shell: `differentiable` False).

By the stationarity of the free energy in the charges, the force of an
equilibrated state is the method's force in the fixed charges (the external
operator's own derivative left out) plus force(D_eff) plus, for a method with
an LR term, its weighted transition_force (src.environments.solvation_loop.force).
"""
from contextlib import contextmanager
from typing import Protocol

import numpy as np
import scipy.linalg
from pyscf.dft import gen_grid
from pyscf.solvent import pcm as pyscf_pcm
from pyscf.solvent.grad import pcm as pcm_grad

from src.Base.environment_seam import attach_cavity_comm, cavity_comm, detach_cavity_comm
from src.Base.utils.parallel.mpi_grid import current_comm
from src.environments.pcm_derivatives import (bound_pyscf_pcm_blocks,
                                              potential_integral_gradient,
                                              solvation_gradient,
                                              solver_bilinear_gradient)
from src.environments.pcm_factorization import factorize_once, release_tiles
from src.Base.utils.record_io import record_hash
from src.environments.solvent_screening import (SolventScreening, pcm_radii_table,
                                                symmetrized_response)

RESPONSES = ('static', 'fast')
CAVITY_KEYS = ('lebedev_order', 'vdw_scale', 'r_probe', 'radii_table', 'radius_set')


def surface_site_keys(surface):
    """The site keys of a pyscf cavity (`ContinuumField.site_keys`): each
    site's unit normal is a row of the angular grid of its sphere, copied
    bit for bit, so its point is found by those bits; refused where one is
    not."""
    ng = int(surface['ng'])
    unit = np.ascontiguousarray(gen_grid.MakeAngularGrid(ng)[:, :3])
    point = {row.tobytes(): k for k, row in enumerate(unit)}
    normals = np.ascontiguousarray(surface['norm_vec'], dtype=float)
    keys = np.empty(normals.shape[0], dtype=np.int64)
    for atom, (p0, p1) in enumerate(surface['gslice_by_atom']):
        for i in range(p0, p1):
            k = point.get(normals[i].tobytes())
            if k is None:
                raise ValueError(f'cavity site {i} of atom {atom}: its normal is no '
                                 f'point of the {ng}-point angular grid')
            keys[i] = atom * ng + k
    return keys


def _cavity_of(env):
    """The cavity settings of a SolventScreening."""
    cavity = env.cavity_settings
    return {k: cavity[k] for k in CAVITY_KEYS}


class ReactionField(Protocol):
    """See the module docstring."""

    nsites: int

    def site_keys(self): ...

    def potential(self, dm): ...

    def electronic_potential(self, dm): ...

    def charges(self, V, response='static'): ...

    def operator(self, q): ...

    def response_matrix(self, response='static'): ...

    def response_solve(self, q, response='static'): ...

    def interaction(self, response='static'): ...

    def transition_environment(self): ...

    def identity(self): ...

    def force(self, dm, response='static'): ...

    def transition_force(self, dm, response='fast'): ...

    def charge_force(self, dm, q, nuclei=True): ...

    def response_force(self, a, b, response='static'): ...

    def scf_continuum(self): ...


@contextmanager
def _split_cavity(p):
    """The continuum `p` with the region's communicator attached
    (`attach_cavity_comm`) for the block, so each rank evaluates only its
    share of the cavity tiles and the result is the same bits at every rank
    count (src.environments.pcm_factorization). The solvation loop calls the
    potential, the operator and the forces on every rank at the same point
    of every cycle, which is what the reduction needs. Nothing is attached
    serially, or where an enclosing block already attached one.

    The tiles go with the block (`release_tiles`). A loop asks for them twice
    a cycle, and between the two stand an SCF, the excited state and its
    force: kept there, they add up to PCM_CAVITY_CACHE_GB a rank to each of
    those peaks, where evaluating them again takes seconds."""
    comm = current_comm()
    split = (comm is not None and comm.Get_size() > 1
             and cavity_comm(p) is None)
    if split:
        attach_cavity_comm(p, comm)
    try:
        yield p
    finally:
        if split:
            detach_cavity_comm(p)
        release_tiles(p)


class ContinuumField:
    """A polarizable continuum (pyscf's PCM: IEF-PCM, C-PCM, COSMO, SS(V)PE)
    on one cavity, answering at eps_static ('static') and eps_inf ('fast').

    Built from a `SolventScreening`, whose cavity settings it copies, so the
    surface is the one its linear-response term and its ground-state SCF use.
    Charges follow pyscf's symmetrized response, Q = (K^-1 R + R^T K^-T) / 2.
    Over ranks the potential, the operator and the forces split the cavity
    tiles over the region's communicator (`_split_cavity`), the same bits as
    serially; no tile is kept between two calls."""

    def __init__(self, mol, eps_static, eps_inf, method='IEF-PCM',
                 cavity=None, new_pcm=None, transition=None, differentiable=True,
                 static_interaction=None):
        if eps_static < eps_inf:
            raise ValueError(f'eps_static {eps_static} below eps_inf {eps_inf}')
        self.mol = mol
        self.eps = {'static': float(eps_static), 'fast': float(eps_inf)}
        self.method = method
        self._cavity = dict(cavity or {})
        self._new_pcm = new_pcm or pyscf_pcm.PCM
        self._transition = transition
        # builds the static response's `SolventScreening` when asked for it
        self._static_interaction = static_interaction
        self.differentiable = bool(differentiable)
        self._pcm = {r: self._build(self.eps[r]) for r in RESPONSES}
        self._Q = {}
        self._Q_factor = {}
        self.nsites = self._pcm['static'].surface['grid_coords'].shape[0]
        self._site_keys = None

    @classmethod
    def from_environment(cls, env, mol=None):
        """The continuum of a SolventScreening (its eps_static, its optical
        eps, its cavity); its linear-response term reads `env` itself."""
        mol = env.mol if mol is None else mol
        if env.eps_static is None:
            raise ValueError('the continuum has no eps_static: an equilibrium '
                             'reaction field needs one')
        return cls(mol, env.eps_static, env.eps_optical, env.method, _cavity_of(env),
                   env.new_pcm,
                   transition=_answering_at(env, mol, env.eps_optical),
                   differentiable=env.differentiable,
                   static_interaction=lambda: _answering_at(env, mol,
                                                            env.eps_static))

    def _build(self, eps):
        p = self._new_pcm(self.mol)
        p.eps, p.method, p.verbose = eps, self.method, 0
        for k, v in self._cavity.items():
            if k not in ('radius_set', 'radii_table'):
                setattr(p, k, v)
        p.radii_table = pcm_radii_table(self._cavity)
        bound_pyscf_pcm_blocks(p)
        p.build()
        factorize_once(p)
        return p

    def site_keys(self):
        """atom * ng + k for every site: the atom whose sphere carries it and
        the point k of the ng-point angular grid it stands on. The cavity keeps
        only the points of each sphere whose switching weight is not
        negligible, so the count and the order of its sites change along a
        walk while these keys do not."""
        if self._site_keys is None:
            self._site_keys = surface_site_keys(self._pcm['static'].surface)
        return self._site_keys

    def electronic_potential(self, dm):
        p = self._pcm['static']
        with _split_cavity(p):
            return -p._get_v(np.asarray(dm)[None])[0]

    def potential(self, dm):
        return self._pcm['static'].v_grids_n + self.electronic_potential(dm)

    def response_matrix(self, response='static'):
        if response not in self._Q:
            self._Q[response] = symmetrized_response(self._pcm[response])
        return self._Q[response]

    def response_solve(self, q, response='static'):
        """Q^-1 q by a Cholesky factor of -Q (Q is negative definite for eps
        > 1), factorized once per response. At eps = 1, Q = 0: the only
        charges are zero and so is their quadratic term."""
        q = np.asarray(q, float)
        if response not in self._Q_factor:
            Q = self.response_matrix(response)
            self._Q_factor[response] = (None if not np.any(Q)
                                        else scipy.linalg.cho_factor(-Q))
        if self._Q_factor[response] is None:
            if np.any(q):
                raise ValueError(f'nonzero charges in a {response} response that is '
                                 'zero (eps = 1)')
            return np.zeros_like(q)
        return -scipy.linalg.cho_solve(self._Q_factor[response], q)

    def charges(self, V, response='static'):
        return self.response_matrix(response) @ np.asarray(V)

    def operator(self, q):
        q = np.asarray(q, float)
        p = self._pcm['static']
        with _split_cavity(p):
            return p._get_vmat(q[None])[0], float(q @ p.v_grids_n)

    def transition_environment(self):
        return self._transition

    def interaction(self, response='static'):
        """The `SolventScreening` of one response on this cavity (module
        docstring): v + vtilde at eps_inf ('fast', the object the
        linear-response term reads) or at eps_static, built on first use."""
        if response not in RESPONSES:
            raise ValueError(f'response={response!r}: one of {RESPONSES}')
        if response == 'fast':
            out = self._transition
        else:
            if callable(self._static_interaction):
                self._static_interaction = self._static_interaction()
            out = self._static_interaction
        if out is None:
            raise ValueError('this continuum was not built from a '
                             'SolventScreening (`from_environment`), so it has '
                             'no interaction to dress')
        return out

    def identity(self):
        """What this medium is, for a checkpoint's key: the model, both
        dielectric constants, the cavity settings (a radius table of one's
        own by its digest; the radius set by name unless it is the modified
        Bondi set, which a key without a name has always meant) and a digest
        of its sites and their areas."""
        surf = self._pcm['static'].surface
        cavity = {k: v for k, v in self._cavity.items()
                  if not (k == 'radius_set' and v == 'bondi')}
        return dict(medium='continuum', method=self.method,
                    eps_static=self.eps['static'], eps_inf=self.eps['fast'],
                    cavity={k: (None if v is None else
                                record_hash(np.asarray(v, float))
                                if isinstance(v, np.ndarray) else str(v))
                            for k, v in sorted(cavity.items())},
                    sites=record_hash((np.asarray(surf['grid_coords'], float),
                                       np.asarray(surf['area'], float))))

    def _require_differentiable(self):
        if not self.differentiable:
            raise ValueError('this continuum is not differentiable in the nuclear '
                             'coordinates (an enclosing shell\'s spheres do not move '
                             'with the atoms): no force on it')

    def force(self, dm, response='static'):
        """d/dR [(1/2) q . V_tot] at fixed dm, q = Q V_tot (pyscf's PCM force:
        nuclei, the integrals of the moving basis, the cavity's own)."""
        self._require_differentiable()
        p = self._pcm[response]
        p._intermediates.pop('dm', None)
        with _split_cavity(p):
            return solvation_gradient(p, np.asarray(dm), comm=cavity_comm(p))

    def transition_force(self, dm, response='fast'):
        """d/dR [(1/2) q . V_e] at fixed dm with the nuclear potential left
        out: the medium's part of an LR term 2 t^T Q t (weight 4)."""
        self._require_differentiable()
        p = self._pcm[response]
        dm = np.asarray(dm)
        v_n = p.v_grids_n
        try:
            p.v_grids_n = np.zeros_like(v_n)
            p._intermediates.pop('dm', None)
            with _split_cavity(p):
                return (potential_integral_gradient(p, dm, comm=cavity_comm(p))
                        + pcm_grad.grad_solver(p, dm))
        finally:
            p.v_grids_n = v_n
            p._intermediates.pop('dm', None)

    def charge_force(self, dm, q, nuclei=True):
        """d/dR [q . V_tot(dm)] at fixed q and dm: the nuclei's and the
        electrons' interaction with the charges, the basis and the sites
        moving (pyscf's `grad_nuc` and `grad_qv` with the charges given).
        nuclei False: of q . V_e(dm), the electrons' alone."""
        self._require_differentiable()
        p = self._pcm['static']
        q = np.asarray(q, float)
        dm = np.asarray(dm)
        p._intermediates.pop('dm', None)
        # its cavity blocks over the ranks, the same bits at every rank count
        with _split_cavity(p):
            out = potential_integral_gradient(p, dm, q_sym=q,
                                              comm=cavity_comm(p))
            if nuclei:
                out = np.asarray(pcm_grad.grad_nuc(p, dm, q_sym=q)) + out
        p._intermediates.pop('dm', None)
        return out

    def response_force(self, a, b, response='static'):
        """d/dR [a^T Q b] at fixed site vectors a and b: the cavity's own
        derivative of the symmetrized response (both orders of pyscf's
        K^-1 R, `pcm_derivatives.solver_bilinear_gradient`)."""
        self._require_differentiable()
        p = self._pcm[response]
        a, b = np.asarray(a, float), np.asarray(b, float)
        return 0.5 * (solver_bilinear_gradient(p, a, b)
                      + solver_bilinear_gradient(p, b, a))

    def continuum(self, response):
        """A fresh pyscf continuum at this response's dielectric constant on
        this cavity, built as the medium's own (module docstring)."""
        self._require_differentiable()
        return self._build(self.eps[response])

    def scf_continuum(self):
        """A fresh pyscf continuum at eps_static on this cavity, built as the
        medium's own (module docstring)."""
        return self._build(self.eps['static'])


class NoMedium:
    """The gas phase as a medium with no sites: every loop of
    src.environments.solvation_loop then converges in its second cycle to the bare
    state, so gas-phase and solvated runs share one code path."""

    nsites = 0
    differentiable = True

    def __init__(self, mol):
        self.mol = mol

    def site_keys(self):
        return np.zeros(0, dtype=np.int64)

    def potential(self, dm):
        return np.zeros(0)

    def electronic_potential(self, dm):
        return np.zeros(0)

    def charges(self, V, response='static'):
        return np.zeros(0)

    def operator(self, q):
        return np.zeros((self.mol.nao, self.mol.nao)), 0.0

    def response_matrix(self, response='static'):
        return np.zeros((0, 0))

    def response_solve(self, q, response='static'):
        return np.zeros(0)

    def transition_environment(self):
        return None

    def interaction(self, response='static'):
        return None

    def identity(self):
        return dict(medium='none')

    def force(self, dm, response='static'):
        return np.zeros((self.mol.natm, 3))

    def transition_force(self, dm, response='fast'):
        return np.zeros((self.mol.natm, 3))

    def charge_force(self, dm, q, nuclei=True):
        return np.zeros((self.mol.natm, 3))

    def response_force(self, a, b, response='static'):
        return np.zeros((self.mol.natm, 3))

    def scf_continuum(self):
        return None


def _answering_at(env, mol, eps):
    """The SolventScreening of env's cavity answering at `eps` alone (no
    eps_static): at eps_inf, what a method's LR term reads when the reaction
    field of its states is handled by the loop and not by a solvated SCF."""
    return SolventScreening(mol, eps=eps, allow_static_eps=True,
                            method=env.method, cavity_atoms=env.cavity_atoms,
                            cavity_unit='Bohr', **_cavity_of(env))
