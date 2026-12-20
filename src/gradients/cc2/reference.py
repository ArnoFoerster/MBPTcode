"""The CC2 front end: the ee-cc3 RI-CC2 kernels on the force engine's own factors.

A `CC2Reference` takes a density-fitted RHF mean field (a pyscf object, or the `mf` of an HFState / MP2State, so the
external field (h, e) of a solvation loop is already in its core Hamiltonian and orbitals), the frozen core count and
the correlation fit, and builds

  - the active factors b[Q, p, q] of the correlation fit (the factors the tiled force engine reads, or with `ri`
    the dense engine's whole RI factors B[nf + p, nf + q, Q]), so that the energy and its derivative pieces are one
    function of one set of factors, and the active orbital energies eps, the input of
    `dfbase.space.DFSpace` (bare h = diag(eps) - G[b], dfbase.space.core_hamiltonian);
  - the CC2 ground state on singles alone, T2 made per occupied tile (`CC2Reference.ground`), and, per spin, the
    CC2 roots (cc2.model.CC2.roots on singles) refined on the folded problem to Numerics.cc3.cc2_root_residual
    (folded_roots.polish): omega, the right and left singles r1, l1 with the unfolded <L|R> = 1; no doubles vector.

Nothing doubles-sized and one set of n^2 naux factors beside the dressed ones is held: b comes from the correlation
fit one auxiliary block at a time (`fitted_active_factors`; the whole RI factors only if the dense force engine asks,
`ri`), and every spin's driver shares one dressed Hamiltonian (`dressed_hamiltonian`), which the force releases
between the roots and the multiplier iterations (`release_dressed`) and makes again with the same bits.

E_CC2 = E_HF + E_c: E_HF is the mean field's own energy (its JK fit, its field), E_c the RI correlation energy. An
excitation energy omega is against E_CC2 (method label 'cc2'); never mixed with E_MP2 or E_KS.

Complex roots: CC2 roots of the same symmetry can coalesce and turn complex near a crossing (Koehn and Tajti, JCP
127, 044105 (2007)). A root whose polish does not converge, or whose left and right vectors overlap weakly
(|<L|R>| of the unit vectors below CC2_BIORTHOGONAL_MIN), is flagged 'cc2_near_complex_root' and kept.
"""
import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import CC2_TILE_ELEMENTS
from src.Base.numerics.numerics import required_numerics
from src.SingleReference.CC.cc2.model import CC2
from src.SingleReference.CC.cc3.space import EESpace
from src.SingleReference.CC.dfbase.space import EECC3NotConverged, core_hamiltonian
from src.Solvers.diis import update_or_restart
from src.gradients import df_correlation_force as dcf

METHOD = 'cc2'


class CC2RootWarning(RuntimeWarning):
    """A CC2 root that did not polish to the cc3 section's cc2_root_residual, or whose left and right vectors nearly
    lost their overlap (a near-complex pair); kept and flagged."""


def active_factors(B, nf):
    """b[Q, p, q] of the active orbitals from the engine's B[p, q, Q]."""
    return np.ascontiguousarray(B[nf:, nf:, :].transpose(2, 0, 1))


def fitted_active_factors(mol, mf, nf, auxbasis):
    """b [Q, p, q] of the active orbitals (the nf lowest dropped) in the correlation fit auxbasis, the factors the
    tiled force engine reads (distributed_df.correlation_df, rank 0's metric factor over the current communicator),
    transformed one auxiliary block of EE_RI_AUX_CHUNK rows at a time: no AO or whole-MO factor array beside b."""
    from pyscf import lib
    from src.Base.factorization.distributed_df import correlation_df
    from src.Base.numerics.constants import EE_RI_AUX_CHUNK
    from src.Base.utils.parallel.mpi_grid import current_comm
    with_df = correlation_df(mol, auxbasis, mf.max_memory, current_comm())
    C = np.ascontiguousarray(np.asarray(mf.mo_coeff)[:, nf:])
    n = C.shape[1]
    naux = with_df.get_naoaux()
    b = np.empty((naux, n, n))
    p0 = 0
    for blk in with_df.loop(blksize=EE_RI_AUX_CHUNK):
        ao = lib.unpack_tril(blk)
        p1 = p0 + ao.shape[0]
        np.matmul(C.T, np.matmul(ao, C), out=b[p0:p1])
        p0 = p1
    if p0 != naux:
        raise RuntimeError(f'the DF loop returned {p0} of {naux} auxiliary rows')
    return b


class ReferenceFactors:
    """The tiled force engine's factors (the `f` of df_factors.DFFactors, ee_ri_fold.RIFactors' layouts) read from
    the active factors b [Q, p, q] of a CC2Reference: LT = B^P_ia and BooP = B^P_ij as views, B^P_ab per auxiliary
    chunk on demand; no second copy of the factors."""

    def __init__(self, b, eps, no):
        self.b, self.no = b, no
        self.naux, self.nv = b.shape[0], b.shape[1] - no
        self.eo, self.ev = np.asarray(eps[:no], float), np.asarray(eps[no:], float)
        self.LT, self.BooP = b[:, :no, no:], b[:, :no, :no]

    @property
    def L(self):
        return np.ascontiguousarray(self.LT).reshape(self.naux, -1).T

    @property
    def Boo(self):
        return self.BooP.transpose(1, 2, 0)

    def bvv(self, c, p0, p1):
        """B^P_ab of the auxiliary chunk [p0, p1) as [a, P, b], contiguous (c, the chunk's number, unused)."""
        return np.ascontiguousarray(self.b[p0:p1, self.no:, self.no:].transpose(1, 0, 2))


def kernel_numerics(numerics):
    """The run's Numerics as the ee-cc3 kernels of a CC2 force read it: the object itself where its ground state
    tolerance is at most its cc3.cc2_ground_tol and its CC2 roots are singles only (cc3.cc2_route 'folded'), else
    derived once with the tolerance tightened to it (a force needs the amplitude equations converged well below the
    multiplier tolerance) and the singles-only roots (the force remakes their doubles per tile)."""
    change = {}
    if numerics.cc3.ground_conv_tol > numerics.cc3.cc2_ground_tol:
        change['ground_conv_tol'] = numerics.cc3.cc2_ground_tol
    if numerics.cc3.cc2_route != 'folded':
        change['cc2_route'] = 'folded'
    if not change:
        return numerics
    return numerics.derive('the CC2 force: ground state to cc2_ground_tol, roots on singles', cc3=change)


class CC2Reference:
    """RI-CC2 on a density-fitted RHF mean field (module docstring). mf: converged, density-fitted; frozen: core
    orbitals left out of the correlation; auxbasis: the correlation fit; numerics: the calculation's one Numerics,
    required (its cc3 section sets the ee-cc3 kernels; the ground state is converged to at most cc3.cc2_ground_tol,
    `kernel_numerics`)."""

    def __init__(self, mol, mf, frozen, auxbasis, numerics=None, ri=None):
        dcf.jk_fit(mf)
        self.mol, self.mf, self.nf, self.auxbasis = mol, mf, int(frozen), auxbasis
        self.numerics = required_numerics(numerics, 'CC2Reference')
        self.nocc = mol.nelectron // 2
        self.no = self.nocc - self.nf
        self._ri, self._auxmol = ri, None
        if ri is None:
            self.b = fitted_active_factors(mol, mf, self.nf, auxbasis)
        else:
            self.b = active_factors(ri.B, self.nf)
        self.eps = np.asarray(mf.mo_energy, float)[self.nf:]
        self.f = np.diag(self.eps)
        self._kernel_numerics = kernel_numerics(self.numerics)
        self.h1 = core_hamiltonian(self.eps, self.b, self.no)
        self._drivers = {}
        self.e_c = None
        # the ground-state multipliers tbar of E_CC2 (cc2_folded.FoldedState.ground_multipliers), solved once, and
        # the folded Lagrangian's state (cc2_folded.state)
        self.tbar = None
        self.folded_state = None
        self._t1 = None
        self._hd, self._bh = None, None

    @property
    def ri(self):
        """The dense force engine's whole RI factors (df_correlation_force.RIFactors), made only when that engine
        asks for them."""
        if self._ri is None:
            self._ri = dcf.RIFactors(self.mol, self.mf, self.auxbasis, self.numerics)
        return self._ri

    @property
    def auxmol(self):
        """The correlation fit's auxiliary molecule."""
        if self._ri is not None:
            return self._ri.auxmol
        if self._auxmol is None:
            from pyscf import df as pyscf_df
            self._auxmol = pyscf_df.addons.make_auxmol(self.mol, self.auxbasis)
        return self._auxmol

    def factor_provider(self, aux_chunk=None):
        """The tiled force engine's factor provider (df_factors.DFFactors) on this reference's own active factors
        (ReferenceFactors), the auxiliary chunks dealt over the current communicator's ranks
        (ee_ri_fold.aux_chunks)."""
        from src.Base.utils.parallel.mpi_grid import current_comm
        from src.SingleReference.ADC.eeADC.ee_ri_fold import aux_chunks
        from src.gradients.df_factors import DFFactors
        comm = current_comm()
        size = 1 if comm is None else comm.Get_size()
        chunks, owners = aux_chunks(self.b.shape[0], self.b.shape[1] - self.no, size, aux_chunk)
        return DFFactors(ReferenceFactors(self.b, self.eps, self.no), comm, chunks, owners)

    @property
    def t1(self):
        """The CC2 ground state's singles (vir, occ) once ground() solved it, else None."""
        return self._t1

    def driver(self, spin='singlet'):
        """The ee-cc3 space of one spin (dfbase.space.DFSpace), on this reference's ground state: every spin's space
        shares the one dressed Hamiltonian (dressed_hamiltonian) and holds no doubles."""
        if spin not in self._drivers:
            d = EESpace(self.h1, self.b, self.eps, self.no, spin, numerics=self._kernel_numerics)
            if self.e_c is not None:
                d.set_amplitudes(self._t1, None, label='cc2', hd=self.dressed_hamiltonian())
            self._drivers[spin] = d
        return self._drivers[spin]

    def ground(self):
        """E_c of CC2 (the correlation energy against the RI reference energy), solved once."""
        if self.e_c is None:
            self._ground()
        return self.e_c

    def _ground(self):
        """The CC2 ground state on singles alone: the steps of cc2.model.CC2.ground (Jacobi
        on D1, DIIS on T1, to the kernel numerics' ground_conv_tol) with T2 = -(ai|bj)^ / D2 made per occupied tile
        (cc2.kernel.CC2Fold without a stored t2ab) and the factors dressed into one buffer: no doubles-sized array,
        one dressed factor set."""
        from pyscf import lib
        from src.SingleReference.CC.cc2.kernel import CC2Fold
        num = self._kernel_numerics.cc3
        e_ref = self.driver('singlet').e_ref
        d1 = self.eps[self.no:, None] - self.eps[None, :self.no]
        t1 = np.zeros_like(d1)

        def fresh():
            diis = lib.diis.DIIS()
            diis.space, diis.incore = num.diis_space, True
            return diis
        diis = fresh()
        converged = False
        for _ in range(num.ground_max_cycle):
            hd = self._dress(t1)
            r1, energy = CC2Fold(hd, self.eps, self.no, 1).ground()
            res = float(np.max(np.abs(r1)))
            if res < num.ground_conv_tol:
                converged = True
                break
            x, diis = update_or_restart(diis, (t1 - r1 / d1).ravel(), -(r1 / d1).ravel(), fresh, 'cc2 ground state')
            t1 = x.reshape(d1.shape)
        if not converged:
            hd = self._dress(t1)
            energy = CC2Fold(hd, self.eps, self.no, 1).ground()[1]
            flag('ee_cc3_ground_not_converged', f'cc2 ground state not converged in {num.ground_max_cycle} '
                 f'cycles (max|r| {res:.2e}); the last iterate is kept', EECC3NotConverged)
        self._t1, self._hd = t1, hd
        for d in self._drivers.values():
            d.set_amplitudes(t1, None, label='cc2', hd=hd)
        self.e_c = float(energy - e_ref)

    def _dress(self, t1):
        """The T1-dressed Hamiltonian (dfbase.hamiltonian.dressed) with its factors (1 - T) b (1 + T) made per auxiliary
        block into one buffer, which every dressing of this reference overwrites."""
        from src.SingleReference.CC.dfbase.hamiltonian import DFHamiltonian, fock, t1_matrix
        n, naux = len(self.eps), self.b.shape[0]
        t = t1_matrix(t1, n)
        c, d = np.eye(n) - t, np.eye(n) + t
        if self._bh is None:
            self._bh = np.empty_like(self.b)
        step = max(1, CC2_TILE_ELEMENTS // (n * n))
        for q0 in range(0, naux, step):
            q1 = min(q0 + step, naux)
            np.matmul(np.matmul(c, self.b[q0:q1]), d, out=self._bh[q0:q1])
        f = fock(c @ self.h1 @ d, [(self._bh, self._bh)], self.no)
        return DFHamiltonian({'aa': f, 'bb': f}, {spin: [(self._bh, self._bh)] for spin in ('aaaa', 'abab', 'bbbb')},
                             self.no)

    def dressed_hamiltonian(self):
        """The ground state's T1-dressed Hamiltonian, shared by every driver; made again from the ground state's T1
        (the same bits) after release_dressed."""
        self.ground()
        if self._hd is None:
            self._hd = self._dress(self._t1)
        return self._hd

    def release_dressed(self):
        """Drop the dressed Hamiltonian, its factor buffer and the drivers (which hold it and their own CC2Fold
        layouts), n^2 naux and more, between the roots and the force; the next driver or dressed_hamiltonian call
        makes them again from the ground state's T1 with the same bits."""
        self._hd, self._bh, self._drivers = None, None, {}

    @property
    def e_hf(self):
        return float(self.mf.e_tot)

    @property
    def e_cc2(self):
        return self.e_hf + self.ground()

    def roots(self, spin, nstates, polish=True):
        """CC2 roots of one spin, lowest first: folded_roots.polish's [dict(omega, spin, r1, l1 (ee-cc3 layout,
        normalized on the unfolded <L|R> = 1), residual, converged, biorthogonal)]; polish=False: the ee-cc3 roots on
        singles as solved (residual norm EE_CC3_RES_TOL)."""
        from src.gradients.cc2 import folded_roots
        self.ground()
        raw = CC2(self.driver(spin)).roots(nstates)
        return folded_roots.polish(self, spin, raw) if polish else raw
