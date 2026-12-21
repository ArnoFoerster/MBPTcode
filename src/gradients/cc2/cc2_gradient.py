"""Nuclear forces of RI-CC2 states on an RHF reference: the ground state E_CC2 and an excited state
E_CC2 + omega, singlet or triplet (the Ms = 0 component), on the dense or the tiled force engine.

The Lagrangian (Haettig, JCP 118, 7751 (2003): ground state; Koehn and Haettig, JCP 119, 5021 (2003): excited
states; the folded doubles of RI-CC2 unfolded, so the doubles block is the diagonal D2 of the canonical f):

    ground:   L_0 = E_c(t) + tbar . Omega(t),            tbar A = -eta,              eta = dE_c/dt;
    excited:  L_X = E_c(t) + <L| A(t) |R> + tbar_X . Omega(t),
              tbar_X A = -(eta + xi),  xi = d<L|A(t)|R>/dt,   <L|R> = 1,

stationary in t, tbar, L, R and omega (biorthogonal right and left eigenvectors of the CC2 Jacobian A = dOmega/dt at
the CC2 amplitudes). Both are functions of the active Fock matrix f and DF factors B only (h = f - G[B]), so the
force is the method-general engine's (df_correlation_force, dense; df_correlation_force_tiled) on

    gamma = sym(dL/df),   Gamma^P_pq = dL/dB^P_pq    (active blocks, the full MO layout),

which solves the orbital Z-vector (virtual-occupied and frozen-core-active pairs) and contracts the derivative
integrals. The pieces are cc2_folded.lagrangian_pieces: the reverse pass of folded_lagrangian with only singles
stored and solved, every doubles quantity (T2, the roots' doubles, the multipliers' doubles) made per occupied tile;
<L| A(t) |R> and its derivatives are that reverse pass, with w = L, differentiated along R (dual numbers: base and
tangent), exact.

Conventions. S0 is E_CC2 = E_HF + E_c everywhere (method 'cc2'); an excited state's energy is E_CC2 + omega.
"""
from src.gradients import df_correlation_force as dcf
from src.gradients import df_correlation_force_tiled as tcf
from src.gradients.isdf_mean_field import mean_field_skeleton_force
from src.gradients.cc2.cc2_folded import lagrangian_pieces
from src.gradients.cc2.reference import CC2Reference


def force_root(ref, spin, root, picked=None):
    """The root dict a CC2 force differentiates: `picked` (a root dict of ref.roots, as a state model picked it)
    or root number `root` of the Numerics.cc3.cc2_nroots lowest of `spin` (None: root + 1)."""
    if picked is not None:
        return picked
    n = ref.numerics.cc3.cc2_nroots
    n = int(root) + 1 if n is None else n
    if not 0 <= int(root) < n:
        raise ValueError(f'root {root} of cc2_nroots={n}: the solve never returns it')
    return ref.roots(spin, n)[root]


def reference_for(mol, mf, frozen, auxbasis, numerics, ref):
    """The CC2Reference a force stands on: `ref` (whose Numerics the force then reads; another object handed in
    beside it is refused) or a new one on `numerics`."""
    if ref is None:
        return CC2Reference(mol, mf, frozen, auxbasis, numerics)
    if numerics is not None and numerics is not ref.numerics:
        raise ValueError('a CC2 force on a given reference reads its Numerics: pass numerics=None or the '
                         "reference's own object")
    return ref


def cc2_force(mol, mf, frozen, auxbasis, spin=None, root=0, numerics=None, flags=None, ref=None, picked=None):
    """(dE/dR (natm, 3), info) of E_CC2 (spin None) or of the CC2 root `root` of `spin` (E_CC2 + omega; `picked`:
    that root dict itself, force_root) on the dense force engine. info: e_hf, e_c, omega, gamma (MO, relaxed),
    the root dict, max |Y - Y^T|. numerics: the run's one Numerics, for a new reference; with `ref` its own is read
    (`reference_for`)."""
    ref = reference_for(mol, mf, frozen, auxbasis, numerics, ref)
    ref.ground()
    states, info = [], dict(e_hf=ref.e_hf, e_c=ref.e_c, method='cc2')
    if spin is not None:
        r = force_root(ref, spin, root, picked)
        states = [(1.0, r, r)]
        info.update(omega=r['omega'], root=r)
    gamma0, Gam, _ = lagrangian_pieces(ref, states, flags=flags)
    fc, gamma, asym = dcf.correlation_force(mol, mf, ref.ri, gamma0, Gam, ref.nf, None, ref.numerics, flags)
    info.update(gamma=gamma, asym=asym)
    return mean_field_skeleton_force(mf, ref.numerics) + fc, info


def tiled_correlation_force(ref, d, flags=None, block_gb=None, width=None, aux_chunk=None):
    """(correlation force, gamma, max |Y - Y^T|) of the tiled engine (df_correlation_force_tiled) on the factored
    derivatives d of a CC2 Lagrangian on ref: the reference's own active factors (CC2Reference.factor_provider, no
    n^2 naux factor set beside them); the auxiliary molecule is the reference's (CC2Reference.auxmol, never the
    whole RI factors)."""
    mol, mf, frozen, auxbasis = ref.mol, ref.mf, ref.nf, ref.auxbasis
    factors = ref.factor_provider(aux_chunk)
    Bc = factors.core_factors(mol, mf, frozen, auxbasis) if frozen else None
    kw = {}
    if block_gb is not None:
        kw['block_gb'] = block_gb
    if width is not None:
        kw['width'] = width
    return tcf.correlation_force(mol, mf, factors, ref.auxmol, d, frozen, Bc, None, numerics=ref.numerics,
                                 flags=flags, **kw)


def cc2_force_tiled(mol, mf, frozen, auxbasis, spin=None, root=0, numerics=None, flags=None, ref=None, picked=None,
                    block_gb=None, width=None, aux_chunk=None):
    """cc2_force with the derivative integrals, the orbital gradient and the Z-vector on the tiled engine
    (df_correlation_force_tiled: AO shell blocks, auxiliary chunks, over the current communicator's ranks), the
    virtual-virtual block of dL/dB factored (rank-no pieces, never formed whole). As the ADC(2) and MP2 tiled
    forces, it is refused up front where the engine's per-rank estimate exceeds mol.max_memory and runs on rank 0's
    mean field on every rank (df_correlation_force_tiled.prepare, before a new reference is built; info['estimate']).
    No doubles-sized and no n^2 naux derivative array is formed, and the engine reads the reference's own active
    factors (`tiled_correlation_force`)."""
    kw = {} if block_gb is None else {'block_gb': block_gb}
    _, est = tcf.prepare(mf, mol, frozen, auxbasis, spin is not None, **kw)
    ref = reference_for(mol, mf, frozen, auxbasis, numerics, ref)
    ref.ground()
    states, info = [], dict(e_hf=ref.e_hf, e_c=ref.e_c, method='cc2', estimate=est)
    if spin is not None:
        r = force_root(ref, spin, root, picked)
        states = [(1.0, r, r)]
        info.update(omega=r['omega'], root=r)
    _, _, _, d = lagrangian_pieces(ref, states, flags=flags, factored=True)
    fc, gamma, asym = tiled_correlation_force(ref, d, flags, block_gb, width, aux_chunk)
    info.update(gamma=gamma, asym=asym)
    return mean_field_skeleton_force(mf, ref.numerics) + fc, info
