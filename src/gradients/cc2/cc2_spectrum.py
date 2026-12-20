"""The CC2 spectrum of one geometry for the property layer: E_CC2, the lowest singlets and Ms = 0
triplets, and the one-particle transition densities between them, in `ADC2Spectrum`'s layout (charge = alpha + beta,
spin = alpha - beta, (nmo, nmo) in the reference's orbitals, zero on the frozen core), so that
`properties.transition_moments.spectrum_properties` reads it unchanged except for the one rule of a biorthogonal
method: a CC2 spectrum supplies both <m|X|n> and <n|X|m>, and |V|^2 = V_mn V_nm (symmetrized product;
`biorthogonal = True`).

    spec = cc2_spectrum(CC2State(HFState(mol, make_scf), frozen, aux, numerics=numerics), n_states)
    charge, spin = spec.transition_density(('ground', 0), ('singlet', 0))     # <0|a^+_p a_q|S1>

The densities are derivatives of the CC2 Lagrangian with respect to the Fock matrix of each spin at fixed orbitals
(orbital-unrelaxed, as in CC response theory), the perturbation entering the doubles through [F + V, T2]
(Christiansen, Koch, Jorgensen, CPL 243, 409 (1995)):

    <0|X|f> = eta^X R_f + M_f xi^X,       eta^X = d/dt (dL_0/dX),  xi^X = dOmega/dX,
              M_f (A + omega_f) = -F R_f,  F = d^2 L_0 / dt^2,
    <f|X|0> = L_f xi^X                    (the residue of the CC linear response function at omega_f, eta^X t^Y +
                                           1/2 F t^X t^Y with t^Y(w) = -(A - w)^-1 xi^Y: Christiansen, Halkier, Koch,
                                           Jorgensen, Helgaker, JCP 108, 2801 (1998); Haettig, Koehn, JCP 117, 6939
                                           (2002); checked here by the sum rule alpha(0) = 2 sum_f <0|X|f><f|X|0> /
                                           omega_f over the whole CC2 space against -d^2 E_CC2 / dX^2)
    <m|X|n> = L_m A^X R_n,                A^X = dA/dX at fixed t                 (excited to excited, EOM-CC-type
                                                                                  expectation value, as Krylov's
                                                                                  EOM-CC spin-orbit couplings)

L_0 = E_c + tbar . Omega the ground-state Lagrangian (cc2_gradient). Every piece is the folded Lagrangian's reverse
pass (cc2_folded, folded_lagrangian): a root is its singles and omega, its doubles made per occupied tile at omega,
and F R_f and A^X R_n are the tangents of the reverse pass along R (dual numbers), exact. The excited-to-excited
element leaves out the ground-state amplitudes' response (the frequency-shifted N vector of the quadratic-response
residue); for m = n it is the unrelaxed excitation density without the t response. `left_method='eom'` drops M_f
(the EOM-CC-type <0|X|f> = eta^X R_f).
"""
import numpy as np

from src.Base.numerical_flags import collecting
from src.gradients.cc2.cc2_folded import FactorDerivative, parity, state
from src.gradients.cc2.reference import METHOD

SPINS = ('singlet', 'triplet')
LEFT_METHODS = ('lr', 'eom')


def ground_multipliers(ref, flags=None):
    """(tbar1, tbar2) of E_CC2 on ref (cc2_folded.FoldedState.ground_multipliers), solved once and kept on it."""
    return state(ref).ground_multipliers(flags)


def _part(x, which):
    """The base ('b') or tangent ('t') array of a dual, zero where the dual has none."""
    y = getattr(x, which)
    return np.zeros_like(x.b) if y is None else y


def _response(ref, root, flags=None):
    """(FR singles, FR doubles (aa, ab) PairSums, tangent Fock pair, tangent dL/dB Blocks) of the ground-state
    Lagrangian L_0 = E_c + tbar . Omega differentiated along the right root: the reverse pass's tangents."""
    st = state(ref)
    tb1, tb2 = ground_multipliers(ref, flags)
    s = parity(root)
    t1, t2 = st.right(root)
    dt1, (fa, fb), dB, (aa, ab) = st.reverse(tb1, tb2, 1.0, t1=t1, t2=t2, s=s, fock_spins=True)
    return _part(dt1, 't'), (aa.tangent(s), ab.tangent(s)), (_part(fa, 't'), _part(fb, 't')), dB


def right_ground_density(ref, root, method='lr', flags=None):
    """(alpha, beta) active densities of <0|X|f> = eta^X R_f + M_f xi^X ('lr') or eta^X R_f ('eom') of a right root
    (a root dict of CC2Reference.roots); M_f (A + omega_f) = -F R_f."""
    if method not in LEFT_METHODS:
        raise ValueError(f'method={method!r}: one of {LEFT_METHODS}')
    x1, x2, (da, db), _ = _response(ref, root, flags)
    if method == 'lr':
        st = state(ref)
        M1, M2 = st.solve(x1, x2, flags, shift=float(root['omega']), p=parity(root))
        ma, mb = st.reverse(M1, M2, 0.0, fock_spins=True)[1]
        da, db = da + ma.b, db + mb.b
    return da, db


def left_ground_density(ref, root):
    """(alpha, beta) active densities of <f|X|0> = L_f xi^X of a left root."""
    st = state(ref)
    L1, L2 = st.left_root(root)
    fa, fb = st.reverse(L1, L2, 0.0, fock_spins=True)[1]
    return fa.b, fb.b


def excited_density(ref, lroot, rroot):
    """(alpha, beta) active densities of <m|X|n> = L_m A^X R_n of a left root m and a right root n."""
    st = state(ref)
    t1, t2 = st.right(rroot)
    L1, L2 = st.left_root(lroot)
    fa, fb = st.reverse(L1, L2, 0.0, t1=t1, t2=t2, s=parity(rroot), fock_spins=True)[1]
    return _part(fa, 't'), _part(fb, 't')


class CC2Spectrum:
    """The CC2 roots of both spins at one geometry and their transition densities (module docstring). e0 = E_CC2
    (Hartree), omega {spin: (n,) Hartree, lowest first}, roots {spin: [root dicts]}, flags, mol, mf, frozen,
    method 'cc2', numerics, biorthogonal True."""

    biorthogonal = True

    def __init__(self, ref, e0, roots, flags, numerics, left_method='lr'):
        if left_method not in LEFT_METHODS:
            raise ValueError(f'left_method={left_method!r}: one of {LEFT_METHODS}')
        self.ref, self.mol, self.mf, self.frozen = ref, ref.mol, ref.mf, ref.nf
        self.e0, self.roots, self.flags, self.numerics = float(e0), roots, flags, numerics
        self.omega = {s: np.array([r['omega'] for r in roots[s]], float) for s in SPINS}
        self.method, self.left_method = METHOD, left_method
        self._done = {}

    def energy(self, spin, k):
        return self.e0 + float(self.omega[spin][k])

    def _root(self, key):
        spin, k = key
        if spin not in SPINS or not 0 <= k < len(self.roots[spin]):
            raise ValueError(f'CC2 {key!r}: not a returned root (spin, k)')
        return self.roots[spin][k]

    def _full(self, g):
        nmo = np.asarray(self.mf.mo_coeff).shape[1]
        out = np.zeros((nmo, nmo))
        out[self.frozen:, self.frozen:] = g
        return out

    def _density(self, bra, ket):
        ref = self.ref
        if bra[0] == 'ground' and ket[0] == 'ground':
            raise ValueError('a transition density between the ground state and itself is not a transition')
        if bra[0] == 'ground':
            return right_ground_density(ref, self._root(ket), self.left_method, self.flags)
        if ket[0] == 'ground':
            return left_ground_density(ref, self._root(bra))
        return excited_density(ref, self._root(bra), self._root(ket))

    def transition_densities(self, pairs):
        """{(bra, ket): (charge, spin)} (nmo, nmo) of <bra|a^dag_p a_q|ket>: bra and ket ('ground', 0) or (spin, k),
        in either order (the biorthogonal method's two elements differ)."""
        for bra, ket in pairs:
            if (bra, ket) not in self._done:
                da, db = self._density(bra, ket)
                self._done[bra, ket] = (self._full(da + db), self._full(da - db))
        return {(bra, ket): self._done[bra, ket] for bra, ket in pairs}

    def transition_density(self, bra, ket):
        return self.transition_densities([(bra, ket)])[bra, ket]


def cc2_spectrum(state, n_states, h=None, e=0.0, left_method='lr'):
    """`CC2Spectrum` of the lowest n_states singlets and triplets on the CC2 ground-state model `state`
    (cc2_state_model.CC2State) in the field (h, e) (None: the gas phase)."""
    if h is None:
        h = np.zeros_like(np.asarray(state.hf.mf.get_hcore(), float))
    ref, flags, r = state.reference(h, e)
    with collecting(flags):
        # the polish flags a root that did not converge, once ('cc2_near_complex_root')
        ec = ref.ground()
        roots = {spin: ref.roots(spin, n_states) for spin in SPINS}
    return CC2Spectrum(ref, r.energy + ec, roots, flags, state.numerics, left_method)


def engine_layout(ref, gf, gB):
    """(gamma (nmo, nmo) symmetrized, Gamma (nmo, nmo, naux)) of active dS/df (n, n) and dS/dB (a
    cc2_folded.FactorDerivative)."""
    nf = ref.nf
    nmo = nf + len(ref.eps)
    gamma = np.zeros((nmo, nmo))
    gamma[nf:, nf:] = 0.5 * (gf + gf.T)
    dense = gB.dense()
    Gam = np.zeros((nmo, nmo, dense.shape[0]))
    Gam[nf:, nf:, :] = dense.transpose(1, 2, 0)
    return gamma, Gam


def factor_derivative(ref, *parts):
    """A cc2_folded.FactorDerivative of the sum c x (base 'b' or tangent 't') of folded_lagrangian.Blocks:
    parts = [(blocks, which, c)]."""
    nv = len(ref.eps) - ref.no
    out = FactorDerivative(ref.b.shape[0], ref.no, nv)
    for blocks, which, c in parts:
        out.add(blocks, which, c)
    return out


def ground_coupling_seeds(spectrum, n, method='lr', flags=None):
    """The two directed seeds of the CC2 ground-excited coupling (the method-general layer,
    gradients.ground_coupling) for the excited state n = (spin, k), in the correlation-force format:

        'F_0n': d/dR of <0|H|n> = eta^H R_n + M_n xi^H at fixed t, tbar, R_n, M_n (the LR right moment of the transition
                densities with the nuclear derivative of the Hamiltonian in place of X),
        'F_n0': d/dR of <n|H|0> = L_n xi^H at fixed t, L_n,

    each (gamma, Gamma, gamma^transition): the Fock and RI-factor derivatives (the engine's Z-vector then takes the
    orbital response) and the charge transition density (nmo, nmo) for the orbital (CSF) term sum gamma_pq A_pq.
    Directed, never symmetrized; the rate layer takes |d|^2 = -F_0n F_n0 / omega_n^2 (Kjonstad
    and Koch 2021)."""
    ref = spectrum.ref
    r = spectrum._root(n)
    x1, x2, (fa, fb), dB = _response(ref, r, flags)
    gf, parts = fa + fb, [(dB, 't', 1.0)]
    if method == 'lr':
        st = state(ref)
        M1, M2 = st.solve(x1, x2, flags, shift=float(r['omega']), p=parity(r))
        _, mf_, mB, _ = st.reverse(M1, M2, 0.0)
        gf = gf + mf_.b
        parts.append((mB, 'b', 1.0))
    return {'F_0n': engine_layout(ref, gf, factor_derivative(ref, *parts))
            + (spectrum.transition_density(('ground', 0), n)[0],),
            'F_n0': left_seed(ref, r) + (spectrum.transition_density(n, ('ground', 0))[0],),
            'omega': r['omega']}


def left_seed(ref, root):
    """(gamma, Gamma) in the engine layout of d/dR of <n|H|0> = L_n xi^H at fixed t, L_n: the reverse pass of
    L_n . Omega, no energy term."""
    st = state(ref)
    L1, L2 = st.left_root(root)
    _, lf, lB, _ = st.reverse(L1, L2, 0.0)
    return engine_layout(ref, lf.b, factor_derivative(ref, (lB, 'b', 1.0)))
