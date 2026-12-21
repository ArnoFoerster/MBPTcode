"""The CC2 S0-Sn derivative coupling through the method-general ground-excited layer
(src.gradients.ground_coupling, F = sum_pq gamma_pq A_pq + weight x the engine's derivative of the seed's pieces):
two directed elements, the rate layer reading |d|^2 = -F_0n F_n0 per mode (Kjonstad and Koch, JCTC 17, 127
(2021)).

F_n0 = <L_n| d/dR CC>: the ket is the CC ground state itself, whose amplitudes solve Omega(t) = 0, so its derivative
is the amplitude response, L_n dt = -L_n dOmega / omega_n exactly: the numerator <n|H'|0> = L_n xi^{H'} over the
gap, weight -1/omega_n; the orbital term takes the exact gamma^n0 = <L_n|e^-T p^+ q e^T|0> (sd_density_blocks), not the
CC2 model's L_n xi^X (whose doubles see the bare, not the T1-dressed, perturbation: 1e-5 relative off on water).

F_0n = <Lambda_0| d/dR R_n~>, R_n~ = (r0 + R_n) e^T |HF>, r0 = -<Lambda_0|R_n>: the bra moves with the ground
multipliers tbar, which solve tbar A + eta = 0, and the ket with T. A numerator over the gap is NOT the coupling here
(the CC2 states are no eigenstates of H; the finite difference of the determinant overlaps showed 1.6 % on water;
tests/test_cc2_coupling_transport.py). It is the pseudo-energy of the layer, f(R) = <Lambda_0(R)| R_n~(R0)>, weight -1:

    f(t, tbar) = <HF| (1 + Lambda(tbar)) e^{-(T - T0)} (r0 + R_n) |HF>,
    df/dtbar = R_n,   df/dt . x = -r0 tbar . x - <HF| Lambda X R_n |HF>   (at t = T0),

differentiated by the Lagrangian f + zeta . (tbar A + eta) + kappa . Omega:
    zeta = -R_n / omega_n                       (A zeta = -df/dtbar, closed form: R_n is a right eigenvector),
    kappa A = -(df/dt - F R_n / omega_n)        (one multiplier solve, F the Hessian of L_0 = E + tbar . Omega),
    df/d(f, B) = -(1/omega_n) d/d(f, B) [eta R_n] + d/d(f, B) [kappa . Omega],
the structure of Kjonstad and Koch's eq. 82 for CC2. gamma^0n = <Lambda_0| e^-T p^+ q e^T |R_n~> is the exact
singles-doubles transition density (the generated EOM routines without triples, on the closed-shell amplitudes'
alpha blocks: sd_density_blocks, no spin-orbital doubles), plus r0 times the ground-state density. Cost: one
multiplier solve (kappa) per state beyond F_n0's none.

Everything is the folded Lagrangian's (cc2_folded): tbar, R_n, L_n and kappa are singles with their doubles made per
occupied tile, F R_n the reverse pass's tangent along R_n. The two exact densities alone assemble the alpha doubles of
T, tbar, R_n (or L_n) whole for sd_density_blocks (two o^2 v^2 blocks each, for that call only).
"""
import numpy as np

from src.Base.utils.parallel.mpi_grid import lockstep
from src.SingleReference.CC.ccsdt.density import sd_density_blocks as sb
from src.gradients.cc2.cc2_folded import Combination, state
from src.gradients.cc2.cc2_spectrum import engine_layout, factor_derivative, ground_multipliers, left_seed
from src.gradients.ground_coupling import GroundCouplingSeed, ground_coupling


def whole(doubles, which='b'):
    """(aa, ab) (v, v, o, o) arrays of a closed-shell Doubles provider's alpha blocks, base ('b') or tangent ('t'),
    assembled from its tiles."""
    tiles = [doubles.tile(k0, k1) for k0, k1 in doubles.tiles]
    return tuple(np.concatenate([getattr(t[k], which) for t in tiles], axis=2) for k in (0, 1))


def closed_blocks(x1, doubles, which='b', ket=True):
    """sd_density_blocks' (singles, doubles) Blocks of a singlet amplitude set: alpha singles x1 (v, o) and the
    alpha doubles of a Doubles provider (both spins equal)."""
    aa, ab = whole(doubles, which)
    return sb.singles(x1, x1, ket), sb.doubles(aa, ab, aa, ket)


def _charge(ref, g):
    """The alpha plus beta blocks of a spin-orbital (occupied alpha, beta; virtual alpha, beta) matrix."""
    no, nv = ref.no, len(ref.eps) - ref.no
    occ = (np.arange(no), no + np.arange(no))
    vir = (2 * no + np.arange(nv), 2 * no + nv + np.arange(nv))
    idx = [np.r_[occ[s], vir[s]] for s in (0, 1)]
    return g[np.ix_(idx[0], idx[0])] + g[np.ix_(idx[1], idx[1])]


def overlap(x1, x2, y1, y2):
    """<x|y> in the block metric of two singlet sets (alpha singles, Doubles providers): 2 x1.y1 + sum over tiles of
    2 x2aa.y2aa + x2ab.y2ab (y's base, or its tangent where it is a stepped root)."""
    out = 2.0 * float(np.sum(x1 * y1))
    for k0, k1 in x2.tiles:
        xa, xb = x2.tile(k0, k1)
        ya, yb = y2.tile(k0, k1)
        out += 2.0 * float(np.sum(xa.b * ya)) + float(np.sum(xb.b * yb))
    return out


def exact_transition_density(ref, tbar, R1, R2, tR):
    """(n, n) charge density <Lambda_0| e^-T p^+ q e^T |R~> of the active orbitals, R~ = (r0 + R) e^T|HF>, r0 =
    -tR = -tbar . R; tbar = (tbar1 Dual, tbar2 Doubles), R1 (v, o), R2 the stepped doubles (the root's doubles are
    its tangent)."""
    st = state(ref)
    r0 = -tR
    t = closed_blocks(st.t1.b, st.T2)
    lam = closed_blocks(tbar[0].b, tbar[1], ket=False)
    r = closed_blocks(R1, R2, 't')
    g = sb.transition_density(*lam, *r, *t, spins='closed') + r0 * sb.ground_density(*t, *lam, spins='closed')
    return _charge(ref, g)


class _Tangents:
    """A Doubles provider whose tiles are the tangents of another's (a stepped root's doubles R2)."""

    def __init__(self, doubles):
        self.d, self.tiles = doubles, doubles.tiles

    def tile(self, k0, k1):
        return tuple(x.t for x in self.d.tile(k0, k1))


def exact_left_density(ref, root):
    """(n, n) charge density <L| e^-T p^+ q e^T |0> of the active orbitals of a singlet left root
    (sd_density_blocks)."""
    st = state(ref)
    L1, L2 = st.left_root(root)
    return _charge(ref, sb.left_transition_density(*closed_blocks(L1.b, L2, ket=False),
                                                    *closed_blocks(st.t1.b, st.T2), spins='closed'))


def _product_gradient(tbar, R1):
    """d/dx1 of <HF| Lambda X R |HF> over the alpha singles x1 (block metric; doubles give none) of a singlet R:
    Lambda's doubles against the singles products x1 r1 (module docstring), one occupied tile at a time."""
    tb2 = tbar[1]
    out = np.zeros_like(R1)
    for k0, k1 in tb2.tiles:
        aa, ab = tb2.tile(k0, k1)
        out[:, k0:k1] = np.einsum('abij,bj->ai', ab.b, R1) + 4.0 * np.einsum('abij,bj->ai', aa.b, R1)
    return out


def forward_pieces(ref, root, flags=None):
    """(gamma (nmo, nmo) charge, g (nmo, nmo), Gam (nmo, nmo, naux), <tbar|R>) of F_0n's seed of a singlet root: the
    exact transition density and df/d(f, B) of the pseudo-energy f = <Lambda_0(R)|R~(R0)> (module docstring)."""
    st = state(ref)
    tbar = ground_multipliers(ref, flags)
    omega = float(root['omega'])
    t1, t2 = st.right(root)
    R1 = np.asarray(root['r1'], float)
    tR = overlap(tbar[0].b, tbar[1], R1, _Tangents(t2))
    dt1, df, dB, (aa, ab) = st.reverse(tbar[0], tbar[1], 1.0, t1=t1, t2=t2, s=1.0)
    # kappa A = -(df/dt - F R / omega), df/dt = -r0 tbar - d<Lambda X R>/dx = tR tbar - (product gradient)
    s1 = tR * tbar[0].b - _product_gradient(tbar, R1) - dt1.t / omega
    s2 = (aa.tangent(1.0).scale(-1.0 / omega), ab.tangent(1.0).scale(-1.0 / omega))
    kappa = st.solve(s1, s2, flags, projected=(Combination((tR, tbar[1].aa)), Combination((tR, tbar[1].ab))))
    _, kf, kB, _ = st.reverse(kappa[0], kappa[1], 0.0)
    g, Gam = engine_layout(ref, -df.t / omega + kf.b, factor_derivative(ref, (dB, 't', -1.0 / omega), (kB, 'b', 1.0)))
    nmo, nf = g.shape[0], ref.nf
    gamma = np.zeros((nmo, nmo))
    gamma[nf:, nf:] = exact_transition_density(ref, tbar, R1, t2, tR)
    return gamma, g, Gam, tR


def seeds(spectrum, key, flags=None):
    """(seed F_0n, seed F_n0) of the singlet `key` (GroundCouplingSeed on the dense force engine; module docstring);
    the multiplier solves (tbar, kappa) flagged into `flags`."""
    if key[0] != 'singlet':
        raise ValueError(f'the ground-excited coupling of CC2 takes a singlet, not {key!r}')
    ref = spectrum.ref
    r = spectrum._root(key)
    w = float(r['omega'])
    gam0, g0, G0, tR = forward_pieces(ref, r, flags)
    g1, G1 = left_seed(ref, r)
    nmo = g1.shape[0]
    gam1 = np.zeros((nmo, nmo))
    gam1[ref.nf:, ref.nf:] = exact_left_density(ref, r)
    info = {'omega': w}
    f0n = GroundCouplingSeed('cc2', gam0, tR, 'dense', (ref.ri, g0, G0), ref.nf, info,
                             bra=('ground', 0), ket=tuple(key), weight=-1.0)
    fn0 = GroundCouplingSeed('cc2', gam1, 0.0, 'dense', (ref.ri, g1, G1), ref.nf, info,
                             bra=tuple(key), ket=('ground', 0), weight=-1.0 / w)
    return f0n, fn0


def cc2_ground_coupling(spectrum, key):
    """(F_0n, F_n0 (natm, 3) in 1/Bohr, info): both directed CC2 S0-Sn couplings of the singlet `key` (module
    docstring); info: omega_n, each element's layer info, d2 = -F_0n F_n0 and the multiplier and Z-vector flags."""
    flags = []
    out = []
    infos = []
    for seed in seeds(spectrum, key, flags):
        d, info = ground_coupling(spectrum.mol, spectrum.mf, seed, spectrum.numerics, flags)
        out.append(lockstep(np.asarray(d, float)))
        infos.append(info)
    F0n, Fn0 = out
    return F0n, Fn0, {'omega_n': float(spectrum.omega[key[0]][key[1]]),
                      'F_0n': infos[0], 'F_n0': infos[1], 'd2': -F0n * Fn0, 'flags': flags}
