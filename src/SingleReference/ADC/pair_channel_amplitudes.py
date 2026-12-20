"""Pair-channel amplitudes of Faddeev-ADC(3) cut from one ground-state doubles generator (for instance the UCC
doubles of SingleReference.CC.ucc.ground_doubles).

Faddeev-ADC(3) dresses the three-line configurations channel by channel (eh, pp, hh) with amplitudes T_alpha: the
metric N_alpha = 1 - T_alpha^T T_alpha, the Hamiltonian correction B T + T^T B^T + T^T Abar T and the coupling
U(1) + sum_alpha Ubar_alpha T_alpha. Here every T_alpha is the slice theta_alpha of one doubles amplitude theta (the
UCC generator), in one of two variants:

    'generator':   T_alpha = theta_alpha,
    'bogoliubov':  T_alpha = theta_alpha |theta_alpha|^-1 tanh|theta_alpha|,   |theta| = (theta^T theta)^(1/2).

The second is the forward block column of the eta-unitary pair rotation exp([[0, theta^T], [theta, 0]]), so
N_alpha = cosh^-2|theta_alpha| is positive definite for every theta and the metric cannot collapse at an RPA
instability. Both agree to second order in theta (tanh x = x - x^3/3 + ...).

Layouts are those of the Faddeev channel builders (adc_u_faddeev, adc_r_faddeev): spin-orbital (pairs i<j and a<b in
triu order, eh as [jc, ia]) and restricted (eh singlet/triplet recouplings as [jc, ia], pp/hh in the ordered
alpha-beta pairs). The map acts on the
whole channel matrix; it commutes with the spin and pair-exchange symmetries, so mapping a restricted channel equals
mapping its spin-orbital counterpart. numpy only.
"""
import numpy as np

VARIANTS = ('generator', 'bogoliubov')


def bogoliubov_map(theta):
    """theta |theta|^-1 tanh|theta| with |theta| = (theta^T theta)^(1/2), from the thin SVD theta = U s V^T."""
    U, s, Vt = np.linalg.svd(theta, full_matrices=False)
    return (U * np.tanh(s)) @ Vt


def channel_amplitude(theta, variant):
    """T_alpha of one channel from its generator slice theta_alpha."""
    if variant not in VARIANTS:
        raise ValueError(f'variant={variant!r}; expected one of {VARIANTS}')
    return np.array(theta, dtype=float) if variant == 'generator' else bogoliubov_map(theta)


def spin_orbital_channel_amplitudes(t, variant):
    """{'eh', 'pp', 'hh'} -> T from the antisymmetric spin-orbital doubles t[i,j,a,b] = theta_ij^ab:
    eh [jc, ia] = t_ij^ac (nov x nov), pp [i<j, a<b] (n_oo x n_vv), hh = pp^T."""
    no, _, nv, _ = t.shape
    T_eh = t.transpose(1, 3, 0, 2).reshape(no * nv, no * nv)
    T_eh = 0.5 * (T_eh + T_eh.T)
    iu, ju = np.triu_indices(no, k=1)
    au, bu = np.triu_indices(nv, k=1)
    pp = channel_amplitude(t[iu, ju][:, au, bu], variant)
    return {'eh': channel_amplitude(T_eh, variant), 'pp': pp, 'hh': pp.T.copy()}


def restricted_channel_amplitudes(t2, variant):
    """{'eh': {'singlet', 'triplet'}, 'pp_ab'} from the closed-shell alpha-beta doubles t2[i,j,a,b] (i, a alpha;
    j, b beta): eh singlet 2 t_ij^ac - t_ij^ca and triplet -t_ij^ca as [jc, ia]; pp_ab the ordered alpha-beta pair
    amplitude (o, o, v, v), mapped as the (o^2 x v^2) matrix (hh is its transpose)."""
    no, _, nv, _ = t2.shape
    tx = t2.transpose(1, 3, 0, 2).reshape(no * nv, no * nv)       # [jc, ia] = t_ij^ac
    ty = t2.transpose(1, 2, 0, 3).reshape(no * nv, no * nv)       # [jc, ia] = t_ij^ca
    eh = {}
    for spin, T in (('singlet', 2.0 * tx - ty), ('triplet', -ty)):
        eh[spin] = channel_amplitude(0.5 * (T + T.T), variant)
    pp = channel_amplitude(t2.reshape(no * no, nv * nv), variant).reshape(no, no, nv, nv)
    return {'eh': eh, 'pp_ab': pp}


def metric_floor(T):
    """Smallest eigenvalue of the channel metric 1 - T^T T (1 - largest squared singular value of T)."""
    return 1.0 - float(np.linalg.norm(T, 2)) ** 2
