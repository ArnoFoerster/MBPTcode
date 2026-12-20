"""The triples correction of a CC2 or EOM-CCSD state on a DF space (dfbase.space.DFSpace), the perturbative entry of
the CC2 and CCSD models.

Triples correction at ground-state amplitudes T* (CC2, or CCSD with the noniterative CC3 T3), on a CC2 or EOM-CCSD
state (R, L), <L|R> = 1 (CCSDR(3)-type: Christiansen, Koch, Jorgensen, JCP 105, 1451 (1996), with w kept exact):
    w = <L| A_SD,SD(T*) |R> + f(w),   f(w) = <L| A_SD,T (w - D3)^-1 A_T,SD |R>,
A_SD,SD the CCSD-form rows of the CC3 Jacobian (ee_cc_sd_terms.py) with the T3 term <mu_2|[[H^, R1], T3]|0>, f from
the batched moments. CCSDR(3) adds the first-order feedback of T3 into the CCSD ground state,
    dT = -<mu|[H^, T3]|0> / D (singles and doubles),   w += <L| (d/dT A_SD,SD) dT |R>,
a term of the same (fourth) order as the L2 parts of the others; without it CCSDR(3) lies about 0.1 eV (CH2O) to
0.4 eV (heptazines) below CC3. The CC2-state corrections (t_cc2, t_ccsd) leave it out.
Dot products are over the full Ms = 0 determinant space: <L|X> = 2 l1.x1 + 1/2 l2aa.x2aa + l2ab.x2ab.
"""

from src.Base.numerical_flags import flag
from src.Base.utils.parallel.mpi_grid import lockstep
from src.SingleReference.CC.cc3.triples import series
from src.SingleReference.CC.ccsd.kernel import CCSDKernel
from src.SingleReference.CC.dfbase.hamiltonian import dressed
from src.SingleReference.CC.dfbase.space import EECC3NotConverged


def relax_doubles(d, r1, r2, l1, l2, steps):
    """Jacobi steps of the CCSD-form doubles rows of space d at fixed singles, r2 <- r2 + (A x - w x)_D / (w - D2)
    (the left vector alike), w the singles + doubles expectation value; returns (r2, l1, l2) with <L|R> = 1."""
    for _ in range(steps):
        w = d.dot((l1, l2), d.right_sd(r1, r2)) / d.dot((l1, l2), (r1, r2))
        r2 = [x + (y - w * x) / (w - d.d2) for x, y in zip(r2, d.right_sd(r1, r2)[1])]
        l2 = [x + (y - w * x) / (w - d.d2) for x, y in zip(l2, d.left_sd(l1, l2)[1])]
    norm = d.dot((l1, l2), (r1, r2))
    return r2, l1 / norm, [x / norm for x in l2]


def ground_feedback(d):
    """The first-order feedback of the noniterative T3 into the current ground state of space d,
    dT = -<mu|[H^, T3]|0> / D: (dt1, dt2ab), the CC3 ground-state residual's T3 images over the denominators, one
    triples pass (the batches spread over the ranks of the current communicator, rank 0's result on every rank).
    CCSDR(3) takes it at the CCSD amplitudes (correct(feedback=...)); it does not depend on the spin of the excited
    states."""
    img = d.ground_images()
    r2 = img['res']['abab']
    return lockstep((-img['res']['aa'] / d.d1, -0.5 * (r2 + r2.transpose(1, 0, 3, 2)) / d.d2))


def feedback_term(d, l1, l2, r1, r2, feedback):
    """<L| (d/dT A_SD,SD) dT |R> at the current amplitudes of space d: the central differences
    D(h) = [e(h) - e(-h)] / 2h of e(h) = <L|A_SD,SD(T + h dT)|R> at h = 1 and 1/2, Richardson-extrapolated,
    (4 D(1/2) - D(1)) / 3: exact in dT2 (the rows are at most quadratic in T2), the T1 dressing's terms of fifth and
    higher order in dT left (CH2O/cc-pVDZ: D(1) alone is 1e-8 Ha off the derivative)."""
    dt1, dt2 = feedback

    def e(h):
        return expectation_sd(d, l1, l2, r1, r2, hd=dressed(d.h1, d.b, d.t1 + h * dt1), t2ab=d.t2ab + h * dt2)
    d1, d_half = 0.5 * (e(1.0) - e(-1.0)), e(0.5) - e(-0.5)
    return (4.0 * d_half - d1) / 3.0


def correct(d, root, relax=0, densities=False, feedback=None):
    """w = <L|A_SD,SD(T*)|R> + f(w) at the current amplitudes T* of space d for a state (r1, r2, l1, l2), <L|R> = 1;
    with relax > 0 the CC2 doubles (right and left) first take that many Jacobi steps of the CCSD-form doubles rows
    (the first-order expectation value on CC2 doubles overshoots CC3; one step removes most of it). A CC2 root
    without r2 (CC2.roots(doubles=False)) at the CC2 amplitudes gets it made again (inputs).
    densities (singlet states): the result also holds 'triples_densities', the virtual triples densities of the
    pass (SingletTriples.correction), with the same frequencies to the last bit. feedback: the ground-state T3
    feedback (dt1, dt2ab) of ground_feedback(): w gains <L|(d/dT A_SD,SD) dT|R> (CCSDR(3); the result's
    'feedback' entry)."""
    job = inputs(d, root, relax, feedback=feedback)
    # the T2 spin blocks' aaaa copy is not read by the pass (its ground layouts take abab; the t2 property makes
    # it again, the same bits, if a later step asks): with release it is freed with the job's copy; the device
    # copies of the rows' operands (evaluate's, which also keep their host arrays) are not used by the pass either
    # (the next set_amplitudes starts them again)
    d.release_t2_blocks()
    d.drop_device_copies()
    # inside mpi_grid.distributed(comm) the batches are spread over the ranks; the rest runs replicated; the
    # right doubles are released once the kernel holds its layouts
    out = d.correction_kernel().run(*job.pop('args'), singlet=d.s > 0, release=True,
                                    densities=densities and d.s > 0)
    if len(out) == 3:
        job['densities'] = out[2]
    return result(d, job, out[0], out[1])


def inputs(d, root, relax, hd=None, t2=None, feedback=None):
    """The state's part of correct before the triples pass: {'e_sd', 'l2', 'w0', 'args'} (and 'feedback', the
    ground-state T3 feedback term, when `feedback` is given), args = (right, left, omega0, ground) of
    TriplesCorrection.run; hd: a T1-dressed Hamiltonian with the same bits as space d's to use in its place, t2: its
    T2 spin blocks of the same t2ab object (paired shares both between the spins). A root without r2 (a CC2 root of
    CC2.roots(doubles=False)) gets r2 = CC2 doubles(r1, w) at the CC2 amplitudes, the bits CC2.roots made."""
    # replicated drivers drift in the last bits between nodes: rank 0's state and amplitudes on every rank
    r1, r2, l1, l2, t1, t2ab, w0 = lockstep((root['r1'], root.get('r2'), root['l1'], root['l2'], d.t1,
                                             d.t2ab, root['omega']), check=True)
    d.set_amplitudes(t1, t2ab, d.triples, d.label, hd=hd)
    d.share_t2_blocks(t2)
    if r2 is None:
        if d.label != 'cc2':
            raise ValueError(f'a root without r2 is a CC2 root: its doubles are made again at the CC2 amplitudes, '
                             f'not at {d.label!r} ones')
        r2 = d.cc2_kernel().doubles(r1, w0, 'right')
        d.release_cc2_kernel()
    if relax:
        r2, l1, l2 = relax_doubles(d, r1, r2, l1, l2, relax)
    e_sd = expectation_sd(d, l1, l2, r1, r2)
    extra = {}
    if feedback is not None:
        extra['feedback'] = feedback_term(d, l1, l2, r1, r2, lockstep(feedback))
    # the triples pass does not read the RI-CCSD kernel: its arrays go before the other spin's inputs and the pass
    d.release_ccsd_kernel()
    # [H^, R1] on the dressed factors of H^ (the same bits as its own; no second copy)
    hr = d.differentiated(r1)
    # the triples term lists name their doubles operand r2
    t2 = {k.replace('t2', 'r2'): x for k, x in d.t2.items()}
    ground = (d.hd, t2, hr) if d.triples else None
    return dict(e_sd=e_sd, l2=l2, w0=w0, args=([(d.hd, d.right_vectors(None, r2)), (hr, t2)],
                                               (d.hd, d.left_vectors(l1, l2)), w0, ground), **extra)


def expectation_sd(d, l1, l2, r1, r2, hd=None, t2ab=None):
    """<L|A_SD,SD|R> of the CCSD-form rows at the current amplitudes of space d (or at the T1-dressed Hamiltonian hd
    and doubles t2ab given, on a kernel placed where the space's is, DFSpace.ccsd_placement): <L| the RI-CCSD
    kernel's right rows (the rows are the same bits on every rank and at every rank count, so the dot product is
    too). A kernel at shifted amplitudes is made after the space's own is dropped (one RI-CCSD kernel on the device
    at a time; the space makes its own again, the same bits, when asked) and goes with this call."""
    if hd is None:
        return d.dot((l1, l2), d.right_sd(r1, r2))
    xp, sharing = d.ccsd_placement()
    d.release_ccsd_kernel()
    return d.dot((l1, l2), CCSDKernel(hd, d.eps, d.no, d.s, t2ab, xp=xp, sharing=sharing).right(r1, r2))


def result(d, job, moments, d2):
    """correct's result from the pass's moments and T3 doubles image: w self-consistent (Newton, at most the cc3
    section's omega_max_iter steps to its omega_tol); the pass's
    triples densities, when the job holds them, under 'triples_densities'."""
    e_sd, l2, w0 = job['e_sd'], job['l2'], job['w0']
    extra = {'triples_densities': job['densities']} if 'densities' in job else {}
    if d2 is not None:
        e_sd += d.dot((None, l2), (None, [d2['aaaa'], d2['abab']]))
    # the ground-state T3 feedback (CCSDR(3)) does not depend on w: part of the frequency-independent sum
    if 'feedback' in job:
        extra['feedback'] = job['feedback']
    e_sd += extra.get('feedback', 0.0)
    num = d.numerics.cc3
    w = e_sd
    for it in range(num.omega_max_iter):
        f, df = series(moments, w, w0)
        g = e_sd + f - w
        if abs(g) < num.omega_tol:
            return dict(omega=w, omega_sd=e_sd, triples=w - e_sd, **extra)
        w -= g / (df - 1.0)
    flag('ee_cc3_root_not_converged', f'triples-corrected {d.spin} frequency not self-consistent in '
         f'{num.omega_max_iter} Newton steps (|w - f(w)| {abs(g):.2e}); the last w is kept', EECC3NotConverged)
    return dict(omega=w, omega_sd=e_sd, triples=w - e_sd, **extra)


def paired(singlet, root_s, triplet, root_t, relax=0, feedback=None):
    """The triples corrections of a singlet state (on the space `singlet`) and a triplet state (on `triplet`) at
    the same ground state, in one pass over the triples (TriplesCorrection.run_pair: one set of integral slices, the
    ground-state T3 built once for both): the same results, to the last bit, as correct on each. The spaces must
    hold the same amplitudes, triples flag, core Hamiltonian, factors and numerics (excitation_energies' spaces of
    one set of orbitals do); else each state is corrected alone. feedback: as in correct (one ground state, both
    spins). Returns (singlet result, triplet result)."""
    same = (singlet.s > 0 > triplet.s and singlet.h1 is triplet.h1 and singlet.b is triplet.b
            and singlet.triples == triplet.triples and singlet.numerics.cc3 == triplet.numerics.cc3)
    if not same:
        return (correct(singlet, root_s, relax, feedback=feedback),
                correct(triplet, root_t, relax, feedback=feedback))
    passed = paired_pass(singlet, root_s, triplet, root_t, relax, feedback=feedback)
    return result(singlet, *passed['singlet']), result(triplet, *passed['triplet'])


def paired_pass(singlet, root_s, triplet, root_t, relax, densities=False, feedback=None):
    """{spin: (job, moments, d2)} of paired before the Newton finishes; densities: the singlet's job also holds the
    pass's triples densities ('densities'); feedback: as in correct."""
    a = inputs(singlet, root_s, relax, feedback=feedback)
    # both spaces dress the same T1 with the same h1 and factors (the same bits): the singlet's H^ and T2 spin
    # blocks serve both
    b = inputs(triplet, root_t, relax, hd=singlet.hd, t2=singlet.t2, feedback=feedback)
    # as in correct: the T2 aaaa copy and the rows' device copies go with the jobs' references
    singlet.release_t2_blocks()
    triplet.release_t2_blocks()
    singlet.drop_device_copies()
    triplet.drop_device_copies()
    # the right doubles are released once the kernels hold their layouts (no other reference here)
    out_s, (mb, db) = singlet.correction_kernel().run_pair(a.pop('args'), b.pop('args'), release=True,
                                                            densities=densities)
    if len(out_s) == 3:
        a['densities'] = out_s[2]
    return {'singlet': (a, out_s[0], out_s[1]), 'triplet': (b, mb, db)}
