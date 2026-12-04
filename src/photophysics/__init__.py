"""Photophysics of an emitter from its relaxed states: the staged TADF run.

    declaration    `Declaration`: what a run is -- the system, the physics,
                   the one `Numerics`, and every procedural policy, each
                   explicit (no defaults)
    store          `Store`: one directory, one record per stage, atomic,
                   stamped and refused under another declaration
    chain          the production BSE@GW chain of a declaration: its
                   `SurfaceSpec`, mean field and continuum
    stages         the stages as functions of a `Run` (ground_minimum,
                   ground_modes, vertical, s1_minimum, t1_minimum, rates) and
                   `run_tadf`, which runs them in order
    minimum        `StateMinimum`: what the rate layer reads of a geometry,
                   filled by GW-BSE or ADC(2) alike
    rate_models    the TADF rate table off three minima and the S0 modes
    rate_chain     ISC and RISC of one method from its own minima on a
                   declared full model, and every ablation of it
    transfer_rates golden-rule triplet (Dexter) transfer and
                   triplet-triplet annihilation rates between molecules
    rates          the rate formulas: golden-rule transfer (Marcus,
                   Marcus-Levich-Jortner, spin-vibronic, internal
                   conversion), radiative, and the photoluminescence kinetics
    forster        Förster (dipole-dipole) transfer and annihilation: the
                   overlap of a donor's emission with an acceptor's
                   absorption, excited-state absorption included, C6 and the
                   Förster radius
    records        what every stage shares: state labels, the log line and
                   a walk's record
    rank_memory    what a rank holds through the excited-state step,
                   estimated and refused against max_memory before the
                   first SCF
    uisc           the UISC protocol of Samanta et al.: the promoting-mode
                   derivative stage and its rate rows
    vertical_arms  the vertical spectrum of one geometry under three
                   quasiparticle treatments
    df_check       the ISDF-vs-DF acceptance check of a stage's geometry
    cli            the command line: arguments into a declaration
    duschinsky_rates  ISC, RISC and k_IC on Duschinsky baths of declared
                   excited-state Hessians, beside the rate table
    two_stores     the S0 Hessian and the rate table of a run whose T1
                   walked in a store of its own (`python -m src.photophysics
                   rates`)
    launch         the thread environment, set before numpy loads
    solvated       gas and continuum absorption, emission and adiabatic
                   S1/T1 energies of one molecule, ADC(2) or GW-BSE, as one
                   JSON record (`python -m src.photophysics solvated`)
    state_specific the GW-BSE states of the self-consistent state-specific
                   solvation loop (scheme B) and the vertical energies of
                   one state, which the drivers build

A run, in Python:

    from src.Base.utils.parallel.mpi_grid import distributed
    from src.photophysics.stages import run_tadf
    from src.photophysics.store import Store

    with distributed(None):
        records = run_tadf(declaration, Store('tadf', declaration),
                           max_memory=4000)

MPI enters at the top only (`with distributed(comm):` around `run_tadf`); no
stage takes a communicator.
"""
