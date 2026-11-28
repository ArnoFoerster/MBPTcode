"""`python -m src.photophysics ...`: the command line (`cli`), its threads
set before numpy loads (`launch`); `python -m src.photophysics solvated ...`
is the solvated absorption/emission/adiabatic run (`solvated`), on the
environment's threads; `python -m src.photophysics rates ...` the S0 Hessian
and the rate table of a run whose T1 walked in a store of its own
(`two_stores`); `python -m src.photophysics method ...` the TADF stages of
a correlated wavefunction method (`method_cli`), on the environment's
threads."""
import sys

if sys.argv[1:2] == ['solvated']:
    from src.photophysics.solvated import main as solvated
    sys.exit(solvated(sys.argv[2:]))
if sys.argv[1:2] == ['method']:
    from src.photophysics.method_cli import main as method
    sys.exit(method(sys.argv[2:]))

from src.photophysics.launch import set_threads, threads_in  # noqa: E402

set_threads(threads_in(sys.argv[1:]))

# imported after the threads are set: numpy sizes its pools at import
if sys.argv[1:2] == ['rates']:
    from src.photophysics.two_stores import main as rates  # noqa: E402
    sys.exit(rates(sys.argv[2:]))

from src.photophysics.cli import main  # noqa: E402

sys.exit(main())
