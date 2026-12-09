# Association and guard-margin probes

Run from the repository root:

    bash paper/pasc27/draft2/validation/run_probe.sh
    bash paper/pasc27/draft2/validation/run_guard_probe.sh

Only a C++17 compiler and repository headers are required. Executables go to the
operating system temporary directory. These are host evidence probes; the supplied
MI300X device run is separate and was not rerun locally.

The original association_probe.cpp loads the frozen 16-component unit vector and
constructs Gamma = 0.96875 I + 0.5 u u^H. Each component has magnitude 1/4 and the
vector is approximately orthogonal to the fixed four-vector start.
It reproduces unguarded residual acceptance of a non-leading vector in two
iterations. Exit zero intentionally means the documented limitation was reproduced.
association_host.json is the original review's captured host output.

The new guard_margin_probe.cpp uses the same vector frozen in the production
test header. It runs the current guard on Gamma_alpha = (1-alpha/16)I + alpha u u^H:
alpha=0.5 is repaired with one restart and 34 iterations; alpha=0.0005 can accept a
non-leading pair within the guard's relative eigenvalue margin. Its printed flag
uses the API name certified; that field is not an unconditional leading-vector
certificate. guard_margin_current.txt records the current-source host output.

The vector was originally constructed with NumPy/SciPy least squares against eight
real orthogonality constraints. It is stored explicitly so the reproducer does not
depend on that optimizer. Finite-precision basis construction leaves a small nonzero
projection. See the paper's accuracy section for the exact-arithmetic bound,
FP32 qualification and small-gap implications.

The supplied new GPU suite passes 341 device checks, including the structured
large-gap repair; its dedicated host guard suite passes 28 checks. The small-gap
margin probe here is additional host evidence, not a supplied GPU test.
The old v0.1.0 public archive does not contain these manuscript additions.
