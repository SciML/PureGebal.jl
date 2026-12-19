using PureGebal, BenchmarkTools
using StableRNGs

const SUITE = BenchmarkGroup()
const rng = StableRNG(123)

A100 = randn(rng, 100, 100)
A1000 = randn(rng, 1000, 1000)
# Ill-scaled matrix: large row/col norms variation
A_ill = randn(rng, 200, 200) .* (10.0 .^ rand(rng, -4:4, 200, 1))
# Diagonally rescaled matrix: a similarity transform of a well-scaled matrix, so
# balancing can recover the original scaling exactly.
const d_rescale = 10.0 .^ rand(rng, -5:5, 128)
A_diag = randn(rng, 128, 128)
A_diag = (d_rescale .* A_diag) ./ d_rescale'

# =============================================================================
# Matrix balancing (gebal / LAPACK-style)
# =============================================================================

SUITE["balance"] = BenchmarkGroup()

SUITE["balance"]["balance_100"] = @benchmarkable PureGebal.balance($(copy(A100)))
SUITE["balance"]["balance_1000"] = @benchmarkable PureGebal.balance(
    $(copy(A1000))
)
SUITE["balance"]["balance_illscaled"] = @benchmarkable PureGebal.balance(
    $(copy(A_ill))
)
# `setup` runs once per sample rather than once per evaluation, so `evals = 1`
# is what keeps every timed call balancing a freshly reset matrix instead of
# rebalancing one that the previous evaluation already balanced. The workspace is
# built once and interpolated so the timed region stays allocation free.
const ws_ill = PureGebal.GebalWorkspace(Float64, 200)
const ws_diag = PureGebal.GebalWorkspace(Float64, 128)

SUITE["balance"]["balance!"] = @benchmarkable(
    PureGebal.balance!(A, $ws_ill),
    setup = (A = copy($A_ill)),
    evals = 1,
)
SUITE["balance"]["balance!_diag_rescaled"] = @benchmarkable(
    PureGebal.balance!(A, $ws_diag),
    setup = (A = copy($A_diag)),
    evals = 1,
)

# =============================================================================
# Workspace path
# =============================================================================

SUITE["workspace"] = BenchmarkGroup()

SUITE["workspace"]["GebalWorkspace"] = @benchmarkable PureGebal.GebalWorkspace(
    Float64, 200
)
