# Compares two ways of reducing the landmarks out of bundle adjustment on BAL problems:
#   - Schur elimination (`reduction = :eliminate`): the landmarks are eliminated from each linear system, and updated by
#     back-substitution
#   - Variable Projection (`reduction = :project`): the landmarks are re-solved to convergence at every point the
#     optimizer evaluates, so the optimizer sees the cameras only
# For each, records the final cost, the number of iterations and the total optimization time (wall clock of `optimize!`,
# after a short warm-up run so that compilation is not counted).
#
# Usage (from the package environment, with NLLSModel >= 0.3.1):
#   julia --project -t auto examples/ba_schur_vs_varpro.jl [output.md]
# or, in the REPL, `include` this file without ARGS set and call `compare_bal_problems(...)` yourself.

using VisualGeometryOptimization, NLLSModel, SecondOrderOptimization, Printf
using VisualGeometryDatasets: loadbaldataset

# The robust kernel used by examples/ba.jl
NLLSModel.robustkernel(::VisualGeometryOptimization.BALResidual) = HuberKernel(3.)

# A spread of BAL problems: every group, from the smallest to large, and both the sequential (Ladybug, Venice) and the
# dense, community-photo (Trafalgar, Dubrovnik, Final) connectivities
const BAL_PROBLEMS = [
    "problem-16-22106",    # Dubrovnik
    "problem-21-11315",    # Trafalgar
    "problem-49-7776",     # Ladybug
    "problem-52-64053",    # Venice
    "problem-93-61203",    # Final
    "problem-257-65132",   # Trafalgar
    "problem-356-226730",  # Dubrovnik
    "problem-427-310384",  # Venice
    "problem-539-65220",   # Ladybug
    "problem-961-187103",  # Final
    "problem-1197-126327", # Ladybug
    "problem-1778-993923", # Venice
]

const OPTION_DEFAULTS = (; reldcost=1.0e-6, maxiters=100, maxtime=Inf) # no time limit

# Loads one BAL problem and optimizes it from the same start with Schur elimination, then with Variable Projection.
# Returns a NamedTuple of the problem's size and a NamedTuple of results per method.
function compare_ba(name::String; options=OPTION_DEFAULTS, verbose=true, loader=loadbaldataset)
    data = loader(name)
    problem = makeBALproblem(data)
    info = (; name, cameras=length(data.cameras), landmarks=length(data.landmarks), observations=length(data.measurements))
    verbose && println("\n=== ", name, ": ", info.cameras, " cameras, ", info.landmarks, " landmarks, ", info.observations, " observations")
    opts = OptimizationOptions(; options...)
    methods = (schur=(; reduction=:eliminate, eliminate=Point3D),
               varpro=(; reduction=:project, eliminate=Point3D))
    results = map(methods) do kw
        try
            # The storage of the reduced camera system that `storage = :auto` chooses, read from the Hessian prototype
            storage = rcsstorage(optimvars(problem; kw...)[4])
            # Warm-up on a copy, two iterations, so that the timed run does not include compilation
            optimize!(deepcopy(problem), OptimizationOptions(; options..., maxiters=2); kw...)
            model = deepcopy(problem)
            local result
            t = @elapsed result = optimize!(model, opts; kw...)
            r = (; ok=true, startcost=result.startcost, cost=result.bestcost, iterations=result.niterations, time=t,
                   converged=isconverged(result), storage, error="")
            verbose && @printf("  %-6s cost %.6e  iterations %3d  time %8.2f s  converged %s  RCS %s\n", kw.reduction === :project ? "VarPro" : "Schur", r.cost, r.iterations, r.time, r.converged, r.storage)
            r
        catch err
            err isa InterruptException && rethrow()
            msg = sprint(showerror, err)
            verbose && println("  ", kw.reduction, " failed: ", first(msg, 300))
            (; ok=false, startcost=NaN, cost=NaN, iterations=0, time=NaN, converged=false, storage="–", error=first(split(msg, '\n')))
        end
    end
    GC.gc()
    return info, results
end

# "sparse" or "dense": the reduced camera system inside the Hessian prototype (a SchurBlockHessian for :eliminate, the
# reduced matrix itself for :project)
rcsstorage(H) = occursin("Sparse", string(typeof(H))) ? "sparse" : "dense"

fmtcost(r) = r.ok ? @sprintf("%.6e", r.cost) : "failed"
fmtiters(r) = r.ok ? string(r.iterations, r.converged ? "" : "*") : "–"
fmttime(r) = r.ok ? @sprintf("%.2f", r.time) : "–"

# Runs `compare_ba` on each problem and writes (and returns) a Markdown table of the results
function compare_bal_problems(names=BAL_PROBLEMS; output=nothing, kwargs...)
    rows = [compare_ba(name; kwargs...) for name in names]
    io = IOBuffer()
    println(io, "| Problem | Cameras | Landmarks | Observations | Start cost | Schur cost | VarPro cost | Schur iters | VarPro iters | Schur time (s) | VarPro time (s) | Schur RCS | VarPro RCS |")
    println(io, "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|:-:|:-:|")
    for (info, r) in rows
        start = r.schur.ok ? r.schur.startcost : r.varpro.startcost
        @printf(io, "| %s | %d | %d | %d | %.6e | %s | %s | %s | %s | %s | %s | %s | %s |\n", info.name, info.cameras, info.landmarks,
                info.observations, start, fmtcost(r.schur), fmtcost(r.varpro), fmtiters(r.schur), fmtiters(r.varpro),
                fmttime(r.schur), fmttime(r.varpro), r.schur.storage, r.varpro.storage)
    end
    println(io)
    println(io, "Options: ", join(("$k=$v" for (k, v) in pairs(get(kwargs, :options, OPTION_DEFAULTS))), ", "),
            "; Levenberg-Marquardt; Huber kernel (3 px); ", Threads.nthreads(), " thread(s). Times are wall clock of `optimize!` after a warm-up. `*` = did not converge (hit a limit). RCS = storage of the reduced camera system chosen by `storage = :auto`.")
    failures = [(info.name, m, r[m].error) for (info, r) in rows for m in (:schur, :varpro) if !r[m].ok]
    if !isempty(failures)
        println(io, "\nFailures:")
        for (name, m, e) in failures
            println(io, "- ", name, " (", m, "): ", e)
        end
    end
    table = String(take!(io))
    isnothing(output) || write(output, table)
    return table
end

if abspath(PROGRAM_FILE) == @__FILE__
    table = compare_bal_problems(; output=get(ARGS, 1, "ba_schur_vs_varpro.md"))
    println("\n", table)
end
