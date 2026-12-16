using VisualGeometryOptimization, NLLSModel, SecondOrderOptimization, Static
using VisualGeometryOptimization: BALResidual

startproblem = loadBALproblem("problem-21-11315")
options = OptimizationOptions(; reldcost=1.0e-6, maxiters=1000)

# 1. A fixed Geman-McClure kernel, first wide, then narrow
NLLSModel.robustkernel(::BALResidual) = GemanMcclureKernel(3.)
problem = deepcopy(startproblem)
result = optimize!(problem, options)
niters = result.niterations
NLLSModel.robustkernel(::BALResidual) = GemanMcclureKernel(1.)
result = optimize!(problem, options)
niters += result.niterations
auc1 = computeauc(problem, 2.0, BALResidual{Float64})

# 2. A contaminated Gaussian kernel, refitted to the squared residual norms after every 5 iterations, as an outer loop,
#    until an inner run stops before its 5 iterations are up. The iteration counts are not comparable with those of this
#    example's earlier version, which refitted the kernel inside the optimizer's callback.
const kernel = Ref(ContaminatedGaussian(1.0, 100.0, 0.1, static(2)))
NLLSModel.robustkernel(::BALResidual) = kernel[]
squarederrors(problem) = [sum(abs2, computeresidual(res, VisualGeometryOptimization.costvariables(res, problem.variables)...)) for res in problem.costs[BALResidual{Float64}]]

problem = deepcopy(startproblem)
inneroptions = OptimizationOptions(; reldcost=1.0e-6, maxiters=5)
niters2 = 0
while niters2 < 1000
    local result = optimize!(problem, inneroptions)
    global niters2 += result.niterations
    kernel[] = optimizerobustifier(kernel[], squarederrors(problem))
    result.termination & TERMINATION_MAX_ITERS == 0 && break
end
auc2 = computeauc(problem, 2.0, BALResidual{Float64})

show((niters, niters2, auc1, auc2))
