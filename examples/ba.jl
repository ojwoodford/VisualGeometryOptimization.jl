using VisualGeometryOptimization, NLLSModel, SecondOrderOptimization

problem = loadBALproblem("problem-16-22106")
options = OptimizationOptions(; reldcost=1.0e-6, maxiters=100)
NLLSModel.robustkernel(::VisualGeometryOptimization.BALResidual) = HuberKernel(3.)

function myfun(problem, options)
    result = optimize!(problem, options; callback=printoutcallback)
    display(result)
    return nothing
end

myfun(problem, options)
