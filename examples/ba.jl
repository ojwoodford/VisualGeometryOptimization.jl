using VisualGeometryOptimization, NLLSModel

# How the landmarks (the Point3D variables, selected by `eliminate`) are reduced out of the linear system:
#   :auto    - eliminate them by the Schur complement (the default)
#   :project - optimize using Variable Projection: the landmarks are re-solved to convergence at every point the
#              optimizer evaluates, so the optimizer sees the cameras only
#   :none    - optimize all the variables jointly
# Pass it on the command line, e.g. `julia examples/ba.jl project`, or edit the default here.
reduction = Symbol(get(ARGS, 1, "auto"))

NLLSModel.robustkernel(::VisualGeometryOptimization.BALResidual) = Huber2oKernel(2.)
optimizeBALproblem("problem-16-22106"; reduction);
