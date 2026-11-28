# Essential matrix optimization on the CVPR 2020 RANSAC tutorial data.
using VisualGeometryOptimization, NLLSModel, SecondOrderOptimization

NLLSModel.robustkernel(::VisualGeometryOptimization.EpipolarResidualPair) = GemanMcclure2oKernel(1.)
optimizeEssentialMatrixproblem("st_peters_square", 1; iterator=:levenbergmarquardt_dtd);
