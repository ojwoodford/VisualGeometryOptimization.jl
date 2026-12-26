module VisualGeometryOptimization
# Export the API
# Types
export Rotation3DR, Rotation3DL, Point3D, Pose3D, EffPose3D, UnitVec3D, UnitPose3D, UnitQuaternion # 3D geometry variable types
export SimpleCamera, NoDistortionCamera, ExtendedUnifiedCamera, BarrelDistortion, EULensDistortion # Camera sensor & lens variable types
export HomographyWarp, AffineWarp, SimilarityWarp, TranslationWarp # Warp variable types
export ImageScale, Image, ImagePyramid # Image variable types
# Functions
export transform, fourpointhomography, rodrigues, invrodrigues, project, proj2rot # Multi-view geometry helper functions
export ideal2image, image2ideal, ideal2distorted, distorted2ideal, convertlens # Camera and lens transformations
export sample, image2pixel, pixel2image, pixelmatrix # Image sampling and transformations
export extractedgelets, computeorder # Feature extraction
export regionpoints, regionblocks, edgeletpatch, dsopatch # Sample layouts
export PhotometricPatch, PhotometricResidual, selectlevels!, ForwardJacobian, InverseJacobian, ESMJacobian, NCCMetric, SSDMetric # Photometric residuals
export PlaneDistanceResidual # Plane residuals
export PatchAlignment, align!, align # Photometric alignment
export optimizeBAproblem, optimizeBALproblem, loadBALproblem, makeBALproblem 
export optimizeEssentialMatrixproblem, loadEssentialMatrixproblem, makeEssentialMatrixproblem
export computeauc # Error metric computation 

using StaticArrays, LinearAlgebra, Static
using ImageCore: Gray, gray, AbstractGray, Colorant, RGB, N0f8
using Interpolations: AbstractInterpolation, BSpline, Linear, extrapolate, interpolate
using ForwardDiff: ForwardDiff
using FastNorm: mean0norm1!!
using VisualGeometryDatasets: loadbaldataset, loadransac2020twoview
import OptimizationVariableInterface: nvars, update
using OptimizationVariableInterface: ZeroToInfScalar, ZeroToOneScalar
import NLLSModel: ndeps, nres, varindices, vartypes, computeresidual, computeresjac, generatemeasurement, robustkernel, hasconstantjacobian
using NLLSModel: Model, ModelWorkspace, AbstractCost, AbstractResidual, SimpleError2, NoRobust, addvariable!, addcost!
using SecondOrderOptimization: OptimizationOptions, optimize!, printoutcallback
using PrecompileTools: @setup_workload, @compile_workload

include("utils.jl")
include("autodiff.jl")
include("camera.jl")	
include("geometry.jl")
include("plane.jl")
include("warp.jl")
include("image.jl")
include("features.jl")
include("layouts.jl")
include("photometric.jl")
include("align.jl")
include("bundleadjustment.jl")
include("essentialmatrixrefinement.jl")
include("precompile.jl")
end
