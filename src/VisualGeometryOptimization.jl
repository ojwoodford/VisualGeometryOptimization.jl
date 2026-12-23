module VisualGeometryOptimization
# Export the API
# Types
export Rotation3DR, Rotation3DL, Point3D, Pose3D, EffPose3D, UnitVec3D, UnitPose3D, UnitQuaternion # 3D geometry variable types
export SimpleCamera, NoDistortionCamera, ExtendedUnifiedCamera, BarrelDistortion, EULensDistortion # Camera sensor & lens variable types
export HomographyWarp, AffineWarp, ShiftRotateScaleWarp, TranslationWarp # Warp variable types
export ImageScale, Image, ImagePyramid, getlevel # Image variable types
# Functions
export transform, fourpointhomography, rodrigues, invrodrigues, project, proj2rot # Multi-view geometry helper functions
export ideal2image, image2ideal, ideal2distorted, distorted2ideal, convertlens # Camera and lens transformations
export sample, image2pixel, pixel2image, halfsize, baseimage # Image sampling and transformations
export extract_edgelets, compute_order # Feature extraction
export dense_patches, edgelet_patch, dso_patch, EDGELET_OFFSETS # Sample layouts
export PhotometricPatch, PhotometricResidual, PlanarPatchResidual, selectlevels!, ForwardJacobian, InverseJacobian, ESMJacobian, NCCCost, SSDCost # Photometric residuals
export PlaneDistanceResidual # Plane residuals
export PatchAlignment, align!, align # Photometric alignment
export optimizeBAproblem, optimizeBALproblem, loadBALproblem, makeBALproblem 
export optimizeEssentialMatrixproblem, loadEssentialMatrixproblem, makeEssentialMatrixproblem
export computeauc # Error metric computation 

using StaticArrays, LinearAlgebra, Static
using Images, ImageTransformations, Interpolations
using ForwardDiff: ForwardDiff
using FastNorm: mean0norm1!!
using VisualGeometryDatasets: loadbaldataset, loadransac2020twoview
import OptimizationVariableInterface: nvars, update
using OptimizationVariableInterface: ZeroToInfScalar, ZeroToOneScalar
import NLLSModel: ndeps, nres, varindices, vartypes, computeresidual, computeresjac, generatemeasurement, robustkernel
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
