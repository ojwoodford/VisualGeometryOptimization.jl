# Joint photometric alignment of several images of a planar scene: the poses of all the images but one, the plane, and
# the focal length that the images share, optimized together so that the images match where the plane maps them onto each
# other.
#
#   alignplanarscene(images, focal; ...) aligns gray images taken with one focal length, given roughly.
#   planar_graffiti2(; ...) runs it on a graffiti2 scene chosen at random, and compares the homographies that the poses and
#       plane give with the dataset's ground truth.
#
# Run it in a REPL or VS Code:
#   julia> include("examples/planar_scene_alignment.jl")
#   julia> result = planar_graffiti2()
#   julia> planar_graffiti2(scene = 3, fixed = 2, kernel = HuberKernel(0.5))
# The script activates the examples' environment (examples/Project.toml, which develops this package from its folder)
# and instantiates it, so it runs from any REPL, VS Code's included.
#
# The model. The world frame is the fixed image's camera frame. The variables are the camera, a SimpleCamera (one focal
# length f, for every image); a Pose3D for each other image (which takes points from the fixed camera's frame to that
# image's camera frame, X -> R * X + t); and the plane, a UnitQuaternion [n; w] (n' * X + w = 0). Image coordinates are
# pixels from the image's centre, which is taken as the principal point, so K = diag(f, f, 1). The variables map the fixed
# image to another by the homography K * (w * R - t * n') / K, so each patch of the fixed image gives a normalized
# cross-correlation residual against each other image, of three variables: the camera, that image's pose and the plane.
# The images don't determine the scene's scale, so a PlaneDistanceResidual fixes it: the plane's point seen at the fixed
# image's central pixel is at distance 1 from the fixed camera's centre. (That pixel's ray is the camera's z axis, whatever
# the focal length, so the residual doesn't depend on the camera variable.)
using Pkg
Pkg.activate(@__DIR__)
Pkg.instantiate()

using VisualGeometryOptimization, VisualGeometryDatasets, NLLSModel, SecondOrderOptimization
using StaticArrays, Static, Random, LinearAlgebra, FileIO, ImageCore, Plots
using ForwardDiff: ForwardDiff
using OptimizationVariableInterface: nvars, update
import NLLSModel: ndeps, nres, varindices, vartypes, computeresidual, computeresjac, robustkernel

######## The photometric residual of a camera, a pose and a plane ########

const Camera = SimpleCamera{Float64}
const Pose = Pose3D{Float64}
const Plane = UnitQuaternion{Float64}
const Variable = Union{Camera, Pose, Plane}

# The homography from the fixed image to an image with the given pose, by way of the plane, in coordinates from the
# images' centres
function planehomography(camera::SimpleCamera, pose::Pose3D, plane::UnitQuaternion)
    f = camera.f.val
    k = SVector(f, f, one(f))
    return (plane.v[4] * pose.rot.m - pose.trans.v * plane.v[SOneTo(3)]') .* k ./ k' # K * (...) / K
end
# The same in pixel coordinates, of images whose centre is c
function pixelhomography(camera, pose, plane, c)
    T = SMatrix{3, 3}(1, 0, 0, 0, 1, 0, c[1], c[2], 1)
    return HomographyWarp(T * planehomography(camera, pose, plane) / T)
end

# VGO's NCC residual of a patch, a function of a homography, made a function of a camera, a pose and a plane
struct PlanePatchResidual{R<:NCCPatchResidual} <: NLLSModel.AbstractResidual
    ncc::R                  # The residual as a function of the homography
    varind::SVector{3, Int} # Indices of the camera, the pose and the plane
end
ndeps(::PlanePatchResidual) = static(3)
nres(res::PlanePatchResidual) = nres(res.ncc)
varindices(res::PlanePatchResidual) = res.varind
vartypes(::Type{<:PlanePatchResidual}) = Tuple{Camera, Pose, Plane}
robustkernel(res::PlanePatchResidual) = robustkernel(res.ncc)
Base.eltype(::PlanePatchResidual) = Float64
computeresidual(res::PlanePatchResidual, camera, pose, plane) = computeresidual(res.ncc, HomographyWarp(planehomography(camera, pose, plane)))

# The Jacobian by the chain rule: that of the NCC residual with respect to the homography's 8-parameter update (VGO's),
# times that update's derivative with respect to the updates of the camera (1), the pose (6) and the plane (3). The flags'
# bits say which variables are optimized: all, or all but the camera
computeresjac(::StaticInt{7}, res::PlanePatchResidual, camera, pose, plane) =
    chainrule(res, camera, pose, plane, δ -> planehomography(update(camera, δ), update(pose, δ, 2), update(plane, δ, 8)), static(10))
computeresjac(::StaticInt{6}, res::PlanePatchResidual, camera, pose, plane) =
    chainrule(res, camera, pose, plane, δ -> planehomography(camera, update(pose, δ), update(plane, δ, 7)), static(9))
function chainrule(res, camera, pose, plane, updatedhomography::F, ::StaticInt{N}) where {F, N}
    H = planehomography(camera, pose, plane)
    r, J = computeresjac(static(1), res.ncc, HomographyWarp(H))
    Hinv = inv(H)
    return r, J * ForwardDiff.jacobian(δ -> homographyupdate(Hinv * updatedhomography(δ)), zeros(SVector{N, Float64}))
end
# The update of a HomographyWarp whose matrix, to first order, is G up to scale, for G near the identity: update matrices
# are I + M with M traceless
function homographyupdate(G)
    M = G - I * (tr(G) / 3)
    return SVector(M[1, 3], M[2, 3], (M[2, 1] - M[1, 2]) / 2, (M[1, 1] + M[2, 2]) / 2, (M[1, 1] - M[2, 2]) / 2, (M[2, 1] + M[1, 2]) / 2, M[3, 1], M[3, 2])
end

######## Alignment ########

# The 6 × 6 blocks of points that tile an image, in its pixel coordinates
function imageblocks((h, w)::Tuple)
    margin(n) = (n - 1) % 6 ÷ 2
    return dense_patches(SVector(1 + margin(w), 1 + margin(h), 2 + margin(w) + 6 * ((w - 1) ÷ 6), 2 + margin(h) + 6 * ((h - 1) ÷ 6)), static(6))
end

"""
    result = alignplanarscene(images, focal; fixed = 1, distance = 1.0, kernel = GemanMcclureKernel(0.5),
                              jacobian = ForwardJacobian(), finest = 1, focallevel = 2, options = OptimizationOptions(...))

Optimize jointly the poses of all the `images` but the `fixed` one, the plane that they all show, and their focal length,
the same for all, from the start `focal`, in pixels. The images are gray matrices of the same size, with intensities 0 to
255; their principal point is taken as their centre, and their pixels as square, without lens distortion.

The start is the plane facing the fixed camera at `distance`, and every camera at the fixed one's centre, each with a
rotation found by a search on the coarsest level of the images' pyramids. The images must therefore be taken from roughly
the same position, with their cameras' axes within about 0.3 radians. The optimization is then coarse to fine, on each
level of the pyramids from the coarsest to `finest`, each from the result of the one above. A level's costs are the
normalized cross-correlation residuals of the 6 × 6 blocks that tile the fixed image, against each other image, with the
robust `kernel`; and one `PlaneDistanceResidual`, which puts the plane at `distance` from the fixed camera along the
central pixel's ray. The focal length is optimized from level `focallevel` down, and constant on the coarser levels, whose
few pixels hardly determine it.

The images determine the focal length only as far as their homographies depart from those of any other: poorly, if the
cameras' motions between them are small or nearly parallel to a plane that they face.

Returns a named tuple: `camera`, a `SimpleCamera` (`camera.f.val` is the focal length); `poses`, a `Pose3D` per image,
from the fixed camera's frame to the image's (the identity for the fixed image); `plane`, a `UnitQuaternion` in the fixed
camera's frame; `distance`, the plane's distance along the central pixel's ray; and `levels`, for each level, its `level`,
`npatches`, `iterations`, `startcost`, `cost`, `focal` and `time` in seconds.
"""
function alignplanarscene(images::AbstractVector{<:AbstractMatrix}, focal::Real; fixed::Integer = 1, distance::Real = 1.0,
                          kernel = GemanMcclureKernel(0.5), jacobian = ForwardJacobian(), finest::Integer = 1, focallevel::Integer = 2,
                          options::OptimizationOptions = OptimizationOptions(; iterator = :levenbergmarquardt, maxiters = 100, reldcost = 1e-5, dstep = 1e-7))
    allequal(size.(images)) || throw(DimensionMismatch("the images must be the same size"))
    c = imagecentre(images[fixed])
    pyramids = [ImagePyramid(Image(im, c[1], c[2], 1.0; fill = 128)) for im in images]
    others = setdiff(eachindex(images), fixed)
    # The variables: the camera, the other images' poses, then the plane
    variables = Variable[SimpleCamera(Float64(focal)); fill(Pose3D(), length(others)); UnitQuaternion(0, 0, 1, -distance)]
    levels = []
    for l in length(pyramids[fixed].level):-1:finest
        source = pyramids[fixed].level[l]
        patches = [NCCPatch(source, pixel2image(source.imscale, X); level = l, kernel, jacobian) for X in imageblocks(size(source))]
        if isempty(levels)
            variables[2:end-1] = [searchrotation(patches, target, variables[1], variables[end], distance, options) for target in pyramids[others]]
        end
        t = @elapsed r = alignlevel!(variables, patches, pyramids[others], distance, options; unfixed = l <= focallevel ? nothing : collect(2:length(variables)))
        push!(levels, (; level = l, npatches = length(patches), iterations = r.niterations, r.startcost, cost = r.bestcost, focal = variables[1].f.val, time = t))
    end
    camera = variables[1]::Camera
    poses = [i == fixed ? Pose3D() : variables[findfirst(==(i), others) + 1]::Pose for i in eachindex(images)]
    plane = variables[end]::Plane
    return (; camera, poses, plane, distance = computeresidual(PlaneDistanceResidual(camera, SVector(0.0, 0.0), 0.0), plane)[1], levels)
end

# The centre of an image, in pixel coordinates (x, y)
imagecentre(image) = SVector((size(image, 2) + 1) / 2, (size(image, 1) + 1) / 2)

# The start of an image's pose, found on the coarsest level: a rotation, with no translation. Of a grid of rotations (about
# the camera's x and y axes up to ±0.3 radians in steps of 0.03, which at a focal length of 700 pixels are shifts of up to 210
# pixels in steps of 21; and about its z axis up to ±0.6 in steps of 0.1), the `ntries` lowest local minima of the cost are
# each optimized, with the plane but not the camera, and the one that reaches the least cost is the start
function searchrotation(patches::Vector, target::ImagePyramid, camera, plane, distance, options; ntries = 10)
    residuals = [NCCPatchResidual(patch, target) for patch in patches]
    poses = [Pose3D(Rotation3DR(0.0, 0.0, rz) * Rotation3DR(rx, ry, 0.0), Point3D()) for rx in -0.3:0.03:0.3, ry in -0.3:0.03:0.3, rz in -0.6:0.1:0.6]
    # Without translation, the homography doesn't depend on the plane
    costs = map(poses) do pose
        W = HomographyWarp(planehomography(camera, pose, plane))
        return sum(r -> computecost(r, W), residuals)
    end
    neighbours(i) = max(first(CartesianIndices(costs)), i - oneunit(i)):min(last(CartesianIndices(costs)), i + oneunit(i))
    minima = filter(i -> costs[i] == minimum(view(costs, neighbours(i))), CartesianIndices(costs))
    starts = poses[first(sort(vec(minima); by = i -> costs[i]), ntries)]
    return argmin(pose -> alignlevel!(Variable[camera, pose, plane], patches, [target], distance, options; unfixed = [2, 3]).bestcost, starts)
end

# Optimize the variables on one level (all, or those with the indices `unfixed`): every patch against every target
function alignlevel!(variables, patches::Vector{P}, targets::Vector, distance, options; unfixed = nothing) where P
    planeindex = length(variables)
    gauge = PlaneDistanceResidual(variables[1], SVector(0.0, 0.0), Float64(distance), planeindex) # At the central pixel
    R = typeof(PlanePatchResidual(NCCPatchResidual(patches[1], targets[1]), SVector(1, 2, 3)))
    model = Model(Variable, Union{R, typeof(gauge)})
    foreach(v -> addvariable!(model, v), variables)
    for (i, target) in enumerate(targets), patch in patches
        addcost!(model, PlanePatchResidual(NCCPatchResidual(patch, target), SVector(1, i + 1, planeindex)))
    end
    addcost!(model, gauge)
    result = optimize!(model, options; unfixed)
    variables .= model.variables
    return result
end

######## The figure ########

# Zero mean and unit standard deviation, with ±2 standard deviations as 0 to 1
function stretch(A)
    m = sum(A) / length(A)
    return clamp.(0.5 .+ (A .- m) ./ (4 * sqrt(sum(abs2, A .- m) / length(A))), 0, 1)
end

# The fixed image (green) overlaid with another resampled into its frame by a homography (magenta): gray where they match
function overlay(fixed::AbstractMatrix, other::AbstractMatrix, warp::HomographyWarp)
    im = Image(other, 0.0, 0.0, 1.0; fill = sum(other) / length(other))
    o = stretch([sample(im, transform(warp, SVector{2, Float64}(x, y))) for y in axes(fixed, 1), x in axes(fixed, 2)])
    return RGB.(o, stretch(fixed), o)
end

# The overlays of each other image unaligned (top) and by the result (bottom)
function overlayfigure(images, fixed, result)
    others = setdiff(eachindex(images), fixed)
    panel(i, warp, title) = plot(overlay(images[fixed], images[i], warp); title, titlefontsize = 10, framestyle = :none, legend = false)
    panels = vcat([panel(i, HomographyWarp(), "Image $i, unaligned") for i in others],
                  [panel(i, pixelhomography(result.camera, result.poses[i], result.plane, imagecentre(images[fixed])), "Image $i, optimized") for i in others])
    return plot(panels...; layout = (2, length(others)), size = (420 * length(others), 680),
                plot_title = "Fixed image $fixed green, others magenta", plot_titlefontsize = 12)
end

######## The graffiti2 example ########

# Gray images on a 0 to 255 scale, as MATLAB's rgb2gray
grayimage(file) = [0.299 * 255 * Float64(red(p)) + 0.587 * 255 * Float64(green(p)) + 0.114 * 255 * Float64(blue(p)) for p in load(file)]

"""
    result = planar_graffiti2(; scene = nothing, fixed = 1, seed = nothing, focal = 700.0, display = true, kwargs...)

Align the 4 images of one scene of VisualGeometryDatasets' graffiti2 dataset (downloaded on first use) with
[`alignplanarscene`](@ref), to which `kwargs` go. The scene (1 to 7) is chosen at random, from `seed` if given, unless
`scene` says.

The images are from an iPhone 6s, reduced to 800 × 600, and the dataset doesn't give the camera's calibration. `focal` is
the start of the focal length, in pixels, which is optimized, one for all the images. The phone's nominal focal length (29
mm equivalent) is about 670 pixels.

Prints, for each image, the largest distance between a corner of the fixed image mapped by the result's homography and by
the dataset's ground truth, for the identity homography and for the result. Returns `alignplanarscene`'s result with, in addition, `scene`, `fixed`,
`starterrors` and `errors` (those distances) and `figure`, the images overlaid on the fixed one
before and after (`nothing` without `display`).
"""
function planar_graffiti2(; scene::Union{Nothing, Integer} = nothing, fixed::Integer = 1, seed::Union{Nothing, Integer} = nothing,
                          focal::Real = 700.0, display::Bool = true, kwargs...)
    rng = isnothing(seed) ? Random.default_rng() : Xoshiro(seed)
    scenes = loadimagealignimages("graffiti2")
    sc = something(scene, rand(rng, eachindex(scenes)))
    println("graffiti2 scene $sc: image $fixed fixed")
    images = grayimage.(scenes[sc].images)
    height, width = size(images[fixed])
    result = alignplanarscene(images, focal; fixed, kwargs...)
    for v in result.levels
        println("  level $(v.level): $(v.npatches) patches, $(v.iterations) iterations, cost ",
                "$(round(v.startcost; sigdigits = 4)) -> $(round(v.cost; sigdigits = 4)), focal length $(round(v.focal; digits = 1)), $(round(v.time; digits = 2)) s")
    end

    # Compare with the ground truth homographies
    corners = (SVector(1.0, 1.0), SVector(width, 1.0), SVector{2, Float64}(width, height), SVector(1.0, height))
    cornererror(W, i) = maximum(x -> norm(transform(W, x) - transform(HomographyWarp(scenes[sc].H[fixed, i]), x)), corners)
    starterrors = [cornererror(HomographyWarp(), i) for i in eachindex(images)]
    errors = [cornererror(pixelhomography(result.camera, result.poses[i], result.plane, imagecentre(images[fixed])), i) for i in eachindex(images)]
    for i in setdiff(eachindex(images), fixed)
        println("Image $i: largest corner error $(round(starterrors[i]; digits = 1)) -> $(round(errors[i]; digits = 2)) pixels")
    end
    n = -sign(result.plane.v[4]) * normalize(result.plane.v[SOneTo(3)])
    println("Plane: normal $(round.(n; digits = 3)), distance $(result.distance) at the central pixel")

    figure = display ? overlayfigure(images, fixed, result) : nothing
    display && Base.display(figure)
    return (; result..., scene = sc, fixed, starterrors, errors, figure)
end
