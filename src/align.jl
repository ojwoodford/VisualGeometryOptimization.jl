# Aligning a set of source patches to a target image pyramid by optimizing one warp

# The points of a patch, as an PhotometricPatch takes
const PatchPoints = Union{StaticMatrix{2}, AbstractVector{<:StaticVector{2}}}
eachpoint(p::StaticMatrix{2, N}) where N = ntuple(i -> p[:, i], Val(N))
eachpoint(p::AbstractVector) = p

"""
    PatchAlignment(source::Image, patches; level = 1, warp = HomographyWarp(), jacobian = ForwardJacobian(),
                   kernel = NoRobust(), cost = NCCCost(), normalize = false, selectlevel = true, maxiters = 100, reldcost = 1e-4, dstep = 1e-6, maxstall = 3,
                   options = OptimizationOptions(; iterator = :dogleg, maxiters, reldcost, dstep, maxstall))

The alignment of `patches` (a vector of patches of points in the source image, each as an [`PhotometricPatch`](@ref) takes and as
[`dense_patches`](@ref), [`edgelet_patch`](@ref) or [`dso_patch`](@ref) give; or one such patch) to any target pyramid: an NLLSModel `Model`
with one warp variable, of the type of `warp`, and an [`PhotometricResidual`](@ref) per patch (an [`PhotometricPatch`](@ref), with
the given `jacobian`, robust `kernel` and photometric `cost`, [`NCCCost`](@ref) or [`SSDCost`](@ref)), with the workspace and options to optimize it. The patches are of pyramid
level `level`: `source` is the source image at that level, sampled once, here. With `selectlevel = true`, [`align!`](@ref)
samples the target pyramid, for each patch, on the level where its samples are closest to one pixel apart at the start warp
(see [`selectlevels!`](@ref)); otherwise on `level`, for every patch. Run it against a target pyramid from a start with [`align!`](@ref), as often as needed, against
the same or other targets: the patches, the model and its workspace are reused.

The residuals' type includes the target pyramid's type, which is taken to be that of a pyramid of the source: a target
must be an `ImagePyramid` of images of the source's type (the same pixel and interpolation types, as the pyramids of
the frames of one video). Its size, and so its number of levels, may differ, but with `selectlevel = false` it must have
the patches' level.

The optimizer is SecondOrderOptimization's dogleg, on one thread. It stops after at most `maxiters`
iterations, when an iteration changes the cost by less than `reldcost` times the best cost (up or down), when the step's
largest element is below `dstep`, or after more than `maxstall` iterations without a significant improvement. `options`, an
`OptimizationOptions`, replaces all of these: the optimizer and its stopping options are then those given (`maxiters`,
`reldcost`, `dstep` and `maxstall` are ignored).

With `normalize = true`, the warp is optimized in coordinates centred on the patches' points and scaled so that their
root-mean-square distance from the centre is 1: the variable is
`T · W · T⁻¹`, where `T` maps image coordinates to the normalized ones, so that its translation and projective parameters
have similar scales. The warp given to [`align!`](@ref) and returned by it is always `W`, in image coordinates.
"""
struct PatchAlignment{W, M, P, WS, O}
    model::M
    target::P   # The pyramid every residual samples: align! sets its levels to the target's
    level::Int  # The patches' level
    selectlevel::Bool # Whether align! selects the target's level for each patch, or samples the patches' level
    workspace::WS
    options::O
    pretransform::SMatrix{3, 3, Float64, 9} # T: image to optimization coordinates
end
function PatchAlignment(source::Image, patches::AbstractVector{<:PatchPoints}; level::Integer = 1, warp = HomographyWarp(),
                        jacobian::AbstractJacobianStrategy = ForwardJacobian(), kernel = NoRobust(), cost::AbstractPhotometricCost = NCCCost(), normalize::Bool = false, selectlevel::Bool = true,
                        maxiters::Integer = 100, reldcost::Real = 1e-4, dstep::Real = 1e-6, maxstall::Integer = 3,
                        options::OptimizationOptions = OptimizationOptions(; iterator = :dogleg, maxiters, reldcost, dstep, maxstall))
    isempty(patches) && throw(ArgumentError("no patches"))
    # The pretransform T, x -> (x - c) / s, applied to the points, and its inverse folded into the images' scales
    T, Tinv = pretransform(patches, normalize)
    s, c = Tinv[1, 1], Tinv[SOneTo(2), 3]
    level >= 1 || throw(ArgumentError("level must be at least 1"))
    source = rescaled(source, s, c)
    # The pyramid the residuals share: until align! is given a target, its levels are all the source
    target = ImagePyramid(fill(source, level))
    residuals = [PhotometricResidual(PhotometricPatch(source, transformpoints(T, p), 1; level, warp, jacobian, kernel, cost), target) for p in patches]
    model = Model(typeof(warp), eltype(residuals))
    addvariable!(model, warp)
    for r in residuals
        addcost!(model, r)
    end
    workspace = ModelWorkspace(model, options; numthreads = static(1))
    return PatchAlignment{typeof(warp), typeof(model), typeof(target), typeof(workspace), typeof(options)}(model, target, level, selectlevel, workspace, options, T)
end
PatchAlignment(source::Image, patch::PatchPoints; kwargs...) = PatchAlignment(source, [patch]; kwargs...)

# The pretransform that centres the points on their mean and scales them to unit root-mean-square distance from it
function pretransform(patches, normalize::Bool)
    normalize || return SMatrix{3, 3, Float64}(I), SMatrix{3, 3, Float64}(I)
    n = sum(p -> length(eachpoint(p)), patches)
    c = sum(p -> sum(eachpoint(p)), patches) / n
    s = sqrt(sum(p -> sum(x -> sum(abs2, x - c), eachpoint(p)), patches) / n)
    T = SMatrix{3, 3, Float64}(1 / s, 0.0, 0.0, 0.0, 1 / s, 0.0, -c[1] / s, -c[2] / s, 1.0)
    Tinv = SMatrix{3, 3, Float64}(s, 0.0, 0.0, 0.0, s, 0.0, c[1], c[2], 1.0)
    return T, Tinv
end
transformpoints(T, p::StaticMatrix{2}) = T[SOneTo(2), SOneTo(2)] * p .+ T[SOneTo(2), 3]
transformpoints(T, p::AbstractVector) = [T[SOneTo(2), SOneTo(2)] * x + T[SOneTo(2), 3] for x in p]
# An image whose coordinates are x' with x = s x' + c: the same pixels, with the scale composed
rescaled(image::Image, s, c) = Image(image.iminterpolator, ImageScale(image2pixel(image.imscale, c), s * image.imscale.scale))

"""
    warp, result = align!(alignment::PatchAlignment, target::ImagePyramid, warp)

Optimize the warp of `alignment` against the `target` pyramid from the start `warp` (of its warp type, from source to
target image coordinates), and return the final warp (the best found, of the same type, its matrix scaled so that `warp.mat[3, 3] == 1`) and
SecondOrderOptimization's `OptimizationResult` (`startcost`, `bestcost`, `niterations`, `termination`, timings and
counts). The alignment's patches, model and workspace are reused: this sets the levels of the pyramid the residuals
share to the target's (references, no copy of pixels), the start, and the level that each patch samples (once: it is
constant during the optimization, see [`selectlevels!`](@ref)), and builds nothing. It modifies the alignment's warp variable, its workspace and the buffers of
its dynamic patches, none of which carries over to the next call. The optimizer is given no callback (SecondOrderOptimization's `nullcallback`), so the solve
precompiled for each warp type (src/precompile.jl) serves every caller.
"""
function align!(alignment::PatchAlignment{W, M, P}, target::ImagePyramid, warp::W) where {W, M, P}
    T = alignment.pretransform
    model = alignment.model
    typeof(target) === P || throw(ArgumentError("the target is an $(typeof(target)), not of the source's type $P"))
    alignment.selectlevel || length(target.level) >= alignment.level || throw(ArgumentError("the target pyramid has no level $(alignment.level)"))
    # The target's levels, in the optimization coordinates (x = s x' + c, as the source), in the residuals' pyramid
    s = 1 / T[1, 1]
    c = -s * T[SOneTo(2), 3]
    levels = resize!(alignment.target.level, length(target.level))
    for i in eachindex(levels)
        levels[i] = rescaled(target.level[i], s, c)
    end
    model.variables[1] = W(T * warp.mat * inv(T))
    alignment.selectlevel && selectlevels!(model)
    result = optimize!(model, alignment.options; numthreads = static(1), workspace = alignment.workspace)
    H = inv(T) * model.variables[1].mat * T
    return W(H / H[3, 3]), result
end

"""
    warp, result = align(source::Image, target::ImagePyramid, patches, warp; level = 1, kwargs...)
    warp, result = align(source::Image, target::Image, patches, warp; kwargs...)

Align `patches` of the `source` image to the `target` pyramid from the start `warp`: `align!(PatchAlignment(source,
patches; warp, kwargs...), target, warp)`. A target image is taken as a one-level pyramid. See [`PatchAlignment`](@ref) for the keywords and [`align!`](@ref)
for the outputs. To align the same patches from several starts, or to several targets, build the `PatchAlignment` once
and call [`align!`](@ref).
"""
align(source::Image, target::ImagePyramid, patches, warp; kwargs...) = align!(PatchAlignment(source, patches; warp, kwargs...), target, warp)
align(source::Image, target::Image, patches, warp; kwargs...) = align(source, ImagePyramid([target]), patches, warp; kwargs...)
