# Aligning a set of source patches to a target image pyramid by optimizing one warp

# The points of a patch, as a PhotometricPatch takes
const PatchPoints = Union{StaticMatrix{2}, AbstractVector{<:StaticVector{2}}}
eachpoint(p::StaticMatrix{2, N}) where N = ntuple(i -> p[:, i], Val(N))
eachpoint(p::AbstractVector) = p

"""
    PatchAlignment(source::Image, patches; warp = HomographyWarp(), jacobian = ForwardJacobian(), kernel = NoRobust(),
                   metric = NCCMetric(), normalize = false, selectlevel = true,
                   options = OptimizationOptions(; iterator = :dogleg, maxiters = 100, reldcost = 1e-4, dstep = 1e-6, maxstall = 3))

The alignment of `patches` to any target pyramid: an NLLSModel `Model` with one warp variable, of the type of `warp`, and a
[`PhotometricResidual`](@ref) per patch, with the workspace and options to optimize it. Run it against a target from a start
with [`align!`](@ref), as often as needed, against the same or other targets: the patches, the model and its workspace are
reused.

`patches` is a vector of patches of points in the source image, each as [`PhotometricPatch`](@ref) takes, such as
[`regionblocks`](@ref) gives; or one such patch, such as [`regionpoints`](@ref) gives. `source` is sampled there once,
here. It can be any level of the source's pyramid. `jacobian`, the robust `kernel` and `metric` are those of each
[`PhotometricPatch`](@ref).

With `selectlevel = true`, [`align!`](@ref) samples the target pyramid, for each patch, on the level where its samples are
closest to one pixel apart at the start warp (see [`selectlevels!`](@ref)). Otherwise it samples, for every patch, the
level whose pixels are closest in size to the source's.

The residuals' type includes the target pyramid's type, which is taken to be that of a pyramid of the source: a target
must be an `ImagePyramid` of images of the source's type (the same pixel and scale types, as the pyramids of the frames of
one video). Its size, and so its number of levels, may differ.

The optimizer runs on one thread, with the given `options`, SecondOrderOptimization's `OptimizationOptions`. The default
is the dogleg, which stops after at most 100 iterations, when an iteration changes the cost by less than 1e-4 times the
best cost (up or down), when the step's largest element is below 1e-6, or after more than 3 iterations without a
significant improvement. Options given replace all of these.

With `normalize = true`, the warp is optimized in coordinates centred on the patches' points and scaled so that their
root-mean-square distance from the centre is 1: the variable is
`T · W · T⁻¹`, where `T` maps image coordinates to the normalized ones, so that its translation and projective parameters
have similar scales. The warp given to [`align!`](@ref) and returned by it is always `W`, in image coordinates.

The fields are private, and this type may change as coarse-to-fine alignment is added to the package.
"""
struct PatchAlignment{W, M, P, WS, O}
    model::M
    target::RescaledPyramid{P} # The pyramid every residual samples: that given to align!, in the optimization coordinates
    selectlevel::Bool # Whether align! selects the target's level for each patch by the warp, or by the source's pixel size
    workspace::WS
    options::O
    pretransform::SMatrix{3, 3, Float64, 9} # T: image to optimization coordinates
end
function PatchAlignment(source::Image, patches::AbstractVector{<:PatchPoints}; warp::AbstractProjectiveWarp = HomographyWarp(),
                        jacobian::AbstractJacobianStrategy = ForwardJacobian(), kernel = NoRobust(), metric::AbstractPhotometricMetric = NCCMetric(),
                        normalize::Bool = false, selectlevel::Bool = true,
                        options::OptimizationOptions = OptimizationOptions(; iterator = :dogleg, maxiters = 100, reldcost = 1e-4, dstep = 1e-6, maxstall = 3))
    isempty(patches) && throw(ArgumentError("no patches"))
    warp = identitywarp(warp)
    # The pretransform T, x -> (x - c) / s, applied to the points, and its inverse folded into the images' scales
    T, Tinv = pretransform(patches, normalize)
    s, c = Tinv[1, 1], Tinv[SOneTo(2), 3]
    # The pyramid the residuals share: only the source, until align! is given a target
    target = RescaledPyramid(ImagePyramid(source; nlevels = 1), s, c)
    source = rescaled(source, s, c)
    residuals = [PhotometricResidual(PhotometricPatch(source, transformpoints(T, p); warp, jacobian, kernel, metric), target) for p in patches]
    model = Model(typeof(warp), eltype(residuals))
    addvariable!(model, warp)
    for r in residuals
        addcost!(model, r)
    end
    workspace = ModelWorkspace(model, options; numthreads = static(1))
    return PatchAlignment{typeof(warp), typeof(model), typeof(target.pyramid), typeof(workspace), typeof(options)}(model, target, selectlevel, workspace, options, T)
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

"""
    warp, result = align!(alignment::PatchAlignment, target::ImagePyramid, warp)

Optimize the warp of `alignment` against the `target` pyramid from the start `warp`, from source to target image
coordinates. Return the final warp, the best found, and SecondOrderOptimization's `OptimizationResult` (`startcost`,
`bestcost`, `niterations`, `termination`, timings and counts), whose fields are documented, and versioned, there.

The start must be of the alignment's kind of warp. The final warp is too, in `Float64`, and its matrix is scaled so that
`warp.mat[3, 3] == 1`.

The alignment's patches, model and workspace are reused, and no pixels are copied. Each call sets the target, the start,
and the level that each patch samples, which is constant during the optimization (see [`selectlevels!`](@ref)). Nothing of a
call carries over to the next, but an alignment must not be used by two calls at once.
"""
function align!(alignment::PatchAlignment{W, M, P}, target::ImagePyramid, warp::AbstractProjectiveWarp) where {W, M, P}
    typeof(identitywarp(warp)) === W || throw(ArgumentError("the start is a $(typeof(warp)), but the alignment is of a $W"))
    T = alignment.pretransform
    model = alignment.model
    typeof(target) === P || throw(ArgumentError("the target is an $(typeof(target)), not of the source's type $P"))
    alignment.target.pyramid = target
    model.variables[1] = W(T * warp.mat * inv(T))
    alignment.selectlevel ? selectlevels!(model) : setlevels!(sourcelevel, model)
    # No callback, so that the solve precompiled for each warp type (src/precompile.jl) serves every caller
    result = optimize!(model, alignment.options; numthreads = static(1), workspace = alignment.workspace)
    H = inv(T) * model.variables[1].mat * T
    return W(H / H[3, 3]), result
end

"""
    warp, result = align(source::Image, target::ImagePyramid, patches, warp; kwargs...)
    warp, result = align(source::Image, target::Image, patches, warp; kwargs...)

Align `patches` of the `source` image to the `target` pyramid from the start `warp`: `align!(PatchAlignment(source,
patches; warp, kwargs...), target, warp)`. A target image is taken as a one-level pyramid. See [`PatchAlignment`](@ref)
for the keywords and [`align!`](@ref) for the outputs. To align the same patches from several starts, or to several
targets, build the `PatchAlignment` once and call [`align!`](@ref).
"""
align(source::Image, target::ImagePyramid, patches, warp; kwargs...) = align!(PatchAlignment(source, patches; warp, kwargs...), target, warp)
align(source::Image, target::Image, patches, warp; kwargs...) = align(source, ImagePyramid(target; nlevels = 1), patches, warp; kwargs...)
