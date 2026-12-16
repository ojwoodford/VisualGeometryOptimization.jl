# Aligning a set of source patches to a target image by optimizing one warp

"""
    AlignmentResult

The outcome of an alignment ([`align!`](@ref)), with fields:
- `warp`: the final warp (the best found), from source to target image coordinates, of the type the alignment was set up
  with, its matrix scaled so that `warp.mat[3, 3] == 1`.
- `startcost`, `cost`: the cost at the start and at `warp`.
- `costs`: with `storecosts = true` ([`align!`](@ref)), the cost of each iteration's trial step, in order (steps that
  raised the cost included), after `startcost`; otherwise empty.
- `iterations`: the number of iterations.
- `time`: the wall-clock time of the optimization, in seconds.
- `termination`: SecondOrderOptimization's termination flags (`OptimizationResult`'s `termination`).
"""
struct AlignmentResult{W}
    warp::W
    startcost::Float64
    cost::Float64
    costs::Vector{Float64}
    iterations::Int
    time::Float64
    termination::Int
end

# The optimizer's callback with `storecosts = true`: stores the cost of each trial step. Otherwise the optimizer is given
# `nullcallback`. Both have fixed types, so the solve precompiled for them (src/precompile.jl) serves every caller
struct StoreCosts
    costs::Vector{Float64}
end
(s::StoreCosts)(cost, unusedargs...) = (push!(s.costs, cost); (cost, 0))

"""
    PatchAlignment(source::Image, target::Image, patches; warp = HomographyWarp(), jacobian = ForwardJacobian(),
                   kernel = NoRobust(), normalize = false, maxiters = 100, reldcost = 1e-4, dstep = 1e-6, maxstall = 3,
                   options = OptimizationOptions(; iterator = :dogleg, maxiters, reldcost, dstep, maxstall))

The alignment of `patches` (a vector of `2 × N` matrices of points in the source image, as [`dense_patches`](@ref),
[`edgelet_patch`](@ref) or [`dso_patch`](@ref) give, or one such matrix) to the `target` image: an NLLSModel `Model` with
one warp variable, of the type of `warp`, and an [`NCCPatchResidual`](@ref) per patch (with the given `jacobian` and
robust `kernel`), with the workspace and options to optimize it. The source is sampled once, here. Run it from a start
with [`align!`](@ref), as often as needed: the model and its workspace are reused.

The optimizer is SecondOrderOptimization's dogleg, on one thread. Its stopping options come from MATLAB's
`directAlign` optimizer parameters `[100 1e-4 1e-6 3]`: at most `maxiters` iterations; stop when an iteration changes
the cost by less than `reldcost` times the best cost (MATLAB: an improvement of less than `1e-4` times the best cost;
SecondOrderOptimization also stops on a rise that small, where MATLAB counts it a failure), when the step's largest
element is below `dstep` (MATLAB: `max|δ| < 1e-6`), or after more than `maxstall` iterations without a significant
improvement (MATLAB: more than 3 consecutive iterations without improvement). `options`, an `OptimizationOptions`,
replaces all of these: the optimizer and its stopping options are then those given (`maxiters`, `reldcost`, `dstep` and
`maxstall` are ignored).

With `normalize = true`, the warp is optimized in coordinates centred on the patches' points and scaled so that their
root-mean-square distance from the centre is 1 (MATLAB's unused `pretransform` option): the variable is
`T · W · T⁻¹`, where `T` maps image coordinates to the normalized ones, so that its translation and projective parameters
have similar scales. The warp given to [`align!`](@ref) and returned by it is always `W`, in image coordinates.
"""
struct PatchAlignment{W, M, WS, O}
    model::M
    workspace::WS
    options::O
    callback::StoreCosts
    pretransform::SMatrix{3, 3, Float64, 9} # T: image to optimization coordinates
end
function PatchAlignment(source::Image, target::Image, patches::AbstractVector{<:AbstractMatrix}; warp = HomographyWarp(),
                        jacobian::AbstractJacobianStrategy = ForwardJacobian(), kernel = NoRobust(), normalize::Bool = false,
                        maxiters::Integer = 100, reldcost::Real = 1e-4, dstep::Real = 1e-6, maxstall::Integer = 3,
                        options::OptimizationOptions = OptimizationOptions(; iterator = :dogleg, maxiters, reldcost, dstep, maxstall))
    isempty(patches) && throw(ArgumentError("no patches"))
    # The pretransform T, x -> (x - c) / s, applied to the points, and its inverse folded into the images' scales
    T, Tinv = pretransform(patches, normalize)
    s, c = Tinv[1, 1], Tinv[SOneTo(2), 3]
    source = rescaled(source, s, c)
    target = rescaled(target, s, c)
    residuals = [NCCPatchResidual(source, transformpoints(T, p), target, 1; warp, jacobian, kernel) for p in patches]
    model = Model(typeof(warp), eltype(residuals))
    addvariable!(model, warp)
    for r in residuals
        addcost!(model, r)
    end
    workspace = ModelWorkspace(model, options; numthreads = static(1))
    return PatchAlignment{typeof(warp), typeof(model), typeof(workspace), typeof(options)}(model, workspace, options, StoreCosts(Float64[]), T)
end
PatchAlignment(source::Image, target::Image, patch::AbstractMatrix; kwargs...) = PatchAlignment(source, target, [patch]; kwargs...)

# The pretransform that centres the points on their mean and scales them to unit root-mean-square distance from it
function pretransform(patches, normalize::Bool)
    normalize || return SMatrix{3, 3, Float64}(I), SMatrix{3, 3, Float64}(I)
    n = sum(p -> size(p, 2), patches)
    c = sum(p -> SVector(sum(view(p, 1, :)), sum(view(p, 2, :))), patches) / n
    s = sqrt(sum(p -> sum(i -> sum(abs2, SVector(p[1, i], p[2, i]) - c), axes(p, 2)), patches) / n)
    T = SMatrix{3, 3, Float64}(1 / s, 0.0, 0.0, 0.0, 1 / s, 0.0, -c[1] / s, -c[2] / s, 1.0)
    Tinv = SMatrix{3, 3, Float64}(s, 0.0, 0.0, 0.0, s, 0.0, c[1], c[2], 1.0)
    return T, Tinv
end
transformpoints(T, p::StaticMatrix{2}) = T[SOneTo(2), SOneTo(2)] * p .+ T[SOneTo(2), 3]
transformpoints(T, p::AbstractMatrix) = T[SOneTo(2), SOneTo(2)] * p .+ T[SOneTo(2), 3]
# An image whose coordinates are x' with x = s x' + c: the same pixels, with the scale composed
rescaled(image::Image, s, c) = Image(image.iminterpolator, ImageScale(image2pixel(image.imscale, c), s * image.imscale.scale))

"""
    result = align!(alignment::PatchAlignment, warp; storecosts = false)

Optimize the warp of `alignment` from the start `warp` (of its warp type, from source to target image coordinates), and
return an [`AlignmentResult`](@ref). The alignment's model and workspace are reused, so after the first call this
builds nothing. With `storecosts = true` the result's `costs` holds the cost of every iteration's trial step; otherwise
it is empty and the optimizer is given no callback.
"""
function align!(alignment::PatchAlignment{W}, warp::W; storecosts::Bool = false) where W
    T = alignment.pretransform
    model = alignment.model
    model.variables[1] = W(T * warp.mat * inv(T))
    empty!(alignment.callback.costs)
    t = time_ns()
    # Two calls, each with a callback of a fixed type (precompiled), rather than one with a callback of either type
    result = storecosts ?
        optimize!(model, alignment.options; numthreads = static(1), workspace = alignment.workspace, callback = alignment.callback) :
        optimize!(model, alignment.options; numthreads = static(1), workspace = alignment.workspace)
    t = (time_ns() - t) * 1e-9
    H = inv(T) * model.variables[1].mat * T
    return AlignmentResult(W(H / H[3, 3]), result.startcost, result.bestcost, copy(alignment.callback.costs), result.niterations, t, result.termination)
end

"""
    result = align(source::Image, target::Image, patches, warp; kwargs...)

Align `patches` of the `source` image to the `target` image from the start `warp`: `align!(PatchAlignment(source,
target, patches; warp, kwargs...), warp; storecosts)`. See [`PatchAlignment`](@ref) for the keywords and [`AlignmentResult`](@ref)
for the result. To align the same patches from several starts, build the `PatchAlignment` once and call
[`align!`](@ref).
"""
align(source::Image, target::Image, patches, warp; storecosts::Bool = false, kwargs...) =
    align!(PatchAlignment(source, target, patches; warp, kwargs...), warp; storecosts)
