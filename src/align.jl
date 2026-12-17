# Aligning a set of source patches to a target image by optimizing one warp

"""
    PatchAlignment(source::Image, patches; warp = HomographyWarp(), jacobian = ForwardJacobian(),
                   kernel = NoRobust(), normalize = false, maxiters = 100, reldcost = 1e-4, dstep = 1e-6, maxstall = 3,
                   options = OptimizationOptions(; iterator = :dogleg, maxiters, reldcost, dstep, maxstall))

The alignment of `patches` (a vector of `2 × N` matrices of points in the source image, as [`dense_patches`](@ref),
[`edgelet_patch`](@ref) or [`dso_patch`](@ref) give, or one such matrix) to any target image: an NLLSModel `Model` with
one warp variable, of the type of `warp`, and an [`NCCPatchResidual`](@ref) per patch (an [`NCCPatch`](@ref), with the
given `jacobian` and robust `kernel`), with the workspace and options to optimize it. The source is sampled once, here.
Run it against a target image from a start with [`align!`](@ref), as often as needed, against the same or other
targets: the patches, the model and its workspace are reused.

The residuals' type includes the target image's type, which is taken to be the source's: a target must be an `Image` of
the same type (the same pixel and interpolation types, as the frames of one video or the levels of their pyramids).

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
struct PatchAlignment{W, M, R, WS, O}
    model::M
    residuals::Vector{R} # The model's residuals: their targets are set by align!
    workspace::WS
    options::O
    pretransform::SMatrix{3, 3, Float64, 9} # T: image to optimization coordinates
end
function PatchAlignment(source::Image, patches::AbstractVector{<:AbstractMatrix}; warp = HomographyWarp(),
                        jacobian::AbstractJacobianStrategy = ForwardJacobian(), kernel = NoRobust(), normalize::Bool = false,
                        maxiters::Integer = 100, reldcost::Real = 1e-4, dstep::Real = 1e-6, maxstall::Integer = 3,
                        options::OptimizationOptions = OptimizationOptions(; iterator = :dogleg, maxiters, reldcost, dstep, maxstall))
    isempty(patches) && throw(ArgumentError("no patches"))
    # The pretransform T, x -> (x - c) / s, applied to the points, and its inverse folded into the images' scales
    T, Tinv = pretransform(patches, normalize)
    s, c = Tinv[1, 1], Tinv[SOneTo(2), 3]
    source = rescaled(source, s, c)
    # Until align! is given a target, the residuals' target is the source
    residuals = [NCCPatchResidual(NCCPatch(source, transformpoints(T, p), 1; warp, jacobian, kernel), source) for p in patches]
    R = eltype(residuals)
    model = Model(typeof(warp), R)
    addvariable!(model, warp)
    for r in residuals
        addcost!(model, r)
    end
    workspace = ModelWorkspace(model, options; numthreads = static(1))
    return PatchAlignment{typeof(warp), typeof(model), R, typeof(workspace), typeof(options)}(model, get(model.costs, R), workspace, options, T)
end
PatchAlignment(source::Image, patch::AbstractMatrix; kwargs...) = PatchAlignment(source, [patch]; kwargs...)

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
    warp, result = align!(alignment::PatchAlignment, target::Image, warp)

Optimize the warp of `alignment` against the `target` image from the start `warp` (of its warp type, from source to
target image coordinates), and return the final warp (the best found, of the same type, its matrix scaled so that `warp.mat[3, 3] == 1`) and
SecondOrderOptimization's `OptimizationResult` (`startcost`, `bestcost`, `niterations`, `termination`, timings and
counts). The alignment's patches, model and workspace are reused: this sets the target of each residual (a reference,
no copy) and the start, and builds nothing. It modifies the alignment's warp variable, its workspace and the buffers of
its dynamic patches, none of which carries over to the next call. The optimizer is given no callback (SecondOrderOptimization's `nullcallback`), so the solve
precompiled for each warp type (src/precompile.jl) serves every caller.
"""
function align!(alignment::PatchAlignment{W, M, R}, target::Image, warp::W) where {W, M, R}
    T = alignment.pretransform
    model = alignment.model
    # The target, in the optimization coordinates (x = s x' + c, as the source), for every residual
    s = 1 / T[1, 1]
    t = rescaled(target, s, -s * T[SOneTo(2), 3])
    typeof(t) === fieldtype(R, :target) || throw(ArgumentError("the target is an $(typeof(target)), not of the source's type $(fieldtype(R, :target))"))
    residuals = alignment.residuals
    for i in eachindex(residuals)
        residuals[i] = NCCPatchResidual(residuals[i].patch, t)
    end
    model.variables[1] = W(T * warp.mat * inv(T))
    result = optimize!(model, alignment.options; numthreads = static(1), workspace = alignment.workspace)
    H = inv(T) * model.variables[1].mat * T
    return W(H / H[3, 3]), result
end

"""
    warp, result = align(source::Image, target::Image, patches, warp; kwargs...)

Align `patches` of the `source` image to the `target` image from the start `warp`: `align!(PatchAlignment(source,
patches; warp, kwargs...), target, warp)`. See [`PatchAlignment`](@ref) for the keywords and [`align!`](@ref)
for the outputs. To align the same patches from several starts, or to several targets, build the `PatchAlignment` once
and call [`align!`](@ref).
"""
align(source::Image, target::Image, patches, warp; kwargs...) = align!(PatchAlignment(source, patches; warp, kwargs...), target, warp)
