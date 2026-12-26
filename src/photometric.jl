# Photometric residuals: a patch of points in a source image, warped into a target image, sampled there, and compared with
# the source's samples; for normalized cross-correlation, both are normalized first

# The tag of the duals with which the residual's Jacobian is computed
struct PhotometricTag end

# Dual seeds of the warp's update vector: K duals with zero value and unit partials
@generated function warpseeds(::Type{T}, ::StaticInt{K}) where {T, K}
    duals = [:(ForwardDiff.Dual{PhotometricTag}(zero($T), ForwardDiff.Partials{$K, $T}($(Tuple(T(i == j) for j in 1:K))))) for i in 1:K]
    return :(SVector{$K, ForwardDiff.Dual{PhotometricTag, $T, $K}}($(duals...)))
end

# An image sampled at a dual warp's transform of the columns of a static matrix of points (for the Jacobian), in chunks of
# 8 points (beyond 16 points): the transform of the whole matrix at once is one expression over every point and every partial, which LLVM
# compiles in time superlinear in its size (minutes on Julia 1.10 for an 8 × 8 patch); a chunk's code is the same for any
# patch size. (The residual alone, of plain numbers, keeps the whole-matrix transform, which is small and faster.)
@generated function warpsample(image::Image, warp, X::StaticMatrix{2, N}) where N
    C = 8
    # Up to two chunks' worth, the whole matrix at once: small enough to compile quickly, and faster than two calls
    N <= 2C && return :(Base.@_inline_meta; sample(image, transform(warp, X)))
    chunks = [:(warpsamplechunk(image, warp, SMatrix{2, $(min(C, N - s)), Float64}($(Expr(:tuple, [:(X[$r, $(s + c)]) for c in 1:min(C, N - s) for r in 1:2]...))))) for s in 0:C:N-1]
    return :(Base.@_inline_meta; vcat($(chunks...)))
end
# A chunk's transform and samples, out of line: compiled once per chunk size
@noinline warpsamplechunk(image::Image, warp, Xc::StaticMatrix{2, L}) where L = sample(image, transform(warp, Xc))
# Sample an image at a warp's transform of a vector of points, into a vector
function sampleat!(out::AbstractVector, image::Image, warp, X::Vector{SVector{2, Float64}})
    indices = eachindex(out, X) # Checks the lengths
    @inbounds for i in indices
        out[i] = sample(image, transform(warp, X[i]))
    end
    return out
end

abstract type AbstractJacobianStrategy end

"""
    ForwardJacobian()

A Jacobian strategy of a [`PhotometricPatch`](@ref): the true Jacobian of the residual at the current warp (forward
composition).

The strategy chooses the Jacobian given to the optimizer, with respect to the warp's update `δ`. The update is the right
composition `W · G(δ)` in every case: only the Jacobian differs. The others are [`InverseJacobian`](@ref) and
[`ESMJacobian`](@ref).
"""
struct ForwardJacobian <: AbstractJacobianStrategy end

"""
    InverseJacobian()

A Jacobian strategy of a [`PhotometricPatch`](@ref): the Jacobian of the normalized source patch at the identity warp,
computed once, when the patch is built (inverse composition). At the solution it equals the forward one. See
[`ForwardJacobian`](@ref).

It is the same matrix at every warp, so when a model's only unfixed variable is the warp, every residual has this strategy
and none has a robust kernel (as [`align!`](@ref)'s then do), the Hessian is formed once per solve, and only the gradient
at each iteration.
"""
struct InverseJacobian <: AbstractJacobianStrategy end

"""
    ESMJacobian()

A Jacobian strategy of a [`PhotometricPatch`](@ref): the mean of the forward and the inverse Jacobians (efficient second-order
minimization). See [`ForwardJacobian`](@ref) and [`InverseJacobian`](@ref).
"""
struct ESMJacobian <: AbstractJacobianStrategy end

abstract type AbstractPhotometricMetric end

"""
    NCCMetric()

The metric of a [`PhotometricPatch`](@ref) for normalized cross-correlation: the patch's source and target samples are
each normalized to zero mean and unit norm (FastNorm's `mean0norm1!!`) before they are subtracted, so the residual is
invariant to an affine change of intensity. The other metric is [`SSDMetric`](@ref); there is no
interface for adding more.
"""
struct NCCMetric <: AbstractPhotometricMetric end

"""
    SSDMetric()

The metric of a [`PhotometricPatch`](@ref) for the sum of squared differences: the source and target samples are
subtracted as they are. The residual, and so the scale of a robust kernel, is in the images' intensity units. The other
metric is [`NCCMetric`](@ref).
"""
struct SSDMetric <: AbstractPhotometricMetric end

# A patch's samples, normalized for the metric (in place, if they are mutable)
@inline normalizesamples!!(::NCCMetric, samples) = mean0norm1!!(samples)
@inline normalizesamples!!(::SSDMetric, samples) = samples

"""
    PhotometricPatch(source::Image, points; warp = HomographyWarp(), kernel = NoRobust(), jacobian = ForwardJacobian(), metric = NCCMetric())

The source side of a photometric residual: everything that depends only on the source image, built once and used against any
number of target images and variables (with [`PhotometricResidual`](@ref)).

`points` are the patch's points in the source image, `(x, y)` in image coordinates, as [`sample`](@ref): a `2 × N` static
matrix (a static residual length, for small patches, such as those of [`edgeletpatch`](@ref) or [`regionblocks`](@ref)) or
a vector of `N` `SVector{2}`s (a run-time length, for a large patch, such as [`regionpoints`](@ref)). The source is
sampled there once, when the patch is built, and normalized for `metric`: [`NCCMetric`](@ref) or [`SSDMetric`](@ref).

- `warp` gives, by its type, the updates that the residual is differentiated by. For a residual of one warp variable, it is
  that variable's type.
- `kernel` is the robust kernel (NLLSModel's).
- `jacobian` chooses the Jacobian: [`ForwardJacobian`](@ref), [`InverseJacobian`](@ref) or [`ESMJacobian`](@ref). The
  inverse and ESM ones store the source's Jacobian here.

A patch with a run-time length owns the buffers its residual is evaluated into, so residuals of the same such patch must not
be evaluated concurrently.

The fields are private: they may change in any release.
"""
struct PhotometricPatch{C<:AbstractJacobianStrategy, W, P, V, K, J, B, N<:AbstractPhotometricMetric}
    points::P   # Source points: a static 2 x N matrix, or a Vector of SVectors (a dynamic patch)
    source::V   # Source samples, normalized for the metric
    centre::SVector{2, Float64} # The mean of the points
    pixelsize::Float64          # The size of the source's pixels, in image coordinates
    kernel::K   # Robust kernel
    jinverse::J # The source's Jacobian at the identity (inverse and ESM), or nothing
    buffers::B  # Buffers for a dynamic patch (nothing for a static one)
    metric::N   # How the source and target samples are normalized
end
function PhotometricPatch(source::Image, points::StaticMatrix{2, N}; warp::AbstractProjectiveWarp = HomographyWarp(), kernel = NoRobust(), jacobian::AbstractJacobianStrategy = ForwardJacobian(), metric::AbstractPhotometricMetric = NCCMetric()) where N
    X = SMatrix{2, N, Float64}(points)
    warp = identitywarp(warp)
    t = normalizesamples!!(metric, warpsample(source, update(warp, warpseeds(Float64, nvars(warp))), X))
    values, Jinv = forwardresjac(t, zeros(SVector{N, Float64}))
    Jinv = storedjacobian(jacobian, Jinv)
    return PhotometricPatch{typeof(jacobian), typeof(warp), typeof(X), typeof(values), typeof(kernel), typeof(Jinv), Nothing, typeof(metric)}(X, values, SVector{2, Float64}(sum(X; dims = 2)) / N, source.imscale.invscale, kernel, Jinv, nothing, metric)
end
function PhotometricPatch(source::Image, points::AbstractVector{<:StaticVector{2}}; warp::AbstractProjectiveWarp = HomographyWarp(), kernel = NoRobust(), jacobian::AbstractJacobianStrategy = ForwardJacobian(), metric::AbstractPhotometricMetric = NCCMetric())
    X = Vector{SVector{2, Float64}}(points)
    N = length(X)
    N > 0 || throw(ArgumentError("a patch must have at least one point"))
    warp = identitywarp(warp)
    K = dynamic(nvars(warp))
    buffers = (duals = Vector{ForwardDiff.Dual{PhotometricTag, Float64, K}}(undef, N), res = Vector{Float64}(undef, N), jac = Matrix{Float64}(undef, N, K))
    # The source's samples, normalized for the metric, and their Jacobian at the identity warp
    t = normalizesamples!!(metric, sampleat!(buffers.duals, source, update(warp, warpseeds(Float64, nvars(warp))), X))
    values = ForwardDiff.value.(t)
    Jinv = storedjacobian(jacobian, [ForwardDiff.partials(t[i], j) for i in 1:N, j in 1:K])
    return PhotometricPatch{typeof(jacobian), typeof(warp), typeof(X), typeof(values), typeof(kernel), typeof(Jinv), typeof(buffers), typeof(metric)}(X, values, sum(X) / N, source.imscale.invscale, kernel, Jinv, buffers, metric)
end

const StaticPhotometricPatch{C, W} = PhotometricPatch{C, W, <:StaticMatrix}
const DynamicPhotometricPatch{C, W} = PhotometricPatch{C, W, <:Vector}

# The identity of a warp's type, in Float64
identitywarp(::W) where W<:AbstractProjectiveWarp = W.name.wrapper()
identitywarp(::PhotometricPatch{C, W}) where {C, W} = W.name.wrapper()
# Only the inverse and ESM patches keep the source's Jacobian
storedjacobian(::ForwardJacobian, _) = nothing
storedjacobian(::AbstractJacobianStrategy, J) = J

# The residual of a patch against an image, at a warp
patchlength(::PhotometricPatch{C, W, <:StaticMatrix{2, N}}) where {C, W, N} = static(N)
patchlength(p::DynamicPhotometricPatch) = length(p.source)
patchresidual(p::StaticPhotometricPatch, image::Image, warp) = normalizesamples!!(p.metric, sample(image, transform(warp, p.points))) - p.source
function patchresidual(p::DynamicPhotometricPatch, image::Image, warp)
    # Float64: in the patch's own buffer; any other element type (duals) allocates
    T = eltype(warp.mat)
    r = T === Float64 ? p.buffers.res : Vector{T}(undef, length(p.source))
    r = normalizesamples!!(p.metric, sampleat!(r, image, warp, p.points))
    r .-= p.source
    return r
end

# The residual and its Jacobian with respect to the warp's update: forward by duals of the warp's update vector, inverse
# stored, ESM their mean
patchresjac(p::StaticPhotometricPatch{ForwardJacobian}, image::Image, warp) = forwardresjac(p, image, warp)
patchresjac(p::StaticPhotometricPatch{InverseJacobian}, image::Image, warp) = patchresidual(p, image, warp), p.jinverse
function patchresjac(p::StaticPhotometricPatch{ESMJacobian}, image::Image, warp)
    r, J = forwardresjac(p, image, warp)
    return r, (J + p.jinverse) * 0.5
end
forwardresjac(p::StaticPhotometricPatch, image::Image, warp) = forwardresjac(normalizesamples!!(p.metric, warpsample(image, update(warp, warpseeds(Float64, nvars(warp))), p.points)), p.source)
@generated function forwardresjac(t::SVector{N, ForwardDiff.Dual{PhotometricTag, T, K}}, source::SVector{N}) where {N, T, K}
    r = Expr(:tuple, [:(ForwardDiff.value(t[$i]) - source[$i]) for i in 1:N]...)
    J = Expr(:tuple, [:(ForwardDiff.partials(t[$i], $j)) for i in 1:N, j in 1:K]...)
    return :(SVector{$N, $T}($r), SMatrix{$N, $K, $T, $(N * K)}($J))
end

patchresjac(p::DynamicPhotometricPatch{ForwardJacobian}, image::Image, warp) = forwardresjac!(p, image, warp)
patchresjac(p::DynamicPhotometricPatch{InverseJacobian}, image::Image, warp) = patchresidual(p, image, warp), p.jinverse
function patchresjac(p::DynamicPhotometricPatch{ESMJacobian}, image::Image, warp)
    r, J = forwardresjac!(p, image, warp)
    @inbounds @simd for i in eachindex(J)
        J[i] = (J[i] + p.jinverse[i]) * 0.5
    end
    return r, J
end
function forwardresjac!(p::DynamicPhotometricPatch, image::Image, warp)
    t = normalizesamples!!(p.metric, sampleat!(p.buffers.duals, image, update(warp, warpseeds(Float64, nvars(warp))), p.points))
    r, J = p.buffers.res, p.buffers.jac
    @inbounds for i in eachindex(t)
        r[i] = ForwardDiff.value(t[i]) - p.source[i]
        for j in axes(J, 2)
            J[i, j] = ForwardDiff.partials(t[i], j)
        end
    end
    return r, J
end

"""
    PhotometricResidual(patch::PhotometricPatch, target::Union{ImagePyramid, Image}, varind = 1)
    PhotometricResidual{VT}(patch::PhotometricPatch, target::Union{ImagePyramid, Image}, homography, varinds)

A photometric residual of one patch against a target image, an NLLSModel `AbstractResidual`: normalized cross-correlation
(NCC), or the sum of squared differences (SSD), as the patch's `metric`. It holds only the [`PhotometricPatch`](@ref) and the
target, so making one for another target or variable is cheap and copies no data.

The first form is a function of one variable, `model.variables[varind]`: the warp from source to target image coordinates, of
the type of the patch's `warp`. The second is a function of any variables that determine the homography from source to
target image coordinates (below).

The residual at a warp `W` is the target sampled at `W`'s transform of the patch's points, normalized as the source (for SSD,
neither is), minus the source. The cost is `0.5 · ρ(‖r‖²)` with `ρ` the patch's robust kernel (NLLSModel's, for example
`GemanMcclureKernel(0.5)`). For NCC, a constant patch (a flat area, or one sampled wholly out of bounds of the target)
normalizes to zero, with a zero Jacobian: FastNorm's noise floor.

The residual and its Jacobian are computed in `Float64`, whatever the images' element type.

If the target is a pyramid, the residual samples one level of it: the one whose pixels are closest in size to the
source's, until [`selectlevels!`](@ref) chooses one by the warp's scale. The two images' coordinates must therefore have
the same units, as those of two pyramids whose first levels have the same `ImageScale`.

The Jacobian (as the patch's `jacobian` chooses) is with respect to the warp's update `δ` (right composition, `W · G(δ)`, as
the warp's `update`), at `δ = 0`, computed by forward-mode automatic differentiation through the sampling and the
normalization. If the patch's points are a vector, the residual and Jacobian are written into the patch's buffers, so the
arrays `computeresidual` and `computeresjac` return are overwritten by the next evaluation of a residual of that patch;
copy them to keep them.

# A homography of other variables

The variables can be camera poses and a plane, for example, and the cameras' intrinsic parameters. `homography` is a callable of
the variables, in order, that returns a `3 × 3` `SMatrix`, at any nonzero scale. `VT` is the `Tuple` type of the variables,
and `varinds` their indices in the model. The variables may be of any types of static size (their `nvars` a `StaticInt`),
any of them may be fixed (the `unfixed` keyword of `optimize!`), and their updates must be differentiable by ForwardDiff at
zero, as this package's are. What is constant is held by the callable:

```julia
struct PlaneMotion # Two images of a plane, by cameras with a known, common calibration matrix
    K::SMatrix{3, 3, Float64, 9}
end
(h::PlaneMotion)(pose::Pose3D, plane::UnitQuaternion) = h.K * (plane.v[4] * pose.rot.m - pose.trans.v * plane.v[SOneTo(3)]') / h.K

PhotometricResidual{Tuple{Pose3D{Float64}, UnitQuaternion{Float64}}}(patch, target, PlaneMotion(K), SVector(1, 2))
```

The whole patch moves by one homography, so for the residual to be exact the surface must be a plane, and the cameras
without lens distortion. Otherwise it is an approximation over the patch: for a parametric surface, a callable that
holds the patch's position can return the homography of the surface's tangent plane there.

The Jacobian is by the chain rule: that with respect to the homography's update, as above, times that of the update with
respect to the variables', by forward-mode automatic differentiation of `homography`. The image is therefore differentiated
in 8 directions, however many the variables' parameters.

The patch's `warp` can reduce those 8, and the computation with them: with a `SimilarityWarp` the image is
differentiated in 4 directions, and the rest of the homography's update (its shear and perspective) is left out of the
Jacobian. The residual is still that of the whole homography, so the Jacobian is an approximation, unless `homography`
only returns warps of that type. It suits small images, which hardly determine the rest. An `AffineWarp` has 6 directions,
and a `TranslationWarp` 2.

The fields are private: they may change in any release.
"""
struct PhotometricResidual{VT<:Tuple, M, H, I, P<:PhotometricPatch} <: AbstractResidual
    patch::P
    target::I                # Target pyramid or image
    homography::H            # The homography as a function of the variables, or nothing if the variable is the warp
    varinds::SVector{M, Int} # Indices of the variables
    level::Int               # The level of the target pyramid sampled
    function PhotometricResidual{VT, M, H, I, P}(patch, target, homography, varinds, level) where {VT, M, H, I, P}
        all(>=(1), varinds) || throw(ArgumentError("variable indices must be at least 1"))
        return new{VT, M, H, I, P}(patch, target, homography, varinds, level)
    end
end
const PhotometricTarget = Union{ImagePyramid, RescaledPyramid, Image}
PhotometricResidual(patch::PhotometricPatch{C, W}, target::PhotometricTarget, varind::Integer = 1) where {C, W} =
    PhotometricResidual{Tuple{W}, 1, Nothing, typeof(target), typeof(patch)}(patch, target, nothing, SVector{1, Int}(varind), patchlevel(patch, target))
function PhotometricResidual{VT}(patch::PhotometricPatch, target::PhotometricTarget, homography, varinds) where VT<:Tuple
    M = fieldcount(VT)
    length(varinds) == M || throw(DimensionMismatch("$(length(varinds)) variable indices given for $M variables"))
    return PhotometricResidual{VT, M, typeof(homography), typeof(target), typeof(patch)}(patch, target, homography, SVector{M, Int}(varinds), patchlevel(patch, target))
end
const WarpResidual{VT<:Tuple, M} = PhotometricResidual{VT, M, Nothing} # Of a warp variable

# The level of a target whose pixels are closest in size to the source's: the patch's own, for pyramids of the same scale
patchlevel(patch::PhotometricPatch, target) = nearestlevel(target, patch.pixelsize, 1)
# The image a residual samples: its level of the target
targetimage(res::PhotometricResidual) = targetimage(res.target, res.level)
targetimage(target::ImagePyramid, level::Int) = target[level]
targetimage(target::RescaledPyramid, level::Int) = rescaled(target.pyramid[level], target.s, target.c)
targetimage(target::Image, ::Int) = target

# The warp of a residual's patch, given its variables
residualwarp(::WarpResidual, warp) = warp
residualwarp(res::PhotometricResidual, vars::Vararg{Any, N}) where N = castwarp(identitywarp(res.patch), res.homography(vars...))

ndeps(::PhotometricResidual{VT, M}) where {VT, M} = static(M)
nres(res::PhotometricResidual) = patchlength(res.patch)
varindices(res::PhotometricResidual) = res.varinds
vartypes(::Type{<:PhotometricResidual{VT}}) where VT = VT
robustkernel(res::PhotometricResidual) = res.patch.kernel
Base.eltype(::PhotometricResidual) = Float64
computeresidual(res::PhotometricResidual, vars::Vararg{Any, N}) where N = patchresidual(res.patch, targetimage(res), residualwarp(res, vars...))

# The inverse Jacobian of a warp variable is the patch's own, whatever the warp. (That of a homography of other variables is
# not constant: the chain rule's factor varies with them.)
hasconstantjacobian(::Type{<:PhotometricResidual{VT, M, Nothing, I, <:PhotometricPatch{InverseJacobian}}}) where {VT, M, I} = true
computeresjac(::StaticInt, res::WarpResidual, warp) = patchresjac(res.patch, targetimage(res), warp)
function computeresjac(flags::StaticInt, res::PhotometricResidual, vars::Vararg{Any, N}) where N
    H = res.homography(vars...)
    warp = castwarp(identitywarp(res.patch), H)
    r, J = patchresjac(res.patch, targetimage(res), warp)
    return r, chainrule(J, homographyjacobian(flags, res.homography, inv(H), vars, nvars(warp)))
end
chainrule(J::StaticMatrix, D::StaticMatrix) = J * D
chainrule(J::Matrix, D::StaticMatrix) = J * Matrix(D) # A dynamic patch's Jacobian: BLAS
# The derivative of the first N elements of the homography's update with respect to the updates of the variables whose bits
# are set in the flags
homographyjacobian(flags::StaticInt, homography::F, Hinv, vars::Tuple, N::StaticInt) where F =
    ForwardDiff.jacobian(d -> homographyupdate(Hinv * homography(updateflagged(flags, vars, d)...), N), zeros(SVector{dynamic(countflagged(flags, vars)), Float64}))
# The number of parameters of the flagged variables
@generated countflagged(::StaticInt{F}, vars::NTuple{N, Any}) where {F, N} =
    Expr(:call, :+, static(0), (:(nvars(vars[$i])) for i in 1:N if isodd(F >> (i - 1)))...)
# The variables, those flagged updated by their parts of the update vector d
@generated function updateflagged(::StaticInt{F}, vars::NTuple{N, Any}, d) where {F, N}
    start = 1
    updated = map(1:N) do i
        isodd(F >> (i - 1)) || return :(vars[$i])
        v = :(update(vars[$i], d, $start))
        start = :($start + dynamic(nvars(vars[$i])))
        return v
    end
    return Expr(:tuple, updated...)
end

"""
    selectlevels!(model::Model)

Choose the level of the target pyramid that each [`PhotometricResidual`](@ref) of `model` samples, given the model's current
variables: the level on which the samples are closest to one pixel apart, which reduces aliasing where the target shows the
patch larger than the source does. Returns `model`.

The samples' spacing is that of the source's pixels, warped to the target at the patch's centre: the
larger of the lengths of the warp's derivatives in `x` and `y` there. It is compared with one pixel in ratio, so the level
changes at a factor of √2, and limited to the levels that the pyramid has. (It is the source's pixels, not the patch's
points, that the target's should match in size, whatever the points' spacing.)

The levels then stay as they are until the next call, so the cost remains a continuous function of the variables: call this
before each `optimize!`, as [`align!`](@ref) does. The model's other costs, and residuals of a target `Image`, are unchanged.
"""
selectlevels!(model::Model) = setlevels!(warpedlevel, model)

# Set the level that each photometric residual samples to f(residual, variables...)
function setlevels!(f::F, model::Model) where F
    foreach(costs -> setlevels!(f, costs, model.variables), values(model.costs))
    return model
end
setlevels!(::Any, costs::Vector{<:AbstractCost}, ::Vector) = costs # Not photometric
setlevels!(f::F, costs::Vector{<:PhotometricResidual}, variables::Vector) where F = map!(res -> withlevel(res, f(res, costvariables(res, variables)...)), costs, costs)
withlevel(res::R, level) where R<:PhotometricResidual = R(res.patch, res.target, res.homography, res.varinds, level)

# The level closest to one pixel per sample at the warp given by the variables, and the level whose pixels are closest in
# size to the source's, whatever the variables
function warpedlevel(res::PhotometricResidual, vars...)
    p = res.patch
    return nearestlevel(res.target, samplespacing(residualwarp(res, vars...), p.centre) * p.pixelsize, patchlevel(p, res.target))
end
sourcelevel(res::PhotometricResidual, vars...) = patchlevel(res.patch, res.target)
