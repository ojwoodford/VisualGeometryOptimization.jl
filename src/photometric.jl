# Photometric residuals: a patch of points in a source image, warped into a target image, sampled there, and compared with
# the source's samples; for normalized cross-correlation, both are normalized first

# The tag of the duals with which the residual's Jacobian is computed
struct PhotometricTag end

# Dual seeds of the warp's update vector: K duals with zero value and unit partials
@generated function warpseeds(::Type{T}, ::StaticInt{K}) where {T, K}
    duals = [:(ForwardDiff.Dual{PhotometricTag}(zero($T), ForwardDiff.Partials{$K, $T}($(Tuple(T(i == j) for j in 1:K))))) for i in 1:K]
    return :(SVector{$K, ForwardDiff.Dual{PhotometricTag, $T, $K}}($(duals...)))
end

# Sample an image at the columns of a static matrix of points, returning an SVector, or at a vector of points, into a
# vector
@inline sampleat(image::Image, X::StaticMatrix{2, N}) where N = SVector(ntuple(i -> sample(image, X[:, i]), Val(N)))
# An image sampled at a dual warp's transform of the columns of a static matrix of points (for the Jacobian), in chunks of
# 8 points (beyond 16 points): the transform of the whole matrix at once is one expression over every point and every partial, which LLVM
# compiles in time superlinear in its size (minutes on Julia 1.10 for an 8 × 8 patch); a chunk's code is the same for any
# patch size. (The residual alone, of plain numbers, keeps the whole-matrix transform, which is small and faster.)
@generated function warpsample(image::Image, warp, X::StaticMatrix{2, N}) where N
    C = 8
    # Up to two chunks' worth, the whole matrix at once: small enough to compile quickly, and faster than two calls
    N <= 2C && return :(Base.@_inline_meta; sampleat(image, transform(warp, X)))
    chunks = [:(warpsamplechunk(image, warp, SMatrix{2, $(min(C, N - s)), Float64}($(Expr(:tuple, [:(X[$r, $(s + c)]) for c in 1:min(C, N - s) for r in 1:2]...))))) for s in 0:C:N-1]
    return :(Base.@_inline_meta; vcat($(chunks...)))
end
# A chunk's transform and samples, out of line: compiled once per chunk size
@noinline warpsamplechunk(image::Image, warp, Xc::StaticMatrix{2, L}) where L = sampleat(image, transform(warp, Xc))
function sampleat!(out::AbstractVector, image::Image, warp, X::Vector{SVector{2, Float64}})
    indices = eachindex(out, X) # Checks the lengths
    @inbounds for i in indices
        out[i] = sample(image, transform(warp, X[i]))
    end
    return out
end

"""
    ForwardJacobian()
    InverseJacobian()
    ESMJacobian()

The Jacobian an [`PhotometricResidual`](@ref) gives the optimizer, with respect to the warp's update `δ` (right composition,
`W · G(δ)`, in every case: only the Jacobian differs):
- `ForwardJacobian()`: the true Jacobian of the residual at the current warp (forward composition).
- `InverseJacobian()`: the Jacobian of the normalized source patch at the identity warp, computed once when the
  residual is built (inverse composition); at the solution it equals the forward one.
- `ESMJacobian()`: the mean of the two (efficient second-order minimization).
"""
abstract type AbstractJacobianStrategy end
struct ForwardJacobian <: AbstractJacobianStrategy end
struct InverseJacobian <: AbstractJacobianStrategy end
struct ESMJacobian <: AbstractJacobianStrategy end
@doc (@doc ForwardJacobian) InverseJacobian
@doc (@doc ForwardJacobian) ESMJacobian

"""
    NCCCost()
    SSDCost()

The photometric cost of an [`PhotometricPatch`](@ref), which differ only in the normalization of its source and target samples:
- `NCCCost()`: normalized cross-correlation. The patch's samples are normalized to zero mean and unit norm (FastNorm's
  `mean0norm1!!`), so the cost is invariant to an affine change of intensity.
- `SSDCost()`: the sum of squared differences of the samples as they are. The residual, and so the scale of a robust kernel,
  is in the images' intensity units.
"""
abstract type AbstractPhotometricCost end
struct NCCCost <: AbstractPhotometricCost end
struct SSDCost <: AbstractPhotometricCost end
@doc (@doc NCCCost) SSDCost

# A patch's samples, normalized for the cost (in place, if they are mutable)
@inline normalizesamples!!(::NCCCost, samples) = mean0norm1!!(samples)
@inline normalizesamples!!(::SSDCost, samples) = samples

"""
    PhotometricPatch(source::Image, points, varind = 1; level = 1, warp = HomographyWarp(), kernel = NoRobust(), jacobian = ForwardJacobian(), cost = NCCCost())

A patch for a photometric residual, normalized cross-correlation (NCC) by default: everything about it that depends only on the source image,
built once and used against any number of target images (with [`PhotometricResidual`](@ref) or [`align!`](@ref)).

`level` is the pyramid level of the patch: `source` is the source image at that level, and a residual of the patch
samples that level of a target pyramid, unless [`selectlevels!`](@ref) chooses another.

`points` are the patch's points in the source image, `(x, y)` as [`sample`](@ref): a `2 × N` `SMatrix` (a static
residual length, for small patches, such as those of [`edgelet_patch`](@ref) or the blocks of [`dense_patches`](@ref))
or a vector of `N` `SVector{2}`s (a run-time length, for a large patch such as a whole region). The source is sampled there once,
when the patch is built, and normalized for `cost`: to zero mean and unit norm for [`NCCCost`](@ref), or not at all for
[`SSDCost`](@ref).

`varind` is the index of the warp variable in the model, `warp` gives its type, and `kernel` is the robust kernel.
`jacobian` chooses the Jacobian ([`ForwardJacobian`](@ref), [`InverseJacobian`](@ref) or [`ESMJacobian`](@ref)); the
inverse and ESM ones store the source's Jacobian here.

A dynamic patch owns the buffers its residual is evaluated into, so residuals of the same dynamic patch must not be
evaluated concurrently.
"""
struct PhotometricPatch{C<:AbstractJacobianStrategy, W, P, V, K, J, B, N<:AbstractPhotometricCost}
    points::P   # Source points: a static 2 x N matrix, or a Vector of SVectors (a dynamic patch)
    source::V   # Source samples, normalized for the cost
    level::Int  # The pyramid level of the source
    centre::SVector{2, Float64} # The mean of the points
    pixelsize::Float64          # The size of the source's pixels, in image coordinates
    varind::Int # Index of the warp variable
    kernel::K   # Robust kernel
    jinverse::J # The source's Jacobian at the identity (inverse and ESM), or nothing
    buffers::B  # Buffers for a dynamic patch (nothing for a static one)
    cost::N     # The photometric cost: how the source and target samples are normalized
end
function PhotometricPatch(source::Image, points::StaticMatrix{2, N}, varind::Integer = 1; level::Integer = 1, warp = HomographyWarp(), kernel = NoRobust(), jacobian::AbstractJacobianStrategy = ForwardJacobian(), cost::AbstractPhotometricCost = NCCCost()) where N
    X = SMatrix{2, N, Float64}(points)
    t = normalizesamples!!(cost, warpsample(source, update(identitywarp(warp), warpseeds(Float64, nvars(warp))), X))
    values, Jinv = forwardresjac(t, zeros(SVector{N, Float64}))
    Jinv = storedjacobian(jacobian, Jinv)
    return PhotometricPatch{typeof(jacobian), typeof(warp), typeof(X), typeof(values), typeof(kernel), typeof(Jinv), Nothing, typeof(cost)}(X, values, level, SVector{2, Float64}(sum(X; dims = 2)) / N, source.imscale.invscale, varind, kernel, Jinv, nothing, cost)
end
function PhotometricPatch(source::Image, points::AbstractVector{<:StaticVector{2}}, varind::Integer = 1; level::Integer = 1, warp = HomographyWarp(), kernel = NoRobust(), jacobian::AbstractJacobianStrategy = ForwardJacobian(), cost::AbstractPhotometricCost = NCCCost())
    X = Vector{SVector{2, Float64}}(points)
    N = length(X)
    K = dynamic(nvars(warp))
    buffers = (duals = Vector{ForwardDiff.Dual{PhotometricTag, Float64, K}}(undef, N), res = Vector{Float64}(undef, N), jac = Matrix{Float64}(undef, N, K))
    # The source's samples, normalized for the cost, and their Jacobian at the identity warp
    t = normalizesamples!!(cost, sampleat!(buffers.duals, source, update(identitywarp(warp), warpseeds(Float64, nvars(warp))), X))
    values = ForwardDiff.value.(t)
    Jinv = storedjacobian(jacobian, [ForwardDiff.partials(t[i], j) for i in 1:N, j in 1:K])
    return PhotometricPatch{typeof(jacobian), typeof(warp), typeof(X), typeof(values), typeof(kernel), typeof(Jinv), typeof(buffers), typeof(cost)}(X, values, level, sum(X) / N, source.imscale.invscale, varind, kernel, Jinv, buffers, cost)
end

"""
    PhotometricResidual(patch::PhotometricPatch, target::Union{ImagePyramid, Image}, level = patch.level)
    PhotometricResidual(source::Image, points, target, varind; level, warp, kernel, jacobian, cost)

A photometric residual of one patch against a target image, an NLLSModel `AbstractResidual`: normalized cross-correlation
(NCC), or the sum of squared differences (SSD), as the patch's `cost`. It is a function of
one variable, the warp from source to target image coordinates, `model.variables[patch.varind]`. It holds only the
[`PhotometricPatch`](@ref) and the target, so making one for another target is cheap and copies no data; the second form builds
the patch too (see [`PhotometricPatch`](@ref) for the keywords). The target is a pyramid, of which the residual samples `level`,
by default the patch's own (see [`selectlevels!`](@ref) to choose it by the warp's scale), or an `Image`, sampled whatever
the level.

The residual at a warp `W` is the target (at the residual's level) sampled at `W`'s transform of the patch's points, normalized as the source
(for SSD, neither is), minus the source. Its Jacobian (as the patch's `jacobian` chooses) is with respect to the warp's update `δ`
(right composition, `W · G(δ)`, as the warp's `update`), at `δ = 0`, computed by forward-mode automatic differentiation
through the sampling and the normalization. The cost is `0.5 · ρ(‖r‖²)` with `ρ` the patch's robust kernel
(NLLSModel's, for example `GemanMcclureKernel(0.5)`).

For NCC, a constant patch (a flat area, or one sampled wholly out of bounds of the target) normalizes to zero, with a zero
Jacobian: FastNorm's noise floor.

A dynamic patch's residual and Jacobian are written into the patch's buffers, so the arrays `computeresidual` and
`computeresjac` return are overwritten by the next evaluation of a residual of that patch; copy them to keep them.
"""
struct PhotometricResidual{C, W, P, V, I, K, J, B, N} <: AbstractResidual
    patch::PhotometricPatch{C, W, P, V, K, J, B, N}
    target::I  # Target pyramid or image
    level::Int # The level of the target pyramid sampled
end
PhotometricResidual(patch::PhotometricPatch, target::Union{AbstractImagePyramid, Image}) = PhotometricResidual(patch, target, patch.level)
PhotometricResidual(source::Image, points::AbstractVecOrMat, target::Union{AbstractImagePyramid, Image}, varind::Integer; kwargs...) = PhotometricResidual(PhotometricPatch(source, points, varind; kwargs...), target)

# The image a residual samples: its level of the target
targetimage(res::PhotometricResidual) = targetimage(res.target, res.level)
targetimage(target::AbstractImagePyramid, level::Int) = getlevel(target, level)
targetimage(target::Image, ::Int) = target

# The identity of a warp's type
identitywarp(::W) where W = W.name.wrapper()
identitywarp(::PhotometricResidual{C, W}) where {C, W} = W.name.wrapper()
# Only the inverse and ESM residuals keep the source's Jacobian
storedjacobian(::ForwardJacobian, _) = nothing
storedjacobian(::AbstractJacobianStrategy, J) = J

const StaticPhotometricResidual{C, W} = PhotometricResidual{C, W, <:StaticMatrix}
const DynamicPhotometricResidual{C, W} = PhotometricResidual{C, W, <:Vector}

ndeps(::PhotometricResidual) = static(1)
nres(::PhotometricResidual{C, W, <:StaticMatrix{2, N}}) where {C, W, N} = static(N)
nres(res::DynamicPhotometricResidual) = length(res.patch.source)
varindices(res::PhotometricResidual) = SVector(res.patch.varind)
vartypes(::Type{<:PhotometricResidual{C, W}}) where {C, W} = Tuple{W}
robustkernel(res::PhotometricResidual) = res.patch.kernel
Base.eltype(::PhotometricResidual) = Float64

# The target samples, normalized for the cost, at a warp (of any element type, duals included)
normalizedtarget(res::StaticPhotometricResidual, warp) = normalizesamples!!(res.patch.cost, sampleat(targetimage(res), transform(warp, res.patch.points)))

# The residual
computeresidual(res::StaticPhotometricResidual, warp) = normalizedtarget(res, warp) - res.patch.source
function computeresidual(res::DynamicPhotometricResidual, warp)
    # Float64: in the residual's own buffer; any other element type (duals) allocates
    T = eltype(warp.mat)
    p = res.patch
    r = T === Float64 ? p.buffers.res : Vector{T}(undef, length(p.source))
    r = normalizesamples!!(p.cost, sampleat!(r, targetimage(res), warp, p.points))
    r .-= p.source
    return r
end

# The residual and its Jacobian: forward by duals of the warp's update vector, inverse stored, ESM their mean
computeresjac(::StaticInt, res::StaticPhotometricResidual{ForwardJacobian}, warp) = forwardresjac(res, warp)
computeresjac(::StaticInt, res::StaticPhotometricResidual{InverseJacobian}, warp) = computeresidual(res, warp), res.patch.jinverse
function computeresjac(::StaticInt, res::StaticPhotometricResidual{ESMJacobian}, warp)
    r, J = forwardresjac(res, warp)
    return r, (J + res.patch.jinverse) * 0.5
end
forwardresjac(res::StaticPhotometricResidual, warp) = forwardresjac(normalizesamples!!(res.patch.cost, warpsample(targetimage(res), update(warp, warpseeds(Float64, nvars(warp))), res.patch.points)), res.patch.source)
@generated function forwardresjac(t::SVector{N, ForwardDiff.Dual{PhotometricTag, T, K}}, source::SVector{N}) where {N, T, K}
    r = Expr(:tuple, [:(ForwardDiff.value(t[$i]) - source[$i]) for i in 1:N]...)
    J = Expr(:tuple, [:(ForwardDiff.partials(t[$i], $j)) for i in 1:N, j in 1:K]...)
    return :(SVector{$N, $T}($r), SMatrix{$N, $K, $T, $(N * K)}($J))
end

computeresjac(::StaticInt, res::DynamicPhotometricResidual{ForwardJacobian}, warp) = forwardresjac!(res, warp)
computeresjac(::StaticInt, res::DynamicPhotometricResidual{InverseJacobian}, warp) = computeresidual(res, warp), res.patch.jinverse
function computeresjac(::StaticInt, res::DynamicPhotometricResidual{ESMJacobian}, warp)
    r, J = forwardresjac!(res, warp)
    @inbounds @simd for i in eachindex(J)
        J[i] = (J[i] + res.patch.jinverse[i]) * 0.5
    end
    return r, J
end
function forwardresjac!(res::DynamicPhotometricResidual, warp)
    p = res.patch
    t = normalizesamples!!(p.cost, sampleat!(p.buffers.duals, targetimage(res), update(warp, warpseeds(Float64, nvars(warp))), p.points))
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
    PlanarPatchResidual{VT}(patch::PhotometricPatch, target::Union{ImagePyramid, Image}, homography, varind)

A photometric residual of one patch against a target image, NCC or SSD as [`PhotometricResidual`](@ref), but a
function of any variables that determine the homography from source to target image coordinates: camera poses and a
plane, for example, and the cameras' intrinsic parameters.

`homography` is that function, a callable of the variables, in order, that returns a `3 × 3` `SMatrix`, at any nonzero
scale. `VT` is the `Tuple` type of the variables, and `varind` their indices in the model. The variables may be of any
types of static size (their `nvars` a `StaticInt`), any of them may be fixed (the `unfixed` keyword of `optimize!`), and
their updates must be differentiable by ForwardDiff at zero, as this package's are. What is constant is held by the callable:

```julia
struct PlaneMotion # Two images of a plane, by cameras with a known, common calibration matrix
    K::SMatrix{3, 3, Float64, 9}
end
(h::PlaneMotion)(pose::Pose3D, plane::UnitQuaternion) = h.K * (plane.v[4] * pose.rot.m - pose.trans.v * plane.v[SOneTo(3)]') / h.K

PlanarPatchResidual{Tuple{Pose3D{Float64}, UnitQuaternion{Float64}}}(patch, target, PlaneMotion(K), SVector(1, 2))
```

The whole patch moves by one homography, so the surface must be a plane, and the cameras without lens distortion, for the
residual to be exact. Otherwise it is an approximation over the patch: for a parametric surface, a callable that
holds the patch's position can return the homography of the surface's tangent plane there.

The Jacobian is by the chain rule: that of the `PhotometricResidual` with respect to the homography's update (as the patch's
`jacobian` chooses), times that of the update with respect to the variables', by forward-mode automatic differentiation of
`homography`. The image is therefore differentiated in 8 directions, however many the variables' parameters.

The patch's `warp` can reduce those 8, and the computation with them: with a `ShiftRotateScaleWarp` the image is
differentiated in 4 directions, and the rest of the homography's update (its shear and perspective) is left out of the
Jacobian. The residual is still that of the whole homography, so the Jacobian is an approximation, unless `homography`
only returns warps of that type. It suits small images, which hardly determine the rest. An `AffineWarp` has 6 directions,
and a `TranslationWarp` 2.

The patch's `varind` is not used. A dynamic patch's residuals share its buffers, as `PhotometricResidual`'s do, and allocate
their Jacobians.
"""
struct PlanarPatchResidual{VT<:Tuple, N, R<:PhotometricResidual, F} <: AbstractResidual
    photometric::R                  # The residual as a function of the homography
    homography::F           # The homography as a function of the variables
    varind::SVector{N, Int} # Indices of the variables
end
function PlanarPatchResidual{VT}(patch::PhotometricPatch, target::Union{AbstractImagePyramid, Image}, homography, varind) where VT<:Tuple
    N = fieldcount(VT)
    length(varind) == N || throw(DimensionMismatch("$(length(varind)) variable indices given for $N variables"))
    photometric = PhotometricResidual(patch, target)
    return PlanarPatchResidual{VT, N, typeof(photometric), typeof(homography)}(photometric, homography, SVector{N, Int}(varind))
end
ndeps(::PlanarPatchResidual{VT, N}) where {VT, N} = static(N)
nres(res::PlanarPatchResidual) = nres(res.photometric)
varindices(res::PlanarPatchResidual) = res.varind
vartypes(::Type{<:PlanarPatchResidual{VT}}) where VT = VT
robustkernel(res::PlanarPatchResidual) = robustkernel(res.photometric)
Base.eltype(::PlanarPatchResidual) = Float64
computeresidual(res::PlanarPatchResidual, vars::Vararg{Any, N}) where N = computeresidual(res.photometric, castwarp(identitywarp(res.photometric), res.homography(vars...)))

function computeresjac(flags::StaticInt, res::PlanarPatchResidual, vars::Vararg{Any, N}) where N
    H = res.homography(vars...)
    warp = castwarp(identitywarp(res.photometric), H)
    r, J = computeresjac(static(1), res.photometric, warp)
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

Choose the level of the target pyramid that each photometric residual of `model` ([`PhotometricResidual`](@ref) or
[`PlanarPatchResidual`](@ref)) samples, given the model's current variables: the level on which the samples are closest to
one pixel apart, which reduces aliasing where the target shows the patch larger than the source does. Returns `model`.

The samples' spacing is that of the source's pixels (at the patch's level), warped to the target at the patch's centre: the
larger of the lengths of the warp's derivatives in `x` and `y` there. It is compared with one pixel in ratio, so the level
changes at a factor of √2, and limited to the levels that the pyramid has. (The source is sampled on the patch's level
whatever its points' spacing, so it is the source's pixels, not the points, that the target's should match in size.)

The levels then stay as they are until the next call, so the cost remains a continuous function of the variables: call this
before each `optimize!`, as [`align!`](@ref) does. The model's other costs, and residuals of a target `Image`, are unchanged.
"""
function selectlevels!(model::Model)
    foreach(costs -> selectlevels!(costs, model.variables), values(model.costs))
    return model
end
selectlevels!(costs::Vector{<:AbstractCost}, ::Vector) = costs # Not photometric
selectlevels!(costs::Vector{<:Union{PhotometricResidual, PlanarPatchResidual}}, variables::Vector) = map!(res -> selectlevel(res, costvariables(res, variables)...), costs, costs)

# The residual, on the level selected by its variables
function selectlevel(res::PhotometricResidual, warp)
    p = res.patch
    selected = PhotometricResidual(p, res.target, nearestlevel(res.target, samplespacing(warp, p.centre) * p.pixelsize, p.level))
    targetimage(selected) # Computes the level, if it is the first use of it, now rather than during the optimization
    return selected
end
selectlevel(res::R, vars...) where R<:PlanarPatchResidual = R(selectlevel(res.photometric, castwarp(identitywarp(res.photometric), res.homography(vars...))), res.homography, res.varind)
