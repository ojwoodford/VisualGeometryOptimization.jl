# Photometric residuals: a patch of points in a source image, warped into a target image, sampled there, normalized
# and compared with the source's normalized samples

# The tag of the duals with which the residual's Jacobian is computed
struct NCCTag end

# Dual seeds of the warp's update vector: K duals with zero value and unit partials
@generated function warpseeds(::Type{T}, ::StaticInt{K}) where {T, K}
    duals = [:(ForwardDiff.Dual{NCCTag}(zero($T), ForwardDiff.Partials{$K, $T}($(Tuple(T(i == j) for j in 1:K))))) for i in 1:K]
    return :(SVector{$K, ForwardDiff.Dual{NCCTag, $T, $K}}($(duals...)))
end

# Sample an image at the columns of a static matrix of points, returning an SVector, or at the columns of a dynamic
# matrix, into a vector
@inline sampleat(image::Image, X::StaticMatrix{2, N}) where N = SVector(ntuple(i -> sample(image, X[:, i]), Val(N)))
function sampleat!(out::AbstractVector, image::Image, warp, X::AbstractMatrix)
    @inbounds for i in axes(X, 2)
        out[i] = sample(image, transform(warp, SVector(X[1, i], X[2, i])))
    end
    return out
end

"""
    ForwardJacobian()
    InverseJacobian()
    ESMJacobian()

The Jacobian an [`NCCPatchResidual`](@ref) gives the optimizer, with respect to the warp's update `δ` (right composition,
`W · G(δ)`, in every case: only the Jacobian differs, as in MATLAB's `directAlign`):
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
    NCCPatchResidual(source::Image, points, target::Image, varind; warp = HomographyWarp(), kernel = NoRobust(), jacobian = ForwardJacobian())

A normalized cross-correlation (NCC) residual of one patch, an NLLSModel `AbstractResidual` of one variable, the warp
from source to target image coordinates, `model.variables[varind]`, of the type of `warp`.

`points` are the patch's points in the source image, `(x, y)` as [`sample`](@ref): a `2 × N` `SMatrix` (a static
residual length, for small patches, such as those of [`edgelet_patch`](@ref) or the blocks of [`dense_patches`](@ref))
or a `2 × N` `Matrix` (a run-time length, for a large patch such as a whole region). The source is sampled there once,
when the residual is built, and normalized to zero mean and unit norm (FastNorm's `mean0norm1!!`). The residual at a
warp `W` is the target sampled at `W`'s transform of the points, normalized the same way, minus the normalized source.

`jacobian` chooses the Jacobian `computeresjac` returns ([`ForwardJacobian`](@ref), [`InverseJacobian`](@ref) or
[`ESMJacobian`](@ref)): all are derivatives with respect to the warp's update `δ` (right composition, `W · G(δ)`, as the
warp's `update`), at `δ = 0`, computed by forward-mode automatic differentiation through the sampling and the
normalization.

The cost is `0.5 · ρ(‖r‖²)` with `ρ` the robust `kernel` (NLLSModel's, for example `GemanMcclureKernel(0.5)`).

A constant patch (a flat area, or one sampled wholly out of bounds of the target) normalizes to zero, with a zero
Jacobian: FastNorm's noise floor.

A dynamic patch's residual and Jacobian are written into buffers the residual owns, so the arrays `computeresidual` and
`computeresjac` return are overwritten by the residual's next evaluation; copy them to keep them.
"""
struct NCCPatchResidual{C<:AbstractJacobianStrategy, W, P, V, I, K, J, B} <: AbstractResidual
    points::P   # Source points, 2 x N (static or dynamic)
    source::V   # Normalized source samples
    target::I   # Target image
    varind::Int # Index of the warp variable
    kernel::K   # Robust kernel
    jinverse::J # The source's Jacobian at the identity (inverse and ESM), or nothing
    buffers::B  # Per-residual buffers for a dynamic patch (nothing for a static one)
end
function NCCPatchResidual(source::Image, points::StaticMatrix{2, N}, target::Image, varind::Integer; warp = HomographyWarp(), kernel = NoRobust(), jacobian::AbstractJacobianStrategy = ForwardJacobian()) where N
    X = SMatrix{2, N, Float64}(points)
    t = mean0norm1!!(sampleat(source, transform(update(identitywarp(warp), warpseeds(Float64, nvars(warp))), X)))
    values, Jinv = forwardresjac(t, zeros(SVector{N, Float64}))
    Jinv = storedjacobian(jacobian, Jinv)
    return NCCPatchResidual{typeof(jacobian), typeof(warp), typeof(X), typeof(values), typeof(target), typeof(kernel), typeof(Jinv), Nothing}(X, values, target, varind, kernel, Jinv, nothing)
end
function NCCPatchResidual(source::Image, points::AbstractMatrix, target::Image, varind::Integer; warp = HomographyWarp(), kernel = NoRobust(), jacobian::AbstractJacobianStrategy = ForwardJacobian())
    size(points, 1) == 2 || throw(DimensionMismatch("points must be a 2 × N matrix"))
    X = Matrix{Float64}(points)
    N = size(X, 2)
    K = dynamic(nvars(warp))
    buffers = (duals = Vector{ForwardDiff.Dual{NCCTag, Float64, K}}(undef, N), res = Vector{Float64}(undef, N), jac = Matrix{Float64}(undef, N, K))
    # The source's samples, normalized, and their Jacobian at the identity warp
    t = mean0norm1!!(sampleat!(buffers.duals, source, update(identitywarp(warp), warpseeds(Float64, nvars(warp))), X))
    values = ForwardDiff.value.(t)
    Jinv = storedjacobian(jacobian, [ForwardDiff.partials(t[i], j) for i in 1:N, j in 1:K])
    return NCCPatchResidual{typeof(jacobian), typeof(warp), typeof(X), typeof(values), typeof(target), typeof(kernel), typeof(Jinv), typeof(buffers)}(X, values, target, varind, kernel, Jinv, buffers)
end

# The identity of a warp's type
identitywarp(::W) where W = W.name.wrapper()
# Only the inverse and ESM residuals keep the source's Jacobian
storedjacobian(::ForwardJacobian, _) = nothing
storedjacobian(::AbstractJacobianStrategy, J) = J

const StaticNCCPatchResidual{C, W} = NCCPatchResidual{C, W, <:StaticMatrix}
const DynamicNCCPatchResidual{C, W} = NCCPatchResidual{C, W, <:Matrix}

ndeps(::NCCPatchResidual) = static(1)
nres(::NCCPatchResidual{C, W, <:StaticMatrix{2, N}}) where {C, W, N} = static(N)
nres(res::DynamicNCCPatchResidual) = length(res.source)
varindices(res::NCCPatchResidual) = SVector(res.varind)
getvars(res::NCCPatchResidual{C, W}, vars::AbstractVector) where {C, W} = (vars[res.varind]::W,)
robustkernel(res::NCCPatchResidual) = res.kernel
Base.eltype(::NCCPatchResidual) = Float64

# The normalized target samples at a warp (of any element type, duals included)
normalizedtarget(res::StaticNCCPatchResidual, warp) = mean0norm1!!(sampleat(res.target, transform(warp, res.points)))

# The residual
computeresidual(res::StaticNCCPatchResidual, warp) = normalizedtarget(res, warp) - res.source
function computeresidual(res::DynamicNCCPatchResidual, warp)
    # Float64: in the residual's own buffer; any other element type (duals) allocates
    T = eltype(warp.mat)
    r = T === Float64 ? res.buffers.res : Vector{T}(undef, length(res.source))
    r = mean0norm1!!(sampleat!(r, res.target, warp, res.points))
    r .-= res.source
    return r
end

# The residual and its Jacobian: forward by duals of the warp's update vector, inverse stored, ESM their mean
computeresjac(::StaticInt, res::StaticNCCPatchResidual{ForwardJacobian}, warp) = forwardresjac(res, warp)
computeresjac(::StaticInt, res::StaticNCCPatchResidual{InverseJacobian}, warp) = computeresidual(res, warp), res.jinverse
function computeresjac(::StaticInt, res::StaticNCCPatchResidual{ESMJacobian}, warp)
    r, J = forwardresjac(res, warp)
    return r, (J + res.jinverse) * 0.5
end
forwardresjac(res::StaticNCCPatchResidual, warp) = forwardresjac(normalizedtarget(res, update(warp, warpseeds(Float64, nvars(warp)))), res.source)
@generated function forwardresjac(t::SVector{N, ForwardDiff.Dual{NCCTag, T, K}}, source::SVector{N}) where {N, T, K}
    r = Expr(:tuple, [:(ForwardDiff.value(t[$i]) - source[$i]) for i in 1:N]...)
    J = Expr(:tuple, [:(ForwardDiff.partials(t[$i], $j)) for i in 1:N, j in 1:K]...)
    return :(SVector{$N, $T}($r), SMatrix{$N, $K, $T, $(N * K)}($J))
end

computeresjac(::StaticInt, res::DynamicNCCPatchResidual{ForwardJacobian}, warp) = forwardresjac!(res, warp)
computeresjac(::StaticInt, res::DynamicNCCPatchResidual{InverseJacobian}, warp) = computeresidual(res, warp), res.jinverse
function computeresjac(::StaticInt, res::DynamicNCCPatchResidual{ESMJacobian}, warp)
    r, J = forwardresjac!(res, warp)
    @inbounds @simd for i in eachindex(J)
        J[i] = (J[i] + res.jinverse[i]) * 0.5
    end
    return r, J
end
function forwardresjac!(res::DynamicNCCPatchResidual, warp)
    t = mean0norm1!!(sampleat!(res.buffers.duals, res.target, update(warp, warpseeds(Float64, nvars(warp))), res.points))
    r, J = res.buffers.res, res.buffers.jac
    @inbounds for i in eachindex(t)
        r[i] = ForwardDiff.value(t[i]) - res.source[i]
        for j in axes(J, 2)
            J[i, j] = ForwardDiff.partials(t[i], j)
        end
    end
    return r, J
end
