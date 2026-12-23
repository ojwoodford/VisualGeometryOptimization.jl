abstract type AbstractProjectiveWarp end

# Apply a projective warp to 2D points (columns of a matrix, or one point) or to homogeneous 3D points (columns), by
# static indexing of the 3 x 3 matrix
function transform(warp::AbstractProjectiveWarp, coords::StaticMatrix{2})
    M = warp.mat
    return (M[SOneTo(2), SOneTo(2)] * coords .+ M[SOneTo(2), 3]) ./ (M[3, SOneTo(2)]' * coords .+ M[3, 3])
end
function transform(warp::AbstractProjectiveWarp, coords::StaticMatrix{3})
    M = warp.mat
    return (M[SOneTo(2), SOneTo(3)] * coords) ./ (M[3, SOneTo(3)]' * coords)
end
function transform(warp::AbstractProjectiveWarp, point::StaticVector{2})
    M = warp.mat
    return (M[SOneTo(2), SOneTo(2)] * point + M[SOneTo(2), 3]) / (M[3, SOneTo(2)]' * point + M[3, 3])
end

# The distance between the transforms of points one unit apart, around a point x: the larger of the lengths of the
# transform's derivatives in x and in y (their lengths, not their elements, so that it doesn't depend on the warp's rotation)
function samplespacing(warp, x::StaticVector{2})
    J = ForwardDiff.jacobian(p -> transform(warp, p), x)
    return sqrt(max(sum(abs2, J[:, 1]), sum(abs2, J[:, 2])))
end

macro defineprojectivewarp(name, flags)
    ndims = 0
    if flags & 1 == 1
        d13 = :(updatevec[start+$ndims])
        ndims += 1
    else
        d13 = 0
    end
    if flags & 2 == 2
        d23 = :(updatevec[start+$ndims])
        ndims += 1
    else
        d23 = 0
    end
    if flags & 4 == 4
        d12 = :(-updatevec[start+$ndims])
        d21 = :(updatevec[start+$ndims])
        ndims += 1
    else
        d12 = 0
        d21 = 0
    end
    if flags & 8 == 8
        d11 = :(1+updatevec[start+$ndims])
        d22 = :(1+updatevec[start+$ndims])
        d33 = :(1-2*updatevec[start+$ndims])
        ndims += 1
    else
        d11 = 1
        d22 = 1
        d33 = 1
    end
    if flags & 16 == 16
        d11 = :($d11+updatevec[start+$ndims])
        d22 = :($d22-updatevec[start+$ndims])
        ndims += 1
    end
    if flags & 32 == 32
        d12 = :($d12+updatevec[start+$ndims])
        d21 = :($d21+updatevec[start+$ndims])
        ndims += 1
    end
    if flags & 64 == 64
        d31 = :(updatevec[start+$ndims])
        ndims += 1
    else
        d31 = 0
    end
    if flags & 128 == 128
        d32 = :(updatevec[start+$ndims])
        ndims += 1
    else
        d32 = 0
    end

    return esc(quote
        struct $name{T} <: AbstractProjectiveWarp
            mat::SMatrix{3, 3, T, 9}
        end
        $name() = $name(SMatrix{3, 3, Float64, 9}(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
        nvars(::$name) = static($ndims)
        castwarp(::$name, mat) = $name(mat) # Another matrix as a warp of the same type
        function update(var::$name, updatevec, start=1)
            # The update's matrix, given in column-major order: its (i, j) element is dij
            return $name(var.mat * SMatrix{3, 3, eltype(updatevec), 9}($d11, $d21, $d31,
                                                                       $d12, $d22, $d32,
                                                                       $d13, $d23, $d33))
        end
    end)
end
@defineprojectivewarp(TranslationWarp, 3)
@defineprojectivewarp(ShiftRotateScaleWarp, 15)
@defineprojectivewarp(AffineWarp, 63)
@defineprojectivewarp(HomographyWarp, 255)

# The inverse of HomographyWarp's update, to first order: the update vector of a matrix G near the identity, up to scale.
# The update's matrices are I + M with M traceless. The other warps' updates are the first elements of it, so the first N
# are the update of the warp with N parameters, without the part of G that the warp doesn't have
homographyupdate(G::StaticMatrix{3, 3}, ::StaticInt{N}) where N = homographyupdate(G)[SOneTo(N)]
function homographyupdate(G::StaticMatrix{3, 3})
    M = G - I * (tr(G) / 3)
    return SVector(M[1, 3], M[2, 3], (M[2, 1] - M[1, 2]) / 2, (M[1, 1] + M[2, 2]) / 2, (M[1, 1] - M[2, 2]) / 2,
                   (M[2, 1] + M[1, 2]) / 2, M[3, 1], M[3, 2])
end

"""
    H = fourpointhomography(X, Y)

The homography that maps four points to four others: `X` and `Y` are `2 × 4` matrices of points `(x, y)`, columns in
correspondence, and `H` (an `SMatrix{3, 3, Float64}`, scaled so that `H[3, 3] == 1`) maps each column of `X`, as `[x; y;
1]`, to the matching column of `Y`, up to scale. The points are normalized
(centred on their mean, scaled to a mean distance of √2 from it) before the linear solve, for conditioning. No three of
either set may be collinear.
"""
function fourpointhomography(X::AbstractMatrix{<:Real}, Y::AbstractMatrix{<:Real})
    size(X) == (2, 4) && size(Y) == (2, 4) || throw(DimensionMismatch("X and Y must be 2 × 4"))
    Xs = SMatrix{2, 4, Float64}(X)
    Ys = SMatrix{2, 4, Float64}(Y)
    Tx = normalizingtransform(Xs)
    Ty = normalizingtransform(Ys)
    x = Tx[SOneTo(2), SOneTo(2)] * Xs .+ Tx[SOneTo(2), 3]
    y = Ty[SOneTo(2), SOneTo(2)] * Ys .+ Ty[SOneTo(2), 3]
    # Each correspondence gives two equations in the eight unknowns of H (with H[3, 3] = 1), row-major h
    A = SMatrix{8, 8, Float64}(ntuple(Val(64)) do k
        r, c = (k - 1) % 8 + 1, (k - 1) ÷ 8 + 1
        i = (r + 1) ÷ 2
        xi, yi, ui, vi = x[1, i], x[2, i], y[1, i], y[2, i]
        row = isodd(r) ? (xi, yi, 1.0, 0.0, 0.0, 0.0, -ui * xi, -ui * yi) : (0.0, 0.0, 0.0, xi, yi, 1.0, -vi * xi, -vi * yi)
        return row[c]
    end)
    b = SVector{8, Float64}(ntuple(r -> isodd(r) ? y[1, (r + 1) ÷ 2] : y[2, (r + 1) ÷ 2], Val(8)))
    h = A \ b
    Hn = SMatrix{3, 3, Float64}(h[1], h[4], h[7], h[2], h[5], h[8], h[3], h[6], 1.0)
    H = inv(Ty) * Hn * Tx
    return H / H[3, 3]
end

# The similarity transform that centres points on their mean and scales them to a mean distance of √2 from it
function normalizingtransform(X::SMatrix{2, N, Float64}) where N
    m = sum(X; dims = 2)[:, 1] / N
    s = sqrt(2) * N / sum(i -> norm(X[:, i] - m), 1:N)
    return SMatrix{3, 3, Float64}(s, 0.0, 0.0, 0.0, s, 0.0, -s * m[1], -s * m[2], 1.0)
end
