using StaticArrays, Images

# Image gradients, as MATLAB's `imgrad(I, 1)`: separable Gaussian (σ = 1, 5 taps) smoothing and derivative,
# normalized so that a ramp of slope 1 has gradient 1, with symmetric padding. Returns (Ix, Iy).
function gaussiangradients(im::AbstractMatrix{Float64})
    x = -2:2
    g = exp.(-0.5 .* x .* x)
    g = g ./ sum(g)
    gp = x .* g
    gp = gp ./ sum(abs.(gp) .* abs.(x))
    # imfilter correlates, so the derivative kernel is positive in the positive direction
    Ix = imfilter(im, kernelfactors((centered(g), centered(gp))), "symmetric")
    Iy = imfilter(im, kernelfactors((centered(gp), centered(g))), "symmetric")
    return Ix, Iy
end

# Bilinear interpolation of `A[y, x]`, for a point at least one pixel inside the border
@inline function bilinear(A::AbstractMatrix, x::Float64, y::Float64)
    x0 = floor(Int, x)
    y0 = floor(Int, y)
    fx = x - x0
    fy = y - y0
    @inbounds begin
        top = A[y0, x0] + fx * (A[y0, x0+1] - A[y0, x0])
        bot = A[y0+1, x0] + fx * (A[y0+1, x0+1] - A[y0+1, x0])
    end
    return top + fy * (bot - top)
end

# Greedy non-maximum suppression: visiting candidates in decreasing score, keep one unless a kept candidate
# lies within `radius` of it, on the pixel grid. This keeps the same points as MATLAB's iterated
# `imnonmaxsup(I, radius, 0)`, up to ties.
function suppressnonmaxima!(keep::AbstractVector{Int}, candidates::AbstractVector{CartesianIndex{2}}, score::AbstractMatrix, radius::Real)
    r = floor(Int, radius)
    offsets = [CartesianIndex(dy, dx) for dx in -r:r for dy in -r:r if dx * dx + dy * dy <= radius * radius]
    suppressed = falses(size(score))
    bounds = CartesianIndices(score)
    for k in sortperm(candidates; by=c -> score[c], rev=true)
        c = candidates[k]
        suppressed[c] && continue
        push!(keep, k)
        for o in offsets
            c2 = c + o
            if c2 in bounds
                suppressed[c2] = true
            end
        end
    end
    return keep
end

"""
    X, dir, gradmag = extract_edgelets(im; mingradmag=1/255, nonmaxradius=1.5, mask=trues(size(im)))

Find the edgelets in the image `im`: the points of locally maximal gradient magnitude along the gradient, to
sub-pixel accuracy, as MATLAB's `extract_edgelets` from the image-align repository does with its default
settings.

The gradients are Gaussian derivatives (σ = 1 pixel) of the gray-level image, in intensity units per pixel. A
pixel is an edgelet if its gradient magnitude exceeds `mingradmag`, is greater than the magnitude one pixel
down the gradient and at least the magnitude one pixel up it (interpolated bilinearly), and is not within
`nonmaxradius` pixels of a stronger edgelet; and if `mask` is true there and it is more than 6 pixels from the
image border. Its position is the peak of a parabola fitted to those three magnitudes, along the gradient.
(MATLAB requires both comparisons to be strict, so finds nothing on a step edge exactly midway between pixels.)

`mingradmag` defaults to MATLAB's threshold of 1 for images in [0, 255], for images in [0, 1]. `mask` is not
modified.

Returns, for `N` edgelets in no particular order:
- `X`: a `2 × N` matrix of positions `(x, y)`, where `x` is the column and `y` the row, 1-based, with the centre
  of pixel `im[r, c]` at `(c, r)`.
- `dir`: a `2 × N` matrix of unit gradient directions `(x, y)`, pointing towards increasing intensity.
- `gradmag`: a vector of the `N` gradient magnitudes.

To choose the best `n` of a set of edgelets, spread across the image or a region of it, use
[`compute_order`](@ref).
"""
function extract_edgelets(im::AbstractMatrix; mingradmag::Real=1/255, nonmaxradius::Real=1.5, mask::AbstractMatrix{Bool}=trues(size(im)))
    size(mask) == size(im) || throw(DimensionMismatch("mask must be the size of the image"))
    I = Float64.(Gray.(im))
    Ix, Iy = gaussiangradients(I)
    mag = hypot.(Ix, Iy)

    # Candidates: inside the border and the mask, above the threshold, and maximal along the gradient
    h, w = size(I)
    candidates = CartesianIndex{2}[]
    offsets = Float64[]
    for x in 7:w-6, y in 7:h-6
        c = mag[y, x]
        (mask[y, x] && c > mingradmag) || continue
        dx = Ix[y, x] / c
        dy = Iy[y, x] / c
        first = bilinear(mag, x + dx, y + dy)
        last = bilinear(mag, x - dx, y - dy)
        (c >= first && c > last) || continue # Of a tie along the gradient, keep the darker pixel, so an edge midway between pixels is found
        push!(candidates, CartesianIndex(y, x))
        push!(offsets, (-0.5 * (last - first)) / (2 * c - (first + last)))
    end

    # Non-maximum suppression over the candidates
    keep = suppressnonmaxima!(sizehint!(Int[], length(candidates)), candidates, mag, nonmaxradius)
    sort!(keep)

    # Output the edgelets
    N = length(keep)
    X = Matrix{Float64}(undef, 2, N)
    dir = Matrix{Float64}(undef, 2, N)
    gradmag = Vector{Float64}(undef, N)
    for (j, k) in enumerate(keep)
        c = candidates[k]
        y, x = Tuple(c)
        m = mag[c]
        dir[1, j] = Ix[c] / m
        dir[2, j] = Iy[c] / m
        X[1, j] = x + dir[1, j] * offsets[k]
        X[2, j] = y + dir[2, j] * offsets[k]
        gradmag[j] = m
    end
    return X, dir, gradmag
end

"""
    order = compute_order(X, W, n; radius=0)

Choose up to `n` of the points that are the columns of `X`, each with a weight in the vector `W`, so that the
chosen points are strong and spread out, as MATLAB's `compute_order` from the image-align repository does.

The first point chosen has the largest `|W|`. Each next point is the one that maximizes `W[i]^2` times its
squared distance to the nearest point already chosen. Choosing stops after `n` points, when that product is
zero for every point left, or when the next point would be closer than `radius` to a chosen one.

Returns the indices of the chosen points, in the order chosen (at most `n` of them).

The work is proportional to `n` times the number of points, so for many points (a whole image's edgelets), call
it on those in each region separately. MATLAB's experiments choose the 100 best edgelets of each region with
`compute_order(X[:, inregion], log1p.(gradmag[inregion]), 100)`.
"""
function compute_order(X::AbstractMatrix{<:Real}, W::AbstractVector{<:Real}, n::Integer; radius::Real=0)
    N = size(X, 2)
    length(W) == N || throw(DimensionMismatch("W must have one weight per column of X"))
    n = min(n, N)
    order = sizehint!(Int[], max(n, 0))
    n <= 0 && return order
    radius2 = radius * radius
    D = fill(Inf, N) # Squared distance from each point to the nearest chosen point
    i = findmax(abs, W)[2]
    while true
        push!(order, i)
        length(order) == n && break
        # Update the distances, and find the next point
        best = 0.0
        next = 0
        @inbounds for k in 1:N
            d = 0.0
            for r in axes(X, 1)
                e = X[r, k] - X[r, i]
                d += e * e
            end
            d = min(D[k], d)
            D[k] = d
            s = d * W[k] * W[k]
            if s > best
                best = s
                next = k
            end
        end
        (next == 0 || D[next] < radius2) && break
        i = next
    end
    return order
end
