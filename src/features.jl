# Greedy non-maximum suppression: visiting candidates in decreasing score, keep one unless a kept candidate
# lies within `radius` of it, on the pixel grid.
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

# The gradients of an image in x (across the columns) and y (down the rows), per pixel, by the Bickley kernel: the central
# difference along one dimension and the filter [1 4 1] / 6 along the other. The edge pixels are repeated beyond the border
function imagegradients(im::Matrix{Float64})
    h, w = size(im)
    Ix, Iy = similar(im), similar(im)
    @inbounds for x in 1:w, y in 1:h
        l, r, u, d = max(x - 1, 1), min(x + 1, w), max(y - 1, 1), min(y + 1, h)
        Ix[y, x] = ((im[u, r] - im[u, l]) + 4 * (im[y, r] - im[y, l]) + (im[d, r] - im[d, l])) / 12
        Iy[y, x] = ((im[d, l] - im[u, l]) + 4 * (im[d, x] - im[u, x]) + (im[d, r] - im[u, r])) / 12
    end
    return Ix, Iy
end

"""
    X, dir, gradmag = extractedgelets(im; mingradmag=1/255, nonmaxradius=1.5, mask=trues(size(im)))

Find the edgelets in the image `im`: the points of locally maximal gradient magnitude along the gradient, to
sub-pixel accuracy.

`im` is a matrix of real numbers, gray levels or colors, converted as [`Image`](@ref) does (so a `UInt8` image is on a
0–255 scale). The gradients are by the Bickley kernel, of the gray-level image, in intensity units per pixel. A pixel is
an edgelet if its gradient magnitude exceeds `mingradmag`, is greater than the magnitude one pixel down the gradient and
at least the magnitude one pixel up it (interpolated bilinearly), and is not within `nonmaxradius` pixels of a stronger
edgelet; and if `mask` is true there and it is more than 6 pixels from the image border. Its position is the peak of a
parabola fitted to those three magnitudes, along the gradient.

`mingradmag` defaults to one gray level of 255, for images in [0, 1]; use 1 for images in [0, 255]. `mask` is not
modified.

Returns, for `N` edgelets in no particular order:
- `X`: a vector of `N` positions `(x, y)`, `SVector`s, where `x` is the column and `y` the row, 1-based, with the centre
  of pixel `im[r, c]` at `(c, r)`.
- `dir`: a vector of the `N` unit gradient directions `(x, y)`, `SVector`s, pointing towards increasing intensity.
- `gradmag`: a vector of the `N` gradient magnitudes.

The positions are in pixel coordinates: convert those from an image of any other scale, such as a level of a pyramid, with
[`pixel2image`](@ref) before sampling an [`Image`](@ref) there.

To choose the best `n` of a set of edgelets, spread across the image or a region of it, use
[`computeorder`](@ref).
"""
function extractedgelets(im::AbstractMatrix; mingradmag::Real=1/255, nonmaxradius::Real=1.5, mask::AbstractMatrix{Bool}=trues(size(im)))
    size(mask) == size(im) || throw(DimensionMismatch("mask must be the size of the image"))
    Ix, Iy = imagegradients(Matrix{Float64}(floatimage(im)))
    mag = hypot.(Ix, Iy)
    magitp = interpolate(mag, BSpline(Linear())) # Indexed (y, x)

    # Candidates: inside the border and the mask, above the threshold, and maximal along the gradient
    h, w = size(mag)
    candidates = CartesianIndex{2}[]
    offsets = Float64[]
    for x in 7:w-6, y in 7:h-6
        c = mag[y, x]
        (mask[y, x] && c > mingradmag) || continue
        dx = Ix[y, x] / c
        dy = Iy[y, x] / c
        first = magitp(y + dy, x + dx)
        last = magitp(y - dy, x - dx)
        (c >= first && c > last) || continue # Of a tie along the gradient, keep the darker pixel, so an edge midway between pixels is found
        push!(candidates, CartesianIndex(y, x))
        push!(offsets, (-0.5 * (last - first)) / (2 * c - (first + last)))
    end

    # Non-maximum suppression over the candidates
    keep = suppressnonmaxima!(sizehint!(Int[], length(candidates)), candidates, mag, nonmaxradius)
    sort!(keep)

    # Output the edgelets
    N = length(keep)
    X = Vector{SVector{2, Float64}}(undef, N)
    dir = Vector{SVector{2, Float64}}(undef, N)
    gradmag = Vector{Float64}(undef, N)
    for (j, k) in enumerate(keep)
        c = candidates[k]
        y, x = Tuple(c)
        m = mag[c]
        dir[j] = SVector(Ix[c] / m, Iy[c] / m)
        X[j] = SVector(x, y) + dir[j] * offsets[k]
        gradmag[j] = m
    end
    return X, dir, gradmag
end

"""
    order = computeorder(X, W, n; radius=0)

Choose up to `n` of the points `X` (a vector of `SVector`s), each with a weight in the vector `W`, so that the
chosen points are strong and spread out.

The first point chosen has the largest `|W|`. Each next point is the one that maximizes `W[i]^2` times its
squared distance to the nearest point already chosen. Choosing stops after `n` points, when that product is
zero for every point left, or when the next point would be closer than `radius` to a chosen one.

Returns the indices of the chosen points, in the order chosen (at most `n` of them).

The work is proportional to `n` times the number of points, so for many points (a whole image's edgelets), call
it on those in each region separately. For example, the 100 best edgelets of a region are
`computeorder(X[inregion], log1p.(gradmag[inregion]), 100)`.
"""
function computeorder(X::AbstractVector{<:StaticVector}, W::AbstractVector{<:Real}, n::Integer; radius::Real=0)
    N = length(X)
    length(W) == N || throw(DimensionMismatch("W must have one weight per point of X"))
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
            d = min(D[k], sum(abs2, X[k] - X[i]))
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
