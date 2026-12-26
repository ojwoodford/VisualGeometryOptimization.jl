# Sample layouts: the points, in a source image, at which a photometric residual samples it. The points are (x, y)
# (x the column, 1-based, pixel centres at integers, as `sample`). A small patch is a static 2 x N matrix of them, and a
# whole region a Vector of SVectors.

# The 16 sample offsets of an edgelet patch: row 1 across the edge, row 2 along the gradient, before the rotation and scaling
# of edgeletpatch
const EDGELET_OFFSETS = SMatrix{2, 16, Float64, 32}(0, 6, 0, 4, 0, 2.5, 0.5, 1.5, -0.5, 1.5, -1, 0.5, 0, 0.5, 1, 0.5,
                                                    1, -0.5, 0, -0.5, -1, -0.5, -0.5, -1.5, 0.5, -1.5, 0, -2.5, 0, -4, 0, -6)

# DSO's 8-pixel pattern, offsets from the integer-floored position
const DSO_OFFSETS = SMatrix{2, 8, Float64, 16}(0.5, 0.5, 0.5, -1.5, -0.5, -0.5, -1.5, 0.5, -0.5, 1.5, 0.5, 2.5, 1.5, 1.5, 2.5, 0.5)

# A rectangular region, (x1, y1, x2, y2)
const Region = Union{AbstractVector{<:Integer}, NTuple{4, Integer}}

# The sample positions along one side of a region: the pixel corners inside its pixels x1 to x2 - 1
function regionsamples(x1::Integer, x2::Integer)
    x2 - x1 >= 2 || throw(ArgumentError("a region must be at least 2 pixels wide"))
    return (x1 + 0.5):(x2 - 1.5)
end

"""
    regionpoints(region)

The points at which to sample a rectangular region of an image, as a `Vector{SVector{2, Float64}}`: one patch, for global NCC.
[`regionblocks`](@ref) splits the same points into small patches.

`region = (x1, y1, x2, y2)` is a vector or tuple of integers: the top left and bottom right corners, as VisualGeometryDatasets'
image-align regions. The points are the pixel corners inside the region's pixels, columns `x1` to `x2 - 1` and rows `y1` to
`y2 - 1`. That is the grid

    x = x1 + 0.5, x1 + 1.5, ..., x2 - 1.5,    y = y1 + 0.5, y1 + 1.5, ..., y2 - 1.5,

so a 49 × 49-pixel region (`x2 - x1 = 49`) holds a 48 × 48 grid. `y` varies fastest, then `x`.
"""
function regionpoints(region::Region)
    xs = regionsamples(region[1], region[3])
    ys = regionsamples(region[2], region[4])
    return [SVector{2, Float64}(x, y) for x in xs for y in ys]
end

"""
    regionblocks(region, static(n))

The points of [`regionpoints`](@ref)`(region)`, split into blocks of `n × n`: a `Vector` of patches, each a `2 × n²`
`SMatrix`. `n` must divide the number of points on each side. Within a block `y` varies fastest, then `x`; the blocks are
ordered likewise, down the columns of blocks first.
"""
function regionblocks(region::Region, ::StaticInt{B}) where B
    xs = regionsamples(region[1], region[3])
    ys = regionsamples(region[2], region[4])
    (length(xs) % B == 0 && length(ys) % B == 0) || throw(ArgumentError("the block length $B does not divide the grid of $(length(xs)) × $(length(ys)) points"))
    patches = Vector{SMatrix{2, B * B, Float64, 2 * B * B}}(undef, (length(xs) ÷ B) * (length(ys) ÷ B))
    i = 0
    for bx in 0:B:length(xs)-1, by in 0:B:length(ys)-1
        i += 1
        patches[i] = SMatrix{2, B * B, Float64, 2 * B * B}(ntuple(Val(2 * B * B)) do k
            j = (k - 1) >> 1 # Point index, 0-based: y fastest
            return isodd(k) ? xs[bx + j ÷ B + 1] : ys[by + j % B + 1]
        end)
    end
    return patches
end

"""
    edgeletpatch(position, direction; offsets)

The edgelet sample layout: the `offsets` (a static matrix of 2 rows, the first across the edge and the second along the
gradient; by default 16 of them, up to 6 pixels from the edge) rotated so
that their second row lies along `direction` (an edgelet's gradient direction, as [`extractedgelets`](@ref) returns),
scaled so that a unit offset is one pixel in `x` or `y`, whichever the direction is closer to (`direction ./
max(abs.(direction))`), and added to `position`. `direction` must not be zero. Returns an `SMatrix` of points `(x, y)`,
`2 × 16` by default.

The default offsets are symmetric under negation, so the patch's points do not depend on the direction's sign (their order
does).
"""
function edgeletpatch(position::AbstractVector, direction::AbstractVector; offsets::StaticMatrix{2} = EDGELET_OFFSETS)
    rx, ry = direction[1], direction[2]
    m = max(abs(rx), abs(ry))
    0 < m < Inf || throw(ArgumentError("the direction must be finite and not zero"))
    s = inv(m)
    R = SMatrix{2, 2}(-ry * s, rx * s, rx * s, ry * s) # Columns: across the edge, along the gradient
    return R * offsets .+ SVector(position[1], position[2])
end

"""
    dsopatch(position)

DSO's 8-pixel sample pattern at an edgelet `position`: fixed offsets from the
integer-floored position, without rotation. Returns a `2 × 8` `SMatrix` of points `(x, y)`.
"""
dsopatch(position::AbstractVector) = DSO_OFFSETS .+ SVector(floor(position[1]), floor(position[2]))
