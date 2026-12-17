# Sample layouts: the points, in a source image, at which a photometric residual samples it. A patch is a 2 x N matrix
# of points (x, y) (x the column, 1-based, pixel centres at integers, as `sample`), static for the small patches and
# a Matrix for a whole region.

"""
    EDGELET_OFFSETS

The 16 sample offsets of an edgelet patch (MATLAB's `edgelet_offsets` in `direct_options.m`), as a `2 × 16` `SMatrix`:
row 1 across the edge, row 2 along the gradient, before the rotation and scaling of [`edgelet_patch`](@ref).
"""
const EDGELET_OFFSETS = SMatrix{2, 16, Float64, 32}(0, 6, 0, 4, 0, 2.5, 0.5, 1.5, -0.5, 1.5, -1, 0.5, 0, 0.5, 1, 0.5,
                                                    1, -0.5, 0, -0.5, -1, -0.5, -0.5, -1.5, 0.5, -1.5, 0, -2.5, 0, -4, 0, -6)

# DSO's 8-pixel pattern, offsets from the integer-floored position (MATLAB's ncc_experiment.m, layout 6)
const DSO_OFFSETS = SMatrix{2, 8, Float64, 16}(0.5, 0.5, 0.5, -1.5, -0.5, -0.5, -1.5, 0.5, -0.5, 1.5, 0.5, 2.5, 1.5, 1.5, 2.5, 0.5)

# The sample positions along one side of a region: the pixel corners inside its pixels x1 to x2 - 1
function regionsamples(x1::Integer, x2::Integer)
    x2 - x1 >= 2 || throw(ArgumentError("a region must be at least 2 pixels wide"))
    return (x1 + 0.5):(x2 - 1.5)
end

"""
    dense_patches(region)
    dense_patches(region, blocklen::StaticInt)

The dense sample layout of a square or rectangular region `region = (x1, y1, x2, y2)` (integers; the top left and bottom
right corners, as VisualGeometryDatasets' image-align regions): the pixel corners inside the region's pixels, columns
`x1` to `x2 - 1` and rows `y1` to `y2 - 1`. That is the grid

    x = x1 + 0.5, x1 + 1.5, ..., x2 - 1.5,    y = y1 + 0.5, y1 + 1.5, ..., y2 - 1.5,

so a 49 × 49-pixel region (`x2 - x1 = 49`) holds a 48 × 48 grid. (MATLAB's experiments sample `x1 + 0.5 : x2` in their
own regions, which have `x2 - x1 = 48`: the same grid.)

With one argument, the whole grid is one patch, a `2 × N` `Matrix{Float64}` (for global NCC). With `blocklen = static(n)`,
the grid is split into blocks of `n × n` points (`n` must divide the number of points on each side), each a `2 × n²`
`SMatrix`, returned as a `Vector`. Points are ordered as in MATLAB's `ncc_experiment.m`: within a patch, `y` varies
fastest, then `x`; the blocks likewise, down the columns of blocks first.
"""
function dense_patches(region::AbstractVector{<:Integer})
    xs = regionsamples(region[1], region[3])
    ys = regionsamples(region[2], region[4])
    X = Matrix{Float64}(undef, 2, length(xs) * length(ys))
    i = 0
    for x in xs, y in ys
        i += 1
        X[1, i] = x
        X[2, i] = y
    end
    return X
end
function dense_patches(region::AbstractVector{<:Integer}, ::StaticInt{B}) where B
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
    edgelet_patch(position, direction; offsets = EDGELET_OFFSETS)

The edgelet sample layout (MATLAB's `ncc_experiment.m` and `extract_sparse.m`): the [`EDGELET_OFFSETS`](@ref) rotated so
that their second row lies along `direction` (an edgelet's gradient direction, as [`extract_edgelets`](@ref) returns),
scaled so that a unit offset is one pixel in `x` or `y`, whichever the direction is closer to (`direction ./
max(abs.(direction))`, as MATLAB), and added to `position`. Returns a `2 × 16` `SMatrix` of points `(x, y)`.

The offsets are symmetric under negation, so the patch's points do not depend on the direction's sign (their order does).
"""
function edgelet_patch(position::AbstractVector, direction::AbstractVector; offsets::StaticMatrix{2} = EDGELET_OFFSETS)
    rx, ry = direction[1], direction[2]
    s = inv(max(abs(rx), abs(ry)))
    R = SMatrix{2, 2}(-ry * s, rx * s, rx * s, ry * s) # Columns: across the edge, along the gradient
    return R * offsets .+ SVector(position[1], position[2])
end

"""
    dso_patch(position)

DSO's 8-pixel sample pattern at an edgelet `position` (MATLAB's `ncc_experiment.m`, layout 6): fixed offsets from the
integer-floored position, without rotation. Returns a `2 × 8` `SMatrix` of points `(x, y)`.
"""
dso_patch(position::AbstractVector) = DSO_OFFSETS .+ SVector(floor(position[1]), floor(position[2]))
