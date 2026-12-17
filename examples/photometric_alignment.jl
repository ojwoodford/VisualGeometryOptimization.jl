# Photometric alignment of a planar region between two images: the homography that maps a four-cornered region of a
# source image onto the same surface in a target image, optimized so that the two regions' pixels match.
#
#   alignregion(source, target, sourcecorners, targetcorners; ...) aligns one region and draws the target region's
#       boundary as each pyramid level is optimized.
#   align_graffiti2(; ...) picks two images of one graffiti2 scene at random, lets you click the four corners of a region
#       in each, aligns them and compares the result with the dataset's ground truth homography.
#
# Run it in a REPL or VS Code. The corners are clicked in GR's own window, which opens for it:
#   julia> include("examples/photometric_alignment.jl")
#   julia> align_graffiti2()                                 # NCC, 6 × 6 blocks, no robustifier
#   julia> align_graffiti2(cost = :ssd, kernel = GemanMcclureKernel(0.5), features = :edgelets)
# The script activates the examples' environment (examples/Project.toml, which develops this package from its folder)
# and instantiates it, so it runs from any REPL, VS Code's included.
using Pkg
Pkg.activate(@__DIR__)
Pkg.instantiate()

using VisualGeometryOptimization, VisualGeometryDatasets, NLLSModel, SecondOrderOptimization
using StaticArrays, Static, Random, LinearAlgebra, FileIO, ImageCore, Plots
using ForwardDiff: ForwardDiff
using OptimizationVariableInterface: nvars, update
import GR
import NLLSModel: ndeps, nres, varindices, vartypes, computeresidual, computeresjac, robustkernel

######## The SSD cost ########

# VGO's photometric residual is NCC (NCCPatchResidual). The SSD residual is the target's samples at the warped points
# minus the source's samples there, unnormalized; its Jacobian, with respect to the warp's update, is by ForwardDiff.
struct SSDPatchResidual{W, N, M, I, K} <: NLLSModel.AbstractResidual
    points::SMatrix{2, N, Float64, M} # Source points (x, y)
    source::SVector{N, Float64}       # Source samples
    target::I                         # Target image
    kernel::K                         # Robust kernel
end
SSDPatchResidual(source::Image, points::StaticMatrix{2, N}, target::Image; warp = HomographyWarp(), kernel = NoRobust()) where N =
    SSDPatchResidual{typeof(warp), N, 2N, typeof(target), typeof(kernel)}(SMatrix{2, N, Float64}(points), samplepatch(source, points), target, kernel)
samplepatch(image::Image, X::StaticMatrix{2, N}) where N = SVector(ntuple(i -> sample(image, X[:, i]), Val(N)))

ndeps(::SSDPatchResidual) = static(1)
nres(::SSDPatchResidual{W, N}) where {W, N} = static(N)
varindices(::SSDPatchResidual) = SVector(1)
vartypes(::Type{<:SSDPatchResidual{W}}) where W = Tuple{W}
robustkernel(res::SSDPatchResidual) = res.kernel
Base.eltype(::SSDPatchResidual) = Float64
computeresidual(res::SSDPatchResidual, warp) = samplepatch(res.target, transform(warp, res.points)) - res.source
computeresjac(::StaticInt, res::SSDPatchResidual, warp) =
    computeresidual(res, warp), ForwardDiff.jacobian(δ -> computeresidual(res, update(warp, δ)), zeros(SVector{dynamic(nvars(warp)), Float64}))

######## The patches in a region ########

# Whether the point (x, y) is inside the polygon whose vertices are the columns of C (crossing number)
function inpolygon(x, y, C::AbstractMatrix)
    inside = false
    n = size(C, 2)
    for i in 1:n
        x1, y1 = C[1, i], C[2, i]
        x2, y2 = C[1, mod1(i + 1, n)], C[2, mod1(i + 1, n)]
        ((y1 > y) != (y2 > y)) && x < x1 + (y - y1) * (x2 - x1) / (y2 - y1) && (inside = !inside)
    end
    return inside
end

# Patches are extracted from one level of the source's pyramid, in that level's pixel coordinates, as MATLAB's
# extract_dense, extract_sparse and extract_max (image-align/features), given the region's corners there

# Dense blocks (extract_dense): the pixels at least blocklen / 2 from the image's border whose centre is inside the region,
# on the one of the blocklen² phases of the pixel grid that has the most of them, each the centre of a blocklen ×
# blocklen block of points between the pixels
denseblocks(size::Tuple, C::AbstractMatrix, blocklen::Integer) = denseblocks(size, C, Val(blocklen))
function denseblocks((h, w)::Tuple, C::AbstractMatrix, ::Val{L}) where L
    centres = [(x, y) for x in L ÷ 2:w-L ÷ 2, y in L ÷ 2:h-L ÷ 2 if inpolygon(x, y, C)]
    isempty(centres) && return SMatrix{2, L * L, Float64, 2 * L * L}[]
    phase((x, y)) = mod(x, L) + L * mod(y, L)
    counts = zeros(Int, L * L)
    foreach(c -> counts[phase(c) + 1] += 1, centres)
    best = argmax(counts) - 1
    offsets = (1:L) .- (L + 1) / 2
    return [SMatrix{2, L * L, Float64, 2 * L * L}(ntuple(Val(2 * L * L)) do k
                j = (k - 1) >> 1 # Point index, 0-based: y fastest
                return isodd(k) ? x + offsets[j ÷ L + 1] : y + offsets[j % L + 1]
            end) for (x, y) in centres if phase((x, y)) == best]
end

# Edgelets (extract_sparse): those in the region whose patch is inside the image, the n strongest and most spread out
function edgeletblocks(image::AbstractMatrix, C::AbstractMatrix, n::Integer)
    mask = [inpolygon(x, y, C) for y in axes(image, 1), x in axes(image, 2)]
    X, dir, gradmag = extract_edgelets(image; mingradmag = 1, mask) # Intensities 0 to 255
    patches = [edgelet_patch(X[:, i], dir[:, i]) for i in axes(X, 2)]
    keep = findall(P -> all(1 .< P .< SVector(size(image, 2), size(image, 1))), patches)
    return patches[keep[compute_order(X[:, keep], log1p.(gradmag[keep]), n)]]
end

# The patches of a level for the `features` setting: dense blocks; or, for :edgelets, as MATLAB's extract_max (the
# video tracker's sparse NCC), the dense blocks if they have no more than 16 n points, otherwise n edgelets
function levelpatches(image::AbstractMatrix, C::AbstractMatrix, features::Symbol, blocklen::Integer, n::Integer)
    blocks = denseblocks(size(image), C, blocklen)
    features === :blocks || length(blocks) * blocklen^2 <= 16n || return edgeletblocks(image, C, n)
    return blocks
end

######## Alignment ########

# The region's boundary, closed, as x and y vectors for plotting
boundary(C::AbstractMatrix) = C[1, [1:end; 1]], C[2, [1:end; 1]]
mapcorners(H, C::AbstractMatrix) = reduce(hcat, (transform(H, SVector(C[1, i], C[2, i])) for i in axes(C, 2)))
# The image, with its axes fixed to its pixels, so that lines drawn on it never rescale it
grayplot(image; kwargs...) = plot(Gray.(clamp.(image ./ 255, 0, 1)); legend = false, framestyle = :none,
                                  xlims = (0.5, size(image, 2) + 0.5), ylims = (0.5, size(image, 1) + 0.5), kwargs...)

# The warp optimized at each pyramid level, finest first, as the LSNCC paper's video tracker (run_sequence.m)
const LEVELWARPS = (HomographyWarp, HomographyWarp, AffineWarp, ShiftRotateScaleWarp, TranslationWarp)
# The optimizer options of each level, by default: the dogleg with MATLAB's directAlign stopping parameters [100 1e-4 1e-6 3]
const TRACKEROPTIONS = OptimizationOptions(; iterator = :dogleg, maxiters = 100, reldcost = 1e-4, dstep = 1e-6, maxstall = 3)

"""
    result = alignregion(source, target, sourcecorners, targetcorners; cost = :ncc, kernel = NoRobust(),
                         features = :blocks, blocksize = 6, nedgelets = 300, jacobian = ESMJacobian(),
                         options = TRACKEROPTIONS, display = true)

Optimize the homography from the `source` image to the `target` image (gray matrices, intensities 0 to 255) so that
the region of the target bounded by the four `targetcorners` (a `2 × 4` matrix of points `(x, y)`, x the column,
1-based) matches the region of the source bounded by `sourcecorners`. The start is the homography that maps the source
corners to the target corners.

The optimization is coarse to fine, as the per-frame alignment of the video tracker of the LSNCC paper (MATLAB's
`run_sequence` and `directAlignHierarchical`): on a pyramid of up to 5 levels, each half the size of the one below
(VGO's `ImagePyramid`), it optimizes a translation on the coarsest level, then a similarity, an affine warp, and a
homography on the two finest, each level starting from the warp of the one above. Each level's patches are extracted
from that level of the source, in the region, and the patches with a point outside that level's image dropped; the
coarse levels with no patches are skipped. Each level is optimized by SecondOrderOptimization with `options` (an
`OptimizationOptions`); the default is the dogleg with MATLAB's stopping parameters `[100 1e-4 1e-6 3]` (as VGO's
`PatchAlignment`). Samples outside an image are 128, as the tracker's.

- `cost`: `:ncc` (normalized cross-correlation, VGO's `NCCPatchResidual` with the given `jacobian`, invariant to an
  affine change of intensity in each patch) or `:ssd` (the sum of squared differences of intensities; forward
  Jacobian).
- `kernel`: the robustifier applied to each patch's squared residual norm, an NLLSModel kernel such as
  `NoRobust()`, `HuberKernel(c)`, `GemanMcclureKernel(c)` or `GemanMcclure2oKernel(c)`. For NCC a patch's squared norm
  is between 0 and 4; for SSD it is in squared intensity units summed over the patch's points.
- `features`: `:blocks`, the `blocksize × blocksize` blocks of points centred on the region's pixels (MATLAB's
  `extract_dense`); or `:edgelets`, as the tracker's sparse NCC (`extract_max`): on a level where the blocks have more
  than `16 nedgelets` points, `nedgelets` edgelet patches (16 points across an edge, the strongest, spread out),
  otherwise the blocks.

With `display = true`, at the start of each level, the source and the target at that level's resolution are shown in
GR's window: the source with its region and the level's patches' points, the target with the start's region (dashed)
and the current one, whose corners are moved to the level's result when its optimization ends; and the two regions
resampled on one grid and overlaid, the source green and the target (at the current warp) magenta, each with its gain
and bias normalized (zero mean, unit standard deviation), updated with the corners. Where the regions match, the
overlay is gray.

NCC levels are optimized by VGO's `PatchAlignment` and `align!`, whose solve is precompiled for each level's warp type
(with 6 × 6 blocks or edgelets, the ESM or forward Jacobian and no kernel), so a first run compiles little. SSD, other
kernels and other block sizes are compiled on first use.

Returns a named tuple: `warp`, the optimized `HomographyWarp` (scaled so that `warp.mat[3, 3] == 1`); `start`, the
start; `levels`, for each level optimized, coarsest first, a named tuple of its `level`, `warptype`, `npatches`,
`iterations`, `startcost` and `cost`; `warps`, the start and the warp after each level, in order; and `figure`, the plot
of the finest level (`nothing` without `display`).
"""
function alignregion(source::AbstractMatrix, target::AbstractMatrix, sourcecorners::AbstractMatrix, targetcorners::AbstractMatrix;
                     cost::Symbol = :ncc, kernel = NoRobust(), features::Symbol = :blocks, blocksize::Integer = 6,
                     nedgelets::Integer = 300, jacobian = ESMJacobian(),
                     options::OptimizationOptions = TRACKEROPTIONS, display::Bool = true)
    size(sourcecorners) == size(targetcorners) == (2, 4) || throw(DimensionMismatch("the corners must be 2 × 4 matrices"))
    cost in (:ncc, :ssd) || throw(ArgumentError("cost must be :ncc or :ssd"))
    features in (:blocks, :edgelets) || throw(ArgumentError("features must be :blocks or :edgelets"))
    Cs = Matrix{Float64}(sourcecorners)
    Ct = Matrix{Float64}(targetcorners)

    # The pyramids, in the base level's pixel coordinates; each level's patches, extracted in its pixel coordinates and
    # converted to the base's
    spyr = ImagePyramid(Image(source, 0.0, 0.0, 1.0; fill = 128))
    tpyr = ImagePyramid(Image(target, 0.0, 0.0, 1.0; fill = 128))
    spyramid, tpyramid = spyr.level, tpyr.level
    nlevels = min(length(spyramid), length(LEVELWARPS))
    patches = map(1:nlevels) do l
        scale = spyramid[l].imscale
        Cl = reduce(hcat, (image2pixel(scale, SVector(Cs[1, i], Cs[2, i])) for i in 1:4))
        image = baseimage(spyramid[l])
        P = levelpatches(image, Cl, features, blocksize, nedgelets)
        P = filter(Q -> all(1 .<= Q .<= SVector(size(image, 2), size(image, 1))), P)
        return [pixel2image(scale, Q) for Q in P]
    end
    isempty(patches[1]) && throw(ArgumentError("no patches in the source region"))
    start = HomographyWarp(fourpointhomography(Cs, Ct))

    # The figure of a level, drawn when its optimization starts: the source and the target at that level's resolution, in
    # its pixel coordinates; on the source, the region and the level's patches' points; on the target, the start's region
    # (dashed) and the current one, whose corners `draw` moves
    fig = Ref{Any}(nothing)
    topixels(l, X) = X .* spyramid[l].imscale.scale .+ spyramid[l].imscale.offset # As image2pixel, for each column
    # The overlay: the source's region resampled on a grid of about its size at the level, by the homography from the unit
    # square to the region's corners, and the target at the same points mapped by the current warp; the source green,
    # the target magenta, each with its gain and bias normalized, so that the regions match where the overlay is gray
    grid = Ref{Matrix{SVector{2, Float64}}}()
    sourcegrid = Ref{Matrix{Float64}}()
    function regiongrid(l)
        C = topixels(l, Cs)
        side(i, j) = norm(C[:, i] - C[:, j])
        w = max(2, round(Int, (side(1, 2) + side(4, 3)) / 2))
        h = max(2, round(Int, (side(1, 4) + side(2, 3)) / 2))
        S = HomographyWarp(fourpointhomography([0.0 1 1 0; 0 0 1 1], Cs))
        return [transform(S, SVector((j - 0.5) / w, (i - 0.5) / h)) for i in 1:h, j in 1:w]
    end
    # Gain and bias normalized: zero mean and unit standard deviation, shown with ±2 standard deviations as 0 to 1
    function stretch(A)
        m = sum(A) / length(A)
        sd = sqrt(sum(abs2, A .- m) / length(A))
        return clamp.(0.5 .+ (A .- m) ./ (4 * max(sd, eps())), 0, 1)
    end
    function overlay(l, warp)
        t = stretch([sample(tpyramid[l], transform(warp, x)) for x in grid[]])
        return RGB.(t, sourcegrid[], t)
    end
    function figure(l, warp)
        ps = grayplot(baseimage(spyramid[l]); title = "Source, level $l: $(length(patches[l])) patches")
        X = topixels(l, reduce(hcat, patches[l]))
        scatter!(ps, X[1, :], X[2, :]; markersize = 1, markerstrokewidth = 0, color = :yellow)
        plot!(ps, boundary(topixels(l, Cs))...; color = :cyan, linewidth = 2)
        pt = grayplot(baseimage(tpyramid[l]); title = "Target, level $l: $(nameof(LEVELWARPS[l]))")
        plot!(pt, boundary(topixels(l, Ct))...; color = :red, linestyle = :dash, linewidth = 1.5)
        plot!(pt, boundary(topixels(l, mapcorners(warp, Cs)))...; color = :lime, linewidth = 2)
        grid[] = regiongrid(l)
        sourcegrid[] = stretch([sample(spyramid[l], x) for x in grid[]])
        po = plot(overlay(l, warp); title = "Regions: source green, target magenta", legend = false, framestyle = :none)
        fig[] = plot(ps, pt, po; layout = (1, 3), size = (2000, 560))
        showwindow(fig[])
        return
    end
    function draw(l, warp) # Moves the four corners of the current region
        x, y = boundary(topixels(l, mapcorners(warp, Cs)))
        fig[][2][3][:x] = x
        fig[][2][3][:y] = y
        fig[][3][1][:z] = Plots.Surface(overlay(l, warp))
        showwindow(fig[])
        return
    end
    display && GR.emergencyclosegks() # Draw in GR's own window: an editor's plot pane takes seconds a frame (VS Code's SVG)

    # Optimize each level, coarsest first, from the warp of the level above. The drawing is called through inference
    # barriers, so that Plots is compiled only when it draws: inferring it with this function took about 18 s
    warps = [start]
    levels = []
    for l in nlevels:-1:1
        isempty(patches[l]) && continue
        W = LEVELWARPS[l]
        display && Base.inferencebarrier(figure)(l, warps[end])
        r = alignlevel(W(warps[end].mat), spyr, tpyr, l, patches[l], cost, kernel, jacobian, options)
        push!(warps, HomographyWarp(r.warp.mat))
        display && Base.inferencebarrier(draw)(l, warps[end])
        push!(levels, (; level = l, warptype = W, npatches = length(patches[l]), r.iterations, r.startcost, r.cost))
    end
    H = warps[end].mat
    return (; warp = HomographyWarp(H / H[3, 3]), start, levels, warps, figure = fig[])
end

# Optimize a warp on one level: NCC by VGO's PatchAlignment (precompiled), SSD by a model of the residuals above. A
# function barrier: the residuals' type depends on the level's warp and patches. The SSD solve is called through an
# inference barrier, so that it is compiled only when used: inferred with the NCC one, it took about 18 s of the first run
function alignlevel(warp::W, source::ImagePyramid, target::ImagePyramid, level::Int, patches::Vector, cost::Symbol, kernel, jacobian, options) where W
    cost === :ssd && return Base.inferencebarrier(alignssd)(warp, source.level[level], target.level[level], patches, kernel, options)
    warp, r = align!(PatchAlignment(source.level[level], patches; level, warp, kernel, jacobian, options), target, warp)
    return (; warp, iterations = r.niterations, r.startcost, cost = r.bestcost)
end
function alignssd(warp::W, source::Image, target::Image, patches::Vector, kernel, options) where W
    residuals = [SSDPatchResidual(source, P, target; warp, kernel) for P in patches]
    model = Model(W, eltype(residuals))
    addvariable!(model, warp)
    foreach(r -> addcost!(model, r), residuals)
    result = optimize!(model, options; numthreads = static(1))
    return (; warp = model.variables[1], iterations = result.niterations, startcost = result.startcost, cost = result.bestcost)
end

######## The graffiti2 example ########

# Gray images on a 0 to 255 scale, as MATLAB's rgb2gray
grayimage(file) = [0.299 * 255 * Float64(red(p)) + 0.587 * 255 * Float64(green(p)) + 0.114 * 255 * Float64(blue(p)) for p in load(file)]

"""
    corners = pickcorners(image, title)

Show `image` in GR's own window (not an editor's plot pane, such as VS Code's, which cannot report clicks) and return
the four points clicked on it, as a `2 × 4` matrix of `(x, y)`. Click the corners in order around the region
(clockwise or anticlockwise).
"""
function pickcorners(image::AbstractMatrix, title::AbstractString)
    gr()
    p = grayplot(image; title = "$title: click the 4 corners", size = (1000, 780))
    # Plots sets GR's workstation window to the unit square shrunk to the plot's aspect ratio, (0, 1) × (0, h / w) here,
    # while the locator gives the click as a fraction of the window's width and height
    w, h = p[:size]
    sx, sy = w > h ? (1.0, h / w) : (w / h, 1.0)
    p = plot!(p, Float64[], Float64[]; color = :lime, linewidth = 2, markershape = :circle, markersize = 4) # The corners
    C = zeros(2, 0)
    GR.emergencyclosegks() # Whatever output GR had open (a file for a plot pane), so that the window opens
    showwindow(p) # Leaves GR's transformation that of the image's axes, which converts a click to (x, y)
    for k in 1:4
        u, v = waitforclick()
        x, y = GR.ndctowc(u * sx, v * sy)
        C = hcat(C, [x, y])
        i = k == 4 ? [1:4; 1] : (1:k)
        p[1][2][:x] = C[1, i]
        p[1][2][:y] = C[2, i]
        showwindow(p)
    end
    sleep(0.5)
    GR.emergencyclosegks() # Close the window, so that later plots go to the usual display (an editor's plot pane)
    return C
end

# Draw a plot in GR's interactive window (gksqt), whatever display an editor has pushed. In an editor (VS Code) GR does
# not set GKS_QT, the command that starts gksqt with the path to its Qt libraries, so it is set here, as GR.init does
function showwindow(p)
    qt = get(ENV, "GKS_QT") do
        libpath, gksqt = GR.GRPreferences.libpath[], GR.GRPreferences.gksqt[]
        Sys.iswindows() ? "set PATH=$libpath & \"$gksqt\"" :
                          "env $(Sys.isapple() ? "DYLD_FALLBACK_LIBRARY_PATH" : "LD_LIBRARY_PATH")=$libpath $gksqt"
    end
    withenv(() -> gui(p), "GKSwstype" => "gksqt", "GKS_QT" => qt)
    return
end

# Wait for a mouse button to be pressed and released in GR's window, and return where it was pressed (normalized device
# coordinates)
function waitforclick()
    while true
        x, y, buttons = GR.samplelocator()
        if buttons != 0
            while GR.samplelocator()[3] != 0
                sleep(0.01)
            end
            return x, y
        end
        sleep(0.01)
    end
end

"""
    result = align_graffiti2(; scene = nothing, images = nothing, sourcecorners = nothing, targetcorners = nothing,
                             seed = nothing, cost = :ncc, kernel = NoRobust(), features = :blocks, blocksize = 6,
                             nedgelets = 300, jacobian = ESMJacobian(), options = TRACKEROPTIONS, display = true)

Align a region between two images of one scene of VisualGeometryDatasets' graffiti2 dataset (downloaded on first use),
with [`alignregion`](@ref), whose keywords these are. The scene (1 to 7) and the pair of images (source first, two of
1 to 4) are chosen at random, from `seed` if given, unless `scene` and `images` say. You click the four corners of a
region in the source image, then the same corners, in the same order, in the target image, unless `sourcecorners` or
`targetcorners` (`2 × 4` matrices of `(x, y)`) are given.

The dataset's homography between the two images is the ground truth: the corner error reported, and returned as
`error`, is the largest distance between a source corner mapped by the result and by the ground truth (`starterror`
for the start). A converged alignment is usually within a pixel.
"""
function align_graffiti2(; scene::Union{Nothing, Integer} = nothing, images = nothing, sourcecorners = nothing, targetcorners = nothing,
                         seed::Union{Nothing, Integer} = nothing, cost::Symbol = :ncc, kernel = NoRobust(), features::Symbol = :blocks,
                         blocksize::Integer = 6, nedgelets::Integer = 300, jacobian = ESMJacobian(),
                         options::OptimizationOptions = TRACKEROPTIONS, display::Bool = true)
    rng = isnothing(seed) ? Random.default_rng() : Xoshiro(seed)
    scenes = loadimagealignimages("graffiti2")
    sc = something(scene, rand(rng, eachindex(scenes)))
    s, t = something(images, randperm(rng, length(scenes[sc].images))[1:2])
    println("graffiti2 scene $sc: source image $s, target image $t")
    source = grayimage(scenes[sc].images[s])
    target = grayimage(scenes[sc].images[t])
    Cs = isnothing(sourcecorners) ? pickcorners(source, "Source (scene $sc, image $s)") : sourcecorners
    Ct = isnothing(targetcorners) ? pickcorners(target, "Target (scene $sc, image $t)") : targetcorners

    r = alignregion(source, target, Cs, Ct; cost, kernel, features, blocksize, nedgelets, jacobian, options, display)

    # Compare with the ground truth
    G = HomographyWarp(SMatrix{3, 3, Float64}(scenes[sc].H[s, t]))
    cornererror(W) = maximum(i -> norm(transform(W, SVector(Cs[1, i], Cs[2, i])) - transform(G, SVector(Cs[1, i], Cs[2, i]))), 1:4)
    starterror, error = cornererror(r.start), cornererror(r.warp)
    for v in r.levels
        println("  level $(v.level), $(nameof(v.warptype)): $(v.npatches) patches, $(v.iterations) iterations, cost ",
                "$(round(v.startcost; sigdigits = 4)) -> $(round(v.cost; sigdigits = 4))")
    end
    println("Largest corner error from the ground truth: $(round(starterror; digits = 2)) -> $(round(error; digits = 2)) pixels")
    return (; r..., scene = sc, images = (s, t), sourcecorners = Cs, targetcorners = Ct, starterror, error)
end
