# Photometric alignment of a planar region between two images: the homography that maps a four-cornered region of a
# source image onto the same surface in a target image, optimized so that the two regions' pixels match.
#
#   alignregion(source, target, sourcecorners, targetcorners; ...) aligns one region and draws the target region's
#       boundary after every iteration of the optimizer.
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
using OptimizationVariableInterface: update
import GR
import NLLSModel: ndeps, nres, varindices, vartypes, computeresidual, computeresjac, robustkernel

######## The SSD cost ########

# VGO's photometric residual is NCC (NCCPatchResidual). The SSD residual is the target's samples at the warped points
# minus the source's samples there, unnormalized; its Jacobian, with respect to the warp's update, is by ForwardDiff.
struct SSDPatchResidual{N, M, I, K} <: NLLSModel.AbstractResidual
    points::SMatrix{2, N, Float64, M} # Source points (x, y)
    source::SVector{N, Float64}       # Source samples
    target::I                         # Target image
    kernel::K                         # Robust kernel
end
SSDPatchResidual(source::Image, points::StaticMatrix{2, N}, target::Image; kernel = NoRobust()) where N =
    SSDPatchResidual(SMatrix{2, N, Float64}(points), samplepatch(source, points), target, kernel)
samplepatch(image::Image, X::StaticMatrix{2, N}) where N = SVector(ntuple(i -> sample(image, X[:, i]), Val(N)))

ndeps(::SSDPatchResidual) = static(1)
nres(::SSDPatchResidual{N}) where N = static(N)
varindices(::SSDPatchResidual) = SVector(1)
vartypes(::Type{<:SSDPatchResidual}) = Tuple{HomographyWarp{Float64}}
robustkernel(res::SSDPatchResidual) = res.kernel
Base.eltype(::SSDPatchResidual) = Float64
computeresidual(res::SSDPatchResidual, warp) = samplepatch(res.target, transform(warp, res.points)) - res.source
computeresjac(::StaticInt, res::SSDPatchResidual, warp) =
    computeresidual(res, warp), ForwardDiff.jacobian(δ -> computeresidual(res, update(warp, δ)), zeros(SVector{8, Float64}))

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
inpolygon(P::StaticMatrix{2}, C) = all(i -> inpolygon(P[1, i], P[2, i], C), axes(P, 2))

# The blocksize × blocksize blocks of the dense grid over the region's bounding box (see dense_patches) that lie wholly
# inside the region
function blockpatches(C::AbstractMatrix, blocksize::Integer)
    lo = floor.(Int, minimum(C; dims = 2))
    hi = ceil.(Int, maximum(C; dims = 2))
    # Shrink the box so that the block size divides the number of grid points on each side
    n = (hi .- lo .- 1) .÷ blocksize .* blocksize
    all(n .>= blocksize) || throw(ArgumentError("the region is too small for blocks of $blocksize × $blocksize points"))
    patches = dense_patches(SVector(lo[1], lo[2], lo[1] + n[1] + 1, lo[2] + n[2] + 1), static(blocksize))
    return filter(P -> inpolygon(P, C), patches)
end

# Up to nedgelets edgelet patches inside the region, strong and spread out
function edgeletpatches(source::AbstractMatrix, C::AbstractMatrix, nedgelets::Integer)
    mask = [inpolygon(x, y, C) for y in axes(source, 1), x in axes(source, 2)]
    X, dir, gradmag = extract_edgelets(source; mingradmag = 1, mask) # Intensities 0 to 255
    patches = [edgelet_patch(X[:, i], dir[:, i]) for i in axes(X, 2)]
    keep = findall(P -> inpolygon(P, C), patches)
    return patches[keep[compute_order(X[:, keep], gradmag[keep], nedgelets)]]
end

######## Alignment ########

# The region's boundary, closed, as x and y vectors for plotting
boundary(C::AbstractMatrix) = C[1, [1:end; 1]], C[2, [1:end; 1]]
mapcorners(H, C::AbstractMatrix) = reduce(hcat, (transform(H, SVector(C[1, i], C[2, i])) for i in axes(C, 2)))
# The image, with its axes fixed to its pixels, so that lines drawn on it never rescale it
grayplot(image; kwargs...) = plot(Gray.(clamp.(image ./ 255, 0, 1)); legend = false, framestyle = :none,
                                  xlims = (0.5, size(image, 2) + 0.5), ylims = (0.5, size(image, 1) + 0.5), kwargs...)

"""
    result = alignregion(source, target, sourcecorners, targetcorners; cost = :ncc, kernel = NoRobust(),
                         features = :blocks, blocksize = 6, nedgelets = 300, maxiters = 100, display = true,
                         pause = 0.0)

Optimize the homography from the `source` image to the `target` image (gray matrices, intensities 0 to 255) so that
the region of the target bounded by the four `targetcorners` (a `2 × 4` matrix of points `(x, y)`, x the column,
1-based) matches the region of the source bounded by `sourcecorners`. The start is the homography that maps the source
corners to the target corners.

- `cost`: `:ncc` (normalized cross-correlation, VGO's `NCCPatchResidual`, invariant to an affine change of intensity
  in each patch) or `:ssd` (the sum of squared differences of intensities).
- `kernel`: the robustifier applied to each patch's squared residual norm, an NLLSModel kernel such as
  `NoRobust()`, `HuberKernel(c)`, `GemanMcclureKernel(c)` or `GemanMcclure2oKernel(c)`. For NCC a patch's squared norm
  is between 0 and 4; for SSD it is in squared intensity units summed over the patch's points.
- `features`: `:blocks`, the `blocksize × blocksize` blocks of the dense grid of points inside the source region, each
  a patch; or `:edgelets`, up to `nedgelets` sparse edgelet patches (16 points across an edge) in the source region.

The optimizer is SecondOrderOptimization's dogleg, for at most `maxiters` iterations. With `display = true` the
source (with its region) and the target (with the start region dashed and the current one solid) are shown in GR's
window, and the target region redrawn after each iteration that does not raise the cost (`pause` seconds apart).

Returns a named tuple: `warp`, the optimized `HomographyWarp` (scaled so that `warp.mat[3, 3] == 1`); `start`, the
start; `costs`, the cost of each accepted iterate, starting with the start's; `warps`, the warp of each; `npatches`;
`result`, SecondOrderOptimization's result; and `figure`, the plot (`nothing` without `display`).
"""
function alignregion(source::AbstractMatrix, target::AbstractMatrix, sourcecorners::AbstractMatrix, targetcorners::AbstractMatrix;
                     cost::Symbol = :ncc, kernel = NoRobust(), features::Symbol = :blocks, blocksize::Integer = 6,
                     nedgelets::Integer = 300, maxiters::Integer = 100, display::Bool = true, pause::Real = 0.0)
    size(sourcecorners) == size(targetcorners) == (2, 4) || throw(DimensionMismatch("the corners must be 2 × 4 matrices"))
    cost in (:ncc, :ssd) || throw(ArgumentError("cost must be :ncc or :ssd"))
    features in (:blocks, :edgelets) || throw(ArgumentError("features must be :blocks or :edgelets"))
    Cs = Matrix{Float64}(sourcecorners)
    Ct = Matrix{Float64}(targetcorners)

    # The patches, in the source region
    patches = features === :blocks ? blockpatches(Cs, blocksize) : edgeletpatches(source, Cs, nedgelets)
    isempty(patches) && throw(ArgumentError("no patches in the source region"))

    # The warp is optimized in coordinates centred on the source region and scaled to its size, x' = T x, so that its
    # parameters have similar scales (in pixel coordinates the dogleg's steps are tiny): the variable is T H T⁻¹. Each
    # Image maps those coordinates back to pixels (x = s x' + c). Out of bounds samples are -100 (as MATLAB's experiments)
    c = vec(sum(Cs; dims = 2)) / 4
    sc = sqrt(sum(abs2, Cs .- c) / 4)
    T = SMatrix{3, 3, Float64}(1 / sc, 0, 0, 0, 1 / sc, 0, -c[1] / sc, -c[2] / sc, 1)
    toimage(W) = (H = inv(T) * W.mat * T; HomographyWarp(H / H[3, 3])) # The warp in pixel coordinates
    simage = Image(source, c[1], c[2], sc; fill = -100)
    timage = Image(target, c[1], c[2], sc; fill = -100)
    normalized = [(P .- SVector(c[1], c[2])) ./ sc for P in patches]
    residuals = cost === :ncc ? [NCCPatchResidual(simage, P, timage, 1; kernel) for P in normalized] :
                                [SSDPatchResidual(simage, P, timage; kernel) for P in normalized]

    # The model: one warp variable, from the homography that maps the source corners to the target corners
    start = HomographyWarp(fourpointhomography(Cs, Ct))
    model = Model(HomographyWarp{Float64}, eltype(residuals))
    addvariable!(model, HomographyWarp(T * start.mat * inv(T)))
    foreach(r -> addcost!(model, r), residuals)

    # The figure: the source, with its region and the patches' centres; the target, with the start's region and the
    # current one, which the callback moves
    fig = nothing
    if display
        ps = grayplot(source; title = "Source: $(length(patches)) $(features === :blocks ? "$blocksize × $blocksize blocks" : "edgelets")")
        centres = [sum(P[d, :]) / size(P, 2) for d in 1:2, P in patches]
        scatter!(ps, centres[1, :], centres[2, :]; markersize = 1.5, markerstrokewidth = 0, color = :yellow)
        plot!(ps, boundary(Cs)...; color = :cyan, linewidth = 2)
        pt = grayplot(target; title = "Target")
        plot!(pt, boundary(Ct)...; color = :red, linestyle = :dash, linewidth = 1.5)
        plot!(pt, boundary(Ct)...; color = :lime, linewidth = 2)
        fig = plot(ps, pt; layout = (1, 2), size = (1400, 560))
        GR.emergencyclosegks() # Draw in GR's own window: an editor's plot pane takes seconds a frame (VS Code's SVG)
    end
    function draw(warp) # Moves the four corners of the current region
        isnothing(fig) && return
        x, y = boundary(mapcorners(warp, Cs))
        fig[2][3][:x] = x
        fig[2][3][:y] = y
        showwindow(fig)
        pause > 0 && sleep(pause)
        return
    end
    draw(start)

    # Optimize, showing each accepted iterate: the callback sees the trial warp and its cost, which the optimizer
    # accepts if the cost is no higher than the best so far
    costs = Float64[]
    warps = [start]
    callback = function (c, trial, data, iteratedata)
        if c <= data.bestcost
            isempty(costs) && push!(costs, data.startcost)
            push!(costs, c)
            push!(warps, toimage(trial))
            draw(warps[end])
        end
        return c, 0
    end
    options = OptimizationOptions(; iterator = :dogleg, maxiters)
    result = optimize!(model, options; callback, numthreads = static(1))
    isempty(costs) && push!(costs, result.startcost)
    warp = toimage(model.variables[1])
    return (; warp, start, costs, warps, npatches = length(patches), result, figure = fig)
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
                             nedgelets = 300, maxiters = 100, display = true, pause = 0.0)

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
                         blocksize::Integer = 6, nedgelets::Integer = 300, maxiters::Integer = 100, display::Bool = true,
                         pause::Real = 0.0)
    rng = isnothing(seed) ? Random.default_rng() : Xoshiro(seed)
    scenes = loadimagealignimages("graffiti2")
    sc = something(scene, rand(rng, eachindex(scenes)))
    s, t = something(images, randperm(rng, length(scenes[sc].images))[1:2])
    println("graffiti2 scene $sc: source image $s, target image $t")
    source = grayimage(scenes[sc].images[s])
    target = grayimage(scenes[sc].images[t])
    Cs = isnothing(sourcecorners) ? pickcorners(source, "Source (scene $sc, image $s)") : sourcecorners
    Ct = isnothing(targetcorners) ? pickcorners(target, "Target (scene $sc, image $t)") : targetcorners

    r = alignregion(source, target, Cs, Ct; cost, kernel, features, blocksize, nedgelets, maxiters, display, pause)

    # Compare with the ground truth
    G = HomographyWarp(SMatrix{3, 3, Float64}(scenes[sc].H[s, t]))
    cornererror(W) = maximum(i -> norm(transform(W, SVector(Cs[1, i], Cs[2, i])) - transform(G, SVector(Cs[1, i], Cs[2, i]))), 1:4)
    starterror, error = cornererror(r.start), cornererror(r.warp)
    println("$(r.npatches) patches, $(r.result.niterations) iterations: cost $(r.costs[1]) -> $(r.costs[end]); " *
            "largest corner error from the ground truth $(round(starterror; digits = 2)) -> $(round(error; digits = 2)) pixels")
    return (; r..., scene = sc, images = (s, t), sourcecorners = Cs, targetcorners = Ct, starterror, error)
end
