# Joint photometric alignment of several images of a planar scene: the poses of all the images but one, the plane, and
# the focal length that the images share, optimized together so that the images match where the plane maps them onto each
# other.
#
#   alignplanarscene(images, focal; ...) aligns gray images taken with one focal length, given roughly.
#   planar_graffiti2(; ...) runs it on a graffiti2 scene chosen at random, and compares the homographies that the poses and
#       plane give with the dataset's ground truth.
#
# Run it in a REPL or VS Code:
#   julia> include("examples/planar_scene_alignment.jl")
#   julia> result = planar_graffiti2()
#   julia> planar_graffiti2(scene = 3, fixed = 2, planeimage = 4, kernel = HuberKernel(0.5))
# The script activates the examples' environment (examples/Project.toml, which develops this package from its folder)
# and instantiates it, so it runs from any REPL, VS Code's included.
#
# The model. Two of the images have a role, and may be the same one: the fixed image, whose camera frame is the world frame,
# and the plane image, which the plane is attached to. The variables are the camera, a SimpleCamera (one focal length f,
# for every image); a Pose3D for each image but the fixed one, which takes points from the world frame to that image's camera
# frame, X -> R * X + t; and the plane, a UnitQuaternion [n; w] (n' * X + w = 0) in the plane image's camera frame. Image
# coordinates are pixels from the image's centre, which is taken as the principal point, so K = diag(f, f, 1). With R and
# t the pose of an image relative to the plane image, the variables map the plane image to it by the homography
# K * (w * R - t * n') / K, so each patch of the plane image gives a normalized cross-correlation residual against each
# other image, of four variables: the camera, the two images' poses and the plane. The images don't determine the scene's
# scale, so a PlaneDistanceResidual fixes it: the plane's point seen at the plane image's central pixel is at distance 1
# from that image's camera centre. (That pixel's ray is the camera's z axis, whatever the focal length, so the residual
# doesn't depend on the camera variable.) Which image is fixed only chooses the world frame: it doesn't change the optimum.
using Pkg
Pkg.activate(@__DIR__)
Pkg.instantiate()

using VisualGeometryOptimization, VisualGeometryDatasets, NLLSModel, SecondOrderOptimization
using StaticArrays, Static, Random, LinearAlgebra, FileIO, ImageCore, Plots

######## The photometric residual of a camera, two poses and a plane ########

const Camera = SimpleCamera{Float64}
const Pose = Pose3D{Float64}
const Plane = UnitQuaternion{Float64}
const Variable = Union{Camera, Pose, Plane}

# The homography from a source image to a target image, given their poses, by way of a plane in the source camera's
# frame, in coordinates from the images' centres
function planehomography(camera::SimpleCamera, source::Pose3D, target::Pose3D, plane::UnitQuaternion)
    # The target's pose relative to the source
    R = target.rot.m * source.rot.m'
    t = target.trans.v - R * source.trans.v
    f = camera.f.val
    k = SVector(f, f, one(f))
    return (plane.v[4] * R - t * plane.v[SOneTo(3)]') .* k ./ k' # K * (...) / K
end
# The same in pixel coordinates, of images whose centre is c
function pixelhomography(camera, source, target, plane, c)
    T = SMatrix{3, 3}(1, 0, 0, 0, 1, 0, c[1], c[2], 1)
    return HomographyWarp(T * planehomography(camera, source, target, plane) / T)
end

# The residual of a patch: VGO's NCC residual with the homography above, a function of the camera, the source's pose, the
# target's pose and the plane, with those indices in the model
patchresidual(patch, target, varind) = PlanarPatchResidual{Tuple{Camera, Pose, Pose, Plane}}(patch, target, planehomography, varind)

######## Alignment ########

# The patches of one level of the plane image, in its pixel coordinates: `nedgelets` edgelet patches (16 points across an
# edge), the strongest edgelets spread out over the image, if it has as many, otherwise 8 × 8 blocks
function levelpatches(image::AbstractMatrix, nedgelets)
    X, dir, gradmag = extract_edgelets(image; mingradmag = 1) # Intensities 0 to 255
    length(X) >= nedgelets || return imageblocks(size(image))
    return [edgelet_patch(X[i], dir[i]) for i in compute_order(X, log1p.(gradmag), nedgelets)]
end
# The 8 × 8 blocks of points, 2 pixels apart, that cover an image
function imageblocks((h, w)::Tuple)
    block = dense_patches(SVector(0, 0, 9, 9), static(8))[1]
    starts(n) = 1+(n-9)%2÷2:2:n-8
    return [block .+ SVector(x, y) for x in starts(w) for y in starts(h)]
end

# The whole of an image, but for a border of 10% of its width, as one patch
function wholeimage((h, w)::Tuple)
    border = round(Int, 0.1 * w)
    return [SVector{2, Float64}(x, y) for x in 1+border:w-border for y in 1+border:h-border]
end

# The warp that the residuals are differentiated by, on the i-th level from the coarsest
levelwarp(i) = i == 1 ? ShiftRotateScaleWarp() : i <= 3 ? AffineWarp() : HomographyWarp()

# The pyramid of an image, with `nlevels` levels, each half the size of the one before (ImagePyramid's own stops at a
# smaller side of about 32 pixels)
function imagepyramid(image::Image, nlevels)
    level = [image]
    foreach(_ -> push!(level, halfsize(level[end])), 2:nlevels)
    return ImagePyramid(level)
end

"""
    result = alignplanarscene(images, focal; fixed = 1, planeimage = fixed, distance = 1.0,
                              kernel = GemanMcclureKernel(0.5), jacobian = ForwardJacobian(), nlevels = 7, finest = 1,
                              focallevel = 2, planelevel = 6, nedgelets = 300, options = OptimizationOptions(...))

Optimize jointly the poses of all the `images` but the `fixed` one, the plane that they all show, and their focal length,
the same for all, from the start `focal`, in pixels. The images are gray matrices of the same size, with intensities 0 to
255; their principal point is taken as their centre, and their pixels as square, without lens distortion.

The `fixed` image's camera frame is the world frame: its pose is the identity, and is not optimized. The plane is attached
to `planeimage`: it is in that image's camera frame, `distance` is measured from that image's camera, and the patches
compared with the other images are that image's. By default the two are the same image.

The start is the plane facing the plane image's camera at `distance`, and every camera with the same pose. The optimization
is then coarse to fine, on each level of the images' pyramids of `nlevels` levels, from the coarsest to `finest`, each from
the result of the one above. The coarsest level must therefore be small enough for the images to nearly match unaligned: 7
levels reduce 800 × 600 images to 13 × 10. A level's costs are the normalized cross-correlation residuals of patches of the
plane image, against each other image; and one `PlaneDistanceResidual`, which puts the plane at `distance` from the plane
image's camera along the central pixel's ray. On the coarsest level, the whole plane image but a border of 10% of its width
is one patch, without a robust kernel. On the others the patches have the robust `kernel`, and are `nedgelets` edgelet
patches (see `edgelet_patch`), strong and spread out, if the plane image has that many edgelets on that level, otherwise
overlapping 8 × 8 blocks, 2 pixels apart. The plane is optimized from level `planelevel` down, and the focal length from
level `focallevel` down; they are constant on the coarser levels, whose few pixels hardly determine them.
A level's patches are of that level of the plane image. Each is compared with the level of the other image on which its
samples are closest to one pixel apart, at the start of the level's optimization (see `selectlevels!`).
The residuals are those of the whole homography on every level, but are differentiated only by its shift, rotation and scale
(a `ShiftRotateScaleWarp`) on the coarsest level, and by its affine part (an `AffineWarp`) on the next 2, which is faster.

The images determine the focal length only as far as their homographies depart from those of any other: poorly, if the
cameras' motions between them are small or nearly parallel to a plane that they face.

Returns a named tuple: `camera`, a `SimpleCamera` (`camera.f.val` is the focal length); `poses`, a `Pose3D` per image,
from the world frame to the image's camera frame (the identity for the fixed image); `plane`, a `UnitQuaternion` in the
plane image's camera frame; `distance`, the plane's distance along the central pixel's ray; and `levels`, for each level,
its `level`, `npatches`, `iterations`, `startcost`, `cost`, `focal` and `time` in seconds.
"""
function alignplanarscene(images::AbstractVector{<:AbstractMatrix}, focal::Real; fixed::Integer = 1, planeimage::Integer = fixed,
                          distance::Real = 1.0, kernel = GemanMcclureKernel(0.5), jacobian = ForwardJacobian(),
                          nlevels::Integer = 7, finest::Integer = 1, focallevel::Integer = 2, planelevel::Integer = 6, nedgelets::Integer = 300,
                          options::OptimizationOptions = OptimizationOptions(; iterator = :levenbergmarquardt, maxiters = 100, reldcost = 1e-5, dstep = 1e-7))
    allequal(size.(images)) || throw(DimensionMismatch("the images must be the same size"))
    c = imagecentre(images[planeimage])
    pyramids = [imagepyramid(Image(im, c[1], c[2], 1.0; fill = 128), nlevels) for im in images]
    n = length(images)
    # The variables: the camera, every image's pose (image i's is variable i + 1), then the plane
    camera, plane = SimpleCamera(Float64(focal)), UnitQuaternion(0, 0, 1, -distance)
    variables = Variable[camera; fill(Pose3D(), n); plane]
    levels = []
    for l in nlevels:-1:finest
        source = pyramids[planeimage].level[l]
        warp = levelwarp(nlevels - l + 1)
        makepatch(X, kernel) = PhotometricPatch(source, pixel2image(source.imscale, X); level = l, warp, kernel, jacobian)
        patches = l == nlevels ? [makepatch(wholeimage(size(source)), NoRobust())] : [makepatch(X, kernel) for X in levelpatches(baseimage(source), nedgelets)]
        unfixed = setdiff(2:n+1, fixed + 1) # The poses
        l <= planelevel && push!(unfixed, n + 2) # The plane
        l <= focallevel && pushfirst!(unfixed, 1) # The camera
        t = @elapsed r = alignlevel!(variables, patches, pyramids, planeimage, distance, options, unfixed)
        push!(levels, (; level = l, npatches = length(patches), iterations = r.niterations, r.startcost, cost = r.bestcost, focal = variables[1].f.val, time = t))
    end
    camera, plane = variables[1]::Camera, variables[end]::Plane
    distance = computeresidual(PlaneDistanceResidual(camera, SVector(0.0, 0.0), 0.0), plane)[1]
    return (; camera, poses = Pose[variables[i+1] for i in 1:n], plane, distance, levels)
end

# The centre of an image, in pixel coordinates (x, y)
imagecentre(image) = SVector((size(image, 2) + 1) / 2, (size(image, 1) + 1) / 2)

# Optimize the variables with the indices `unfixed` on one level: every patch, of image `planeimage`, against every other image
function alignlevel!(variables, patches::Vector{P}, pyramids::Vector, planeimage, distance, options, unfixed) where P
    planeindex = length(variables)
    gauge = PlaneDistanceResidual(variables[1], SVector(0.0, 0.0), Float64(distance), planeindex) # At the central pixel
    R = typeof(patchresidual(patches[1], pyramids[1], SVector(1, 2, 3, 4)))
    model = Model(Variable, Union{R, typeof(gauge)})
    foreach(v -> addvariable!(model, v), variables)
    for i in setdiff(eachindex(pyramids), planeimage), patch in patches
        # Of a copy: the whole image's patch owns the buffers its residual is evaluated in, and residuals are evaluated in parallel
        addcost!(model, patchresidual(deepcopy(patch), pyramids[i], SVector(1, planeimage + 1, i + 1, planeindex)))
    end
    planeindex in unfixed && addcost!(model, gauge) # A constant plane is at its distance already
    selectlevels!(model) # Each residual samples its target where its samples are closest to one pixel apart, given the start
    result = optimize!(model, options; unfixed)
    variables .= model.variables
    return result
end

######## The figure ########

# Zero mean and unit standard deviation, with ±2 standard deviations as 0 to 1
function stretch(A)
    m = sum(A) / length(A)
    return clamp.(0.5 .+ (A .- m) ./ (4 * sqrt(sum(abs2, A .- m) / length(A))), 0, 1)
end

# The plane image (green) overlaid with another resampled into its frame by a homography (magenta): gray where they match
function overlay(planeimage::Image, other::Image, warp::HomographyWarp)
    im = baseimage(planeimage)
    o = stretch([sample(other, transform(warp, pixel2image(planeimage.imscale, SVector{2, Float64}(x, y)))) for y in axes(im, 1), x in axes(im, 2)])
    return RGB.(o, stretch(im), o)
end

# The overlays of each other image unaligned (top) and by the result (bottom), at the resolution of the finest level optimized
function overlayfigure(images, planeimage, result)
    level = result.levels[end].level
    c = imagecentre(images[planeimage])
    ims = [imagepyramid(Image(im, c[1], c[2], 1.0; fill = sum(im) / length(im)), level).level[level] for im in images]
    others = setdiff(eachindex(images), planeimage)
    panel(i, warp, title) = plot(overlay(ims[planeimage], ims[i], warp); title, titlefontsize = 10, framestyle = :none, legend = false)
    warp(i) = HomographyWarp(planehomography(result.camera, result.poses[planeimage], result.poses[i], result.plane))
    panels = vcat([panel(i, HomographyWarp(), "Image $i, unaligned") for i in others],
                  [panel(i, warp(i), "Image $i, optimized") for i in others])
    h, w = size(baseimage(ims[planeimage]))
    return plot(panels...; layout = (2, length(others)), size = (420 * length(others), 680),
                plot_title = "Image $planeimage green, others magenta, level $level ($w × $h)", plot_titlefontsize = 12)
end

######## The graffiti2 example ########

# Gray images on a 0 to 255 scale
grayimage(file) = [0.299 * 255 * Float64(red(p)) + 0.587 * 255 * Float64(green(p)) + 0.114 * 255 * Float64(blue(p)) for p in load(file)]

"""
    result = planar_graffiti2(; scene = nothing, fixed = 1, planeimage = fixed, seed = nothing, focal = 700.0,
                              display = true, kwargs...)

Align the 4 images of one scene of VisualGeometryDatasets' graffiti2 dataset (downloaded on first use) with
[`alignplanarscene`](@ref), to which `kwargs` go. The scene (1 to 7) is chosen at random, from `seed` if given, unless
`scene` says.

Scenes 1 to 6 align with every choice of the two images. In scene 7, image 1 is both shifted (by about 170 pixels) and
rotated (by about 15 degrees) relative to images 3 and 4, and is aligned with fewer than half of the choices.

The images are from an iPhone 6s, reduced to 800 × 600, and the dataset doesn't give the camera's calibration. `focal` is
the start of the focal length, in pixels, which is optimized, one for all the images. The phone's nominal focal length (29
mm equivalent) is about 670 pixels.

Prints, for each image, the largest distance between a corner of the plane image mapped by a homography and by the
dataset's ground truth, for the identity homography and for the result's. Returns `alignplanarscene`'s result with, in
addition, `scene`, `fixed`, `planeimage`, `starterrors` and `errors` (those distances) and `figure`, the images overlaid on
the plane image before and after, at the resolution of the level `finest` (`nothing` without `display`).
"""
function planar_graffiti2(; scene::Union{Nothing, Integer} = nothing, fixed::Integer = 1, planeimage::Integer = fixed,
                          seed::Union{Nothing, Integer} = nothing, focal::Real = 700.0, display::Bool = true, kwargs...)
    rng = isnothing(seed) ? Random.default_rng() : Xoshiro(seed)
    scenes = loadimagealignimages("graffiti2")
    sc = something(scene, rand(rng, eachindex(scenes)))
    println("graffiti2 scene $sc: image $fixed fixed, plane attached to image $planeimage")
    images = grayimage.(scenes[sc].images)
    height, width = size(images[planeimage])
    result = alignplanarscene(images, focal; fixed, planeimage, kwargs...)
    for v in result.levels
        println("  level $(v.level): $(v.npatches) patches, $(v.iterations) iterations, cost ",
                "$(round(v.startcost; sigdigits = 4)) -> $(round(v.cost; sigdigits = 4)), focal length $(round(v.focal; digits = 1)), $(round(v.time; digits = 2)) s")
    end

    # Compare with the ground truth homographies
    corners = (SVector(1.0, 1.0), SVector(width, 1.0), SVector{2, Float64}(width, height), SVector(1.0, height))
    cornererror(W, i) = maximum(x -> norm(transform(W, x) - transform(HomographyWarp(scenes[sc].H[planeimage, i]), x)), corners)
    starterrors = [cornererror(HomographyWarp(), i) for i in eachindex(images)]
    errors = [cornererror(pixelhomography(result.camera, result.poses[planeimage], result.poses[i], result.plane, imagecentre(images[planeimage])), i) for i in eachindex(images)]
    for i in setdiff(eachindex(images), planeimage)
        println("Image $i: largest corner error $(round(starterrors[i]; digits = 1)) -> $(round(errors[i]; digits = 2)) pixels")
    end
    n = -sign(result.plane.v[4]) * normalize(result.plane.v[SOneTo(3)])
    println("Plane: normal $(round.(n; digits = 3)), distance $(result.distance) at the central pixel")

    figure = display ? overlayfigure(images, planeimage, result) : nothing
    display && Base.display(figure)
    return (; result..., scene = sc, fixed, planeimage, starterrors, errors, figure)
end
