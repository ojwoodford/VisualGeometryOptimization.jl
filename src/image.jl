# ImageScale is a structure that contains the offset and scale of an image
struct ImageScale{T<:Real}
    offset::SVector{2, T}
    scale::T
    invscale::T
    ImageScale(offset::SVector{2, T}, scale::T) where T = new{T}(offset, scale, 1 / scale)
end
ImageScale(xoff::T, yoff::T, scale::T) where T = ImageScale(SVector(xoff, yoff), scale)
ImageScale(offset::SVector{2, T}) where T = ImageScale(offset, offset[1])

# The scale of an image halved, each of whose pixels is centred on the 2 x 2 it covers: with 1-based pixel centres, the
# fine pixel coordinate p maps to the coarse one p / 2 + 1 / 4
halfsize(imscale::ImageScale{T}) where T = ImageScale(imscale.offset .* T(0.5) .+ T(0.25), imscale.scale * T(0.5))

# Pixel to scale-invariant image coordinate conversion
image2pixel(imscale::ImageScale, x) = x .* imscale.scale .+ imscale.offset
pixel2image(imscale::ImageScale, x) = (x .- imscale.offset) .* imscale.invscale
# Of each of a vector of points
image2pixel(imscale::ImageScale, X::AbstractVector{<:StaticVector{2}}) = [image2pixel(imscale, x) for x in X]
pixel2image(imscale::ImageScale, X::AbstractVector{<:StaticVector{2}}) = [pixel2image(imscale, x) for x in X]
pixel2image(imscale::ImageScale, x, W) = ((x .- imscale.offset) .* imscale.invscale, W .* imscale.scale)

# Deprecated (version 2.1 and earlier): the conversions given half the image size, `halfimsz`, as offset and scale
# (`halfimsz[1]`), now those of `ImageScale(halfimsz)`. Kept as they were, so their results are unchanged
const HALFIMSZ_DEPRECATION = "given half the image size, `halfimsz`, is deprecated: use `ImageScale(SVector(halfimsz[1], halfimsz[2]))` in place of `halfimsz`"
function image2pixel(halfimsz::AbstractVector, x)
    Base.depwarn("image2pixel(halfimsz, x) " * HALFIMSZ_DEPRECATION, :image2pixel)
    return x .* halfimsz[1] .+ halfimsz
end
function pixel2image(halfimsz::AbstractVector, x)
    Base.depwarn("pixel2image(halfimsz, x) " * HALFIMSZ_DEPRECATION, :pixel2image)
    return (x .- halfimsz) ./ halfimsz[1]
end
function pixel2image(halfimsz::AbstractVector, x, W)
    Base.depwarn("pixel2image(halfimsz, x, W) " * HALFIMSZ_DEPRECATION, :pixel2image)
    return ((x .- halfimsz) ./ halfimsz[1], W .* halfimsz[1])
end

"""
    Image(im::AbstractMatrix, imscale::ImageScale; fill = 0)
    Image(im::AbstractMatrix, xoff, yoff, scale; fill = 0)

An image to sample ([`sample`](@ref)), with the `ImageScale` that maps image coordinates to its pixel coordinates.

`im` is converted once to a plain float matrix: a matrix of `AbstractFloat`s keeps its element type; any other real
(`UInt8`, `N0f8`, ...) or gray (`Gray{N0f8}`, ...) element becomes `Float64`, with its numeric value (so a `UInt8` image is
on a 0–255 scale and an `N0f8` image on a 0–1 scale); a color image is converted to gray first. A sample outside the
image (beyond the outer pixel centres) is `fill`, as are its derivatives zero.
"""
struct Image{TI<:AbstractInterpolation, TS}
    iminterpolator::TI
    imscale::ImageScale{TS}
    Image(iminterpolator::TI, imscale::ImageScale{TS}) where {TI <: AbstractInterpolation, TS} = new{TI, TS}(iminterpolator, imscale)
end
function Image(im::AbstractMatrix, imscale::ImageScale{TS}; fill::Real = 0) where TS
    A = floatimage(im)
    return Image(extrapolate(interpolate(A, BSpline(Linear())), convert(eltype(A), fill)), imscale)
end
Image(im::AbstractMatrix, xoff, yoff, scale; fill::Real = 0) = Image(im, ImageScale(xoff, yoff, scale); fill)
Base.size(im::Image) = Base.size(im.iminterpolator)

# Conversion of an image to a plain float matrix, done once when an Image is built
floatimage(im::AbstractMatrix{<:AbstractFloat}) = Matrix(im)
floatimage(im::AbstractMatrix{<:Real}) = Matrix{Float64}(im)
floatimage(im::AbstractMatrix{<:AbstractGray}) = floatimage(gray.(im))
floatimage(im::AbstractMatrix{<:Colorant}) = floatimage(Gray.(im))

# The value of a sample outside the image
fillvalue(image::Image) = image.iminterpolator.fillvalue

"""
    sample(image::Image, p::SVector{2})
    sample(image::Image, points)

Sample `image` at the point `p`, or at each of `points` (an `SVector` or a `Vector` of `SVector{2}`s), by bilinear
interpolation.

Points are `(x, y)`: `x` is the column and `y` the row of the image matrix, so `p` samples `im[y, x]`. Pixel coordinates are
1-based, with the centre of pixel `im[r, c]` at `(c, r)`; a point is first mapped from image to pixel coordinates by the
image's `ImageScale` ([`image2pixel`](@ref)). This is the convention of the edgelets ([`extract_edgelets`](@ref)), the
warps and VisualGeometryDatasets.
"""
function sample end

# Sample: convert to pixel coordinates, then call the interpolator, which is indexed (row, column)
sample(iminterpolator::AbstractInterpolation, pixcoords::SVector{2, T}) where T <: Real = iminterpolator(pixcoords[2], pixcoords[1])
sample(image::Image, imcoords::SVector{2, T}) where T <: Real = sample(image.iminterpolator, image2pixel(image.imscale, imcoords))
sample(image::Image, imcoords::Vector{SVector{2, T}}) where T <: Real = [sample(image, imcoord) for imcoord in imcoords]
sample(image::Image, imcoords::SVector{N, SVector{2, T}}) where {N, T <: Real} = SVector(ntuple(i -> sample(image, imcoords[i]), Val(N)))

# Downsample the image by a factor of 2
baseimage(image::Image) = image.iminterpolator.itp.coefs
halfsize(image::Image) = Image(halfsize(baseimage(image)), halfsize(image.imscale); fill = fillvalue(image))
# By the filter [1 3 3 1] / 8 along each dimension, centred between the two pixels that a halved one covers, as the
# ImageScale's halfsize takes it. Beyond the border the edge pixels are repeated; an odd size is rounded up.
# (imresize would instead stretch an odd-sized image to fit, moving its pixels off that scale)
function halfsize(A::Matrix{T}) where T<:AbstractFloat
    h, w = size(A)
    B = Matrix{T}(undef, cld(h, 2), cld(w, 2))
    column = Vector{T}(undef, h) # A column filtered across the columns, then down the rows
    @inbounds for c in axes(B, 2)
        c1, c2, c3, c4 = halfsizetaps(c, w)
        @simd for r in 1:h
            column[r] = halfsizefilter(A[r, c1], A[r, c2], A[r, c3], A[r, c4])
        end
        for r in axes(B, 1)
            r1, r2, r3, r4 = halfsizetaps(r, h)
            B[r, c] = halfsizefilter(column[r1], column[r2], column[r3], column[r4])
        end
    end
    return B
end
halfsizetaps(i, n) = (max(2i - 2, 1), 2i - 1, min(2i, n), min(2i + 1, n))
halfsizefilter(a, b, c, d) = ((a + d) + 3 * (b + c)) / 8

# An image pyramid: its levels are given by getlevel(pyramid, level), and their number by length(pyramid)
abstract type AbstractImagePyramid end

"""
    ImagePyramid(image::Image; nlevels)

The pyramid of an image: level 1 is the image, and each other level is the [`halfsize`](@ref) of the one before, in the same
image coordinates. There are `nlevels` levels (`length(pyramid)`); by default, as many as keep the smaller side at about 32
pixels or more.

The levels are computed when first asked for, with [`getlevel`](@ref), then kept: a level that is never used costs nothing.
"""
mutable struct ImagePyramid{TI, TS} <: AbstractImagePyramid
    const levels::Vector{Image{TI, TS}} # Of which the first nbuilt are computed
    const lock::ReentrantLock           # Held to compute levels
    @atomic nbuilt::Int
    function ImagePyramid(image::Image{TI, TS}; nlevels::Integer = max(floor(Int, log2(minimum(size(image))) - 4), 1)) where {TI, TS}
        nlevels >= 1 || throw(ArgumentError("nlevels must be at least 1"))
        # The coarsest level must have at least 2 pixels a side, to be interpolated
        nlevels == 1 || cld(minimum(size(image)), big(2)^(nlevels - 1)) >= 2 || throw(ArgumentError("an image of size $(size(image)) is too small for $nlevels levels"))
        levels = Vector{Image{TI, TS}}(undef, nlevels)
        levels[1] = image
        return new{TI, TS}(levels, ReentrantLock(), 1)
    end
end
Base.length(pyramid::ImagePyramid) = length(pyramid.levels)
Base.show(io::IO, pyramid::ImagePyramid) = print(io, "ImagePyramid of ", length(pyramid), " levels, the first ", join(size(pyramid.levels[1]), " × "))

"""
    getlevel(pyramid::ImagePyramid, level::Integer)

The [`Image`](@ref) that is the given level of a pyramid, 1 being the full-size image. It is computed, with any finer levels
that haven't been, the first time that it is asked for. Can be called from several threads at once.
"""
function getlevel(pyramid::ImagePyramid, level::Integer)
    1 <= level <= length(pyramid) || throw(BoundsError(pyramid, level))
    level <= (@atomic :acquire pyramid.nbuilt) || buildlevels!(pyramid, level)
    return @inbounds pyramid.levels[level]
end
@noinline function buildlevels!(pyramid::ImagePyramid, level::Integer)
    @lock pyramid.lock for i in (@atomic pyramid.nbuilt)+1:level
        pyramid.levels[i] = halfsize(pyramid.levels[i-1])
        @atomic :release pyramid.nbuilt = i # Only now may other threads read it
    end
    return nothing
end

# An image whose coordinates are x' with x = s x' + c: the same pixels, with the scale composed
rescaled(image::Image, s, c) = Image(image.iminterpolator, ImageScale(image2pixel(image.imscale, c), s * image.imscale.scale))

# A pyramid seen in the coordinates x' with x = s x' + c, sharing its levels. The pyramid can be replaced, by another of its type
mutable struct RescaledPyramid{P <: ImagePyramid} <: AbstractImagePyramid
    pyramid::P
    const s::Float64
    const c::SVector{2, Float64}
end
Base.length(pyramid::RescaledPyramid) = length(pyramid.pyramid)
getlevel(pyramid::RescaledPyramid, level::Integer) = rescaled(getlevel(pyramid.pyramid, level), pyramid.s, pyramid.c)

# The pyramid level on which points `spacing` apart, in image coordinates, are closest to one pixel apart (in ratio, so
# the level changes at a factor of sqrt(2)); `default` if the spacing is zero or not finite
function nearestlevel(pyramid::AbstractImagePyramid, spacing::Real, default::Integer)
    0 < spacing < Inf || return Int(default)
    # Clamped before it is rounded, as the logarithm can be infinite
    return round(Int, clamp(1 + log2(spacing * getlevel(pyramid, 1).imscale.scale), 1, length(pyramid)))
end
nearestlevel(::Image, ::Real, default::Integer) = Int(default) # One image: there is no choice
