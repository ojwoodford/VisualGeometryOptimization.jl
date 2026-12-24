"""
    ImageScale(offset::StaticVector{2}, scale)
    ImageScale(xoff, yoff, scale)
    ImageScale(halfimsz::StaticVector{2})

The map from image coordinates to the pixel coordinates of an image: `pixel = image * scale + offset`, so `scale` is the
number of pixels per unit of the image coordinates. Pixel coordinates are `(x, y)`, 1-based, with the centre of pixel
`im[r, c]` at `(c, r)`. [`image2pixel`](@ref) and [`pixel2image`](@ref) apply it and its inverse. `scale` must be positive.
The numbers are promoted to one floating point type.

`ImageScale(0, 0, 1)` leaves pixel coordinates as they are. Given half the size of an image, `(width, height) ./ 2`, alone,
that is the offset and its first element, half the width, is the scale: the image coordinates are centred on the image, and
run from -1 to 1 across its width.
"""
struct ImageScale{T<:Real}
    offset::SVector{2, T}
    scale::T
    invscale::T
    function ImageScale(offset::StaticVector{2}, scale::Real)
        scale > 0 || throw(ArgumentError("the scale must be positive"))
        T = float(promote_type(eltype(offset), typeof(scale)))
        return new{T}(offset, scale, inv(T(scale)))
    end
end
ImageScale(xoff::Real, yoff::Real, scale::Real) = ImageScale(SVector(promote(xoff, yoff)), scale)
ImageScale(halfimsz::StaticVector{2}) = ImageScale(halfimsz, halfimsz[1])

# The scale of an image halved, each of whose pixels is centred on the 2 x 2 it covers: with 1-based pixel centres, the
# fine pixel coordinate p maps to the coarse one p / 2 + 1 / 4
halfsize(imscale::ImageScale{T}) where T = ImageScale(imscale.offset .* T(0.5) .+ T(0.25), imscale.scale * T(0.5))

"""
    image2pixel(imscale::Union{ImageScale, Image}, x)

Convert image coordinates to pixel coordinates: `x .* scale .+ offset`, by an
[`ImageScale`](@ref) or that of an [`Image`](@ref). `x` is a point `(x, y)`, a `2 × N` matrix of
points, or a vector of points (`SVector`s). [`pixel2image`](@ref) is the inverse.
"""
image2pixel(imscale::ImageScale, x) = x .* imscale.scale .+ imscale.offset
"""
    pixel2image(imscale::Union{ImageScale, Image}, x)
    x, W = pixel2image(imscale::Union{ImageScale, Image}, x, W)

Convert pixel coordinates to image coordinates, the inverse of [`image2pixel`](@ref): `x` is a point `(x, y)`, a `2 × N` matrix
of points, or a vector of points (`SVector`s). Given also a weight matrix `W`, which multiplies errors in pixels, of a
point, return the point and the weight matrix for errors in image coordinates.
"""
pixel2image(imscale::ImageScale, x) = (x .- imscale.offset) .* imscale.invscale
# Of each of a vector of points
image2pixel(imscale::ImageScale, X::AbstractVector{<:StaticVector{2}}) = map(x -> image2pixel(imscale, x), X)
pixel2image(imscale::ImageScale, X::AbstractVector{<:StaticVector{2}}) = map(x -> pixel2image(imscale, x), X)
pixel2image(imscale::ImageScale, x, W) = ((x .- imscale.offset) .* imscale.invscale, W .* imscale.scale)

# Deprecated (version 2.1 and earlier): the conversions given half the image size, `halfimsz`, as offset and scale
# (`halfimsz[1]`), now those of `ImageScale(halfimsz)`. Kept as they were, so their results are unchanged
const HALFIMSZ_DEPRECATION = "given half the image size, `halfimsz`, is deprecated: use `ImageScale(SVector(halfimsz[1], halfimsz[2]))` in place of `halfimsz`"
function image2pixel(halfimsz, x)
    Base.depwarn("image2pixel(halfimsz, x) " * HALFIMSZ_DEPRECATION, :image2pixel)
    return x .* halfimsz[1] .+ halfimsz
end
function pixel2image(halfimsz, x)
    Base.depwarn("pixel2image(halfimsz, x) " * HALFIMSZ_DEPRECATION, :pixel2image)
    return (x .- halfimsz) ./ halfimsz[1]
end
function pixel2image(halfimsz, x, W)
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
    Image{TI, TS}(iminterpolator, imscale) where {TI <: AbstractInterpolation, TS} = new{TI, TS}(iminterpolator, imscale)
end
# An image of an interpolator, as is
interpolatedimage(iminterpolator::TI, imscale::ImageScale{TS}) where {TI, TS} = Image{TI, TS}(iminterpolator, imscale)
function Image(im::AbstractMatrix, imscale::ImageScale{TS}; fill::Real = 0) where TS
    A = floatimage(im)
    return interpolatedimage(extrapolate(interpolate(A, BSpline(Linear())), convert(eltype(A), fill)), imscale)
end
Image(im::AbstractMatrix, xoff, yoff, scale; fill::Real = 0) = Image(im, ImageScale(xoff, yoff, scale); fill)
image2pixel(image::Image, x) = image2pixel(image.imscale, x)
pixel2image(image::Image, x) = pixel2image(image.imscale, x)
pixel2image(image::Image, x, W) = pixel2image(image.imscale, x, W)
Base.size(im::Image) = Base.size(im.iminterpolator)

# Conversion of an image to a plain float matrix, done once when an Image is built
floatimage(im::AbstractMatrix{<:AbstractFloat}) = Matrix(im)
floatimage(im::AbstractMatrix{<:Real}) = Matrix{Float64}(im)
floatimage(im::AbstractMatrix{<:AbstractGray}) = floatimage(gray.(im))
floatimage(im::AbstractMatrix{<:Colorant}) = floatimage(Gray.(im))

# The value of a sample outside the image
fillvalue(image::Image) = image.iminterpolator.fillvalue

"""
    sample(image::Image, p::StaticVector{2})
    sample(image::Image, points)

Sample `image` at the point `p`, or at each of `points`, by bilinear interpolation. The points are the columns of a
`2 × N` static matrix, which gives an `SVector` of samples, or a vector of `SVector{2}`s, which gives a vector of them (static,
if it is).

Points are `(x, y)`: `x` is the column and `y` the row of the image matrix, so `p` samples `im[y, x]`. Pixel coordinates are
1-based, with the centre of pixel `im[r, c]` at `(c, r)`; a point is first mapped from image to pixel coordinates by the
image's `ImageScale` ([`image2pixel`](@ref)). This is the convention of the edgelets ([`extractedgelets`](@ref)), the
warps and VisualGeometryDatasets.
"""
function sample end

# Sample: convert to pixel coordinates, then call the interpolator, which is indexed (row, column)
function sample(image::Image, p::StaticVector{2, <:Real})
    x, y = image2pixel(image.imscale, p)
    return image.iminterpolator(y, x)
end
@inline sample(image::Image, points::StaticMatrix{2, N}) where N = SVector(ntuple(i -> sample(image, points[:, i]), Val(N)))
sample(image::Image, points::AbstractVector{<:StaticVector{2}}) = map(p -> sample(image, p), points)

"""
    pixelmatrix(image::Image)

The matrix of pixels of an [`Image`](@ref), as it was converted: a `Matrix` of floats, indexed `[row, column]`. It is the
image's own, not a copy.
"""
pixelmatrix(image::Image) = image.iminterpolator.itp.coefs
# Downsample the image by a factor of 2
halfsize(image::Image) = Image(halfsize(pixelmatrix(image)), halfsize(image.imscale); fill = fillvalue(image))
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

"""
    ImagePyramid(image::Image; nlevels)

The pyramid of an image: `pyramid[1]` is the image, and each other level, `pyramid[l]`, is the [`Image`](@ref) of the one
before at half the size, in the same image coordinates. There are `length(pyramid)` levels, over which it iterates, finest
first: `nlevels`, or by default as many as keep the smaller side at about 32 pixels or more.
"""
struct ImagePyramid{TI, TS}
    level::Vector{Image{TI, TS}}
    function ImagePyramid(image::Image{TI, TS}; nlevels::Integer = max(floor(Int, log2(minimum(size(image))) - 4), 1)) where {TI, TS}
        nlevels >= 1 || throw(ArgumentError("nlevels must be at least 1"))
        level = [image]
        for i in 2:nlevels
            minimum(size(level[end])) > 2 || throw(ArgumentError("an image of size $(size(image)) is too small for $nlevels levels")) # Halved, too small to interpolate
            push!(level, halfsize(level[end]))
        end
        return new{TI, TS}(level)
    end
end

Base.length(pyramid::ImagePyramid) = length(pyramid.level)
Base.eltype(::Type{ImagePyramid{TI, TS}}) where {TI, TS} = Image{TI, TS}
Base.getindex(pyramid::ImagePyramid, l::Integer) = pyramid.level[l]
Base.firstindex(::ImagePyramid) = 1
Base.lastindex(pyramid::ImagePyramid) = length(pyramid)
Base.keys(pyramid::ImagePyramid) = Base.OneTo(length(pyramid))
Base.iterate(pyramid::ImagePyramid, state...) = iterate(pyramid.level, state...)

# An image whose coordinates are x' with x = s x' + c: the same pixels, with the scale composed
rescaled(image::Image, s, c) = interpolatedimage(image.iminterpolator, ImageScale(image2pixel(image.imscale, c), s * image.imscale.scale))

# A pyramid seen in the coordinates x' with x = s x' + c, sharing its levels. The pyramid can be replaced, by another of its type
mutable struct RescaledPyramid{P <: ImagePyramid}
    pyramid::P
    const s::Float64
    const c::SVector{2, Float64}
end

# The pyramid level on which points `spacing` apart, in image coordinates, are closest to one pixel apart (in ratio, so
# the level changes at a factor of sqrt(2)); `default` if the spacing is zero or not finite
function nearestlevel(pyramid::ImagePyramid, spacing::Real, default::Integer)
    0 < spacing < Inf || return Int(default)
    # Clamped before it is rounded, as the logarithm can be infinite
    return round(Int, clamp(1 + log2(spacing * pyramid[1].imscale.scale), 1, length(pyramid)))
end
nearestlevel(pyramid::RescaledPyramid, spacing::Real, default::Integer) = nearestlevel(pyramid.pyramid, spacing * pyramid.s, default)
nearestlevel(::Image, ::Real, default::Integer) = Int(default) # One image: there is no choice
