using VisualGeometryOptimization, Test, TestImages, StaticArrays, ForwardDiff, ImageCore

@testset "image.jl" begin
    # Test pixel to image transformations
    halfimsz = SA[640.0, 480.0]
    x = SVector(7.0/11., 2.0/3.) .* (0.3 * halfimsz)
    imscale = ImageScale(halfimsz)
    y = pixel2image(imscale, x)
    @test image2pixel(imscale, y) ≈ x
    # Test warping of the weight matrix
    y_, W = pixel2image(imscale, x, @SMatrix [1. 0.; 0. 1.])
    @test y_ == y
    @test W ≈ ForwardDiff.jacobian(x -> image2pixel(imscale, x), y)

    # Deprecated: the conversions given half the image size, as in version 2.1, unchanged, and equal to the ImageScale ones
    halfimsz = SVector(640.0, 480.0)
    @test (@test_deprecated image2pixel(halfimsz, y)) == y .* 640.0 .+ halfimsz
    @test (@test_deprecated image2pixel(halfimsz, y)) ≈ image2pixel(ImageScale(halfimsz), y)
    @test (@test_deprecated pixel2image(halfimsz, x)) == (x .- halfimsz) ./ 640.0
    @test (@test_deprecated pixel2image(halfimsz, x)) ≈ pixel2image(ImageScale(halfimsz), x)
    yd, Wd = @test_deprecated pixel2image(halfimsz, x, @SMatrix [1. 0.; 0. 1.])
    @test yd ≈ pixel2image(ImageScale(halfimsz), x) && Wd == 640.0 * I
    # Any type of half image size is accepted, as in version 2.1, such as a tuple
    @test (@test_deprecated image2pixel((640.0, 480.0), y)) == y .* 640.0 .+ halfimsz
    @test (@test_deprecated pixel2image((640.0, 480.0), x)) == (x .- halfimsz) ./ 640.0
    yd, Wd = @test_deprecated pixel2image((640.0, 480.0), x, @SMatrix [1. 0.; 0. 1.])
    @test yd == (x .- halfimsz) ./ 640.0 && Wd == 640.0 * I

    # Test image pyramid generation
    impyr = ImagePyramid(Image(testimage("cameraman.tif"), 0.0, 0.0, 1.0))
    @test length(impyr) == 5
    @test size(impyr[1]) == (512, 512)
    @test size(impyr[5]) == (32, 32)

    # A given number of levels, each the halfsize of the one before
    base = Image(rand(100, 150), 1.0, 2.0, 3.0; fill = 5)
    impyr = ImagePyramid(base; nlevels = 7)
    @test size.(impyr) == [(100, 150), (50, 75), (25, 38), (13, 19), (7, 10), (4, 5), (2, 3)]
    @test impyr[1] === base
    @test all(l -> pixelmatrix(impyr[l]) == pixelmatrix(VisualGeometryOptimization.halfsize(impyr[l-1])) && impyr[l].imscale == VisualGeometryOptimization.halfsize(impyr[l-1].imscale), 2:7)
    @test length(ImagePyramid(base; nlevels = 1)) == 1
    @test collect(impyr) == [impyr[l] for l in eachindex(impyr)] && impyr[end] === impyr[7] && first(impyr) === base
    @test eltype(impyr) == typeof(base) && collect(impyr) isa Vector{typeof(base)}
    @test_throws BoundsError impyr[8]
    @test_throws ArgumentError ImagePyramid(base; nlevels = 0)
    @test_throws ArgumentError ImagePyramid(base; nlevels = 8) # Its last level would be 1 pixel high

    # Test sampling from the image: points are (x, y), x the column, pixel centres at integers
    impyr = ImagePyramid(Image(testimage("cameraman.tif"), 0.0, 0.0, 1.0))
    x = SVector(205.0, 267.0)
    @test sample(impyr[1], x) == pixelmatrix(impyr[1])[267, 205]

    # An asymmetric image: the value is 10 * row + column
    im = [10.0 * r + c for r in 1:4, c in 1:6]
    image = Image(im, 0.0, 0.0, 1.0)
    @test sample(image, SVector(5.0, 2.0)) == 25.0 # x = 5 is the column, y = 2 the row
    @test sample(image, SVector(2.25, 3.5)) ≈ 37.25 # Bilinear between pixel centres
    @test sample(image, [SVector(1.0, 1.0), SVector(6.0, 4.0)]) == [11.0, 46.0]
    @test sample(image, SVector(SVector(1.0, 1.0), SVector(6.0, 4.0))) === SVector(11.0, 46.0)
    @test sample(image, SMatrix{2, 2}(1.0, 1.0, 6.0, 4.0)) === SVector(11.0, 46.0)
    @test sample(image, SVector(5, 2)) == 25.0

    # Images are float matrices; out-of-bounds samples are the fill value, with zero derivatives
    @test sample(image, SVector(0.5, 2.0)) == 0.0 # The default fill
    image = Image(im, 0.0, 0.0, 1.0; fill = -100)
    @test sample(image, SVector(6.5, 2.0)) == -100.0
    @test sample(image, SVector(3.0, 4.01)) == -100.0
    @test sample(image, SVector(6.0, 4.0)) == 46.0 # The outer pixel centre is inside
    @test ForwardDiff.gradient(p -> sample(image, p), SVector(7.0, 2.0)) == SVector(0.0, 0.0)
    @test ForwardDiff.gradient(p -> sample(image, p), SVector(2.25, 3.5)) ≈ SVector(1.0, 10.0)
    imu8 = UInt8[10 20; 30 255]
    for (input, value) in ((imu8, 255.0), (N0f8.(imu8 ./ 255), 1.0), (Gray.(N0f8.(imu8 ./ 255)), 1.0), (Float32.(imu8), 255f0))
        image = Image(input, 0.0, 0.0, 1.0; fill = 128)
        @test pixelmatrix(image) isa Matrix{typeof(value)}
        @test sample(image, SVector(2.0, 2.0)) == value
        @test sample(image, SVector(3.0, 2.0)) == 128
    end
    @test pixelmatrix(Image(RGB{N0f8}.([RGB(1, 1, 1) RGB(0, 0, 0); RGB(0, 0, 0) RGB(1, 1, 1)]), 0.0, 0.0, 1.0)) ≈ [1.0 0.0; 0.0 1.0]
    # The pyramid's scaling matches its filter: a point samples the same at every level of a bilinear image
    im = [3.0 + 0.5 * c - 0.25 * r + 0.01 * r * c for r in 1:64, c in 1:96]
    impyr = ImagePyramid(Image(im, 2.0, -1.0, 1.5))
    @test length(impyr) == 2
    for x in (SVector(10.3, 20.7), SVector(5.2, 15.2), SVector(30.0, 3.1))
        @test sample(impyr[2], x) ≈ sample(impyr[1], x)
    end
    @test image2pixel(VisualGeometryOptimization.halfsize(ImageScale(2.0, -1.0, 1.5)), SVector(10.0, 20.0)) ≈ image2pixel(ImageScale(2.0, -1.0, 1.5), SVector(10.0, 20.0)) ./ 2 .+ 0.25

    # and it does for odd sizes too, away from the borders, where the edge pixels are repeated
    for (h, w) in ((75, 101), (64, 37), (19, 25))
        ramp = Image([3.0 + 0.5 * c - 0.25 * r for r in 1:h, c in 1:w], 2.0, -1.0, 1.5)
        half = VisualGeometryOptimization.halfsize(ramp)
        @test size(half) == (cld(h, 2), cld(w, 2))
        for p in (SVector(5.2, 6.1), SVector(w / 2, h / 2), SVector(w - 4.0, h - 4.0))
            x = pixel2image(ramp.imscale, p)
            @test sample(half, x) ≈ sample(ramp, x)
        end
    end
    # The filter is [1 3 3 1] / 8 along each dimension, and repeats the edge pixels
    impulse(r, c, h, w) = (A = zeros(h, w); A[r, c] = 64; pixelmatrix(VisualGeometryOptimization.halfsize(Image(A, 0.0, 0.0, 1.0))))
    @test impulse(4, 5, 8, 8) == [0 0 0 0; 0 3 9 0; 0 1 3 0; 0 0 0 0]
    @test impulse(1, 1, 4, 4) == [16 0; 0 0]
    @test impulse(5, 5, 5, 5) == [0 0 0; 0 1 7; 0 7 49]
    @test all(==(7), pixelmatrix(VisualGeometryOptimization.halfsize(Image(fill(7.0, 5, 8), 0.0, 0.0, 1.0))))
    @test VisualGeometryOptimization.halfsize(fill(3f0, 1, 1)) == fill(3f0, 1, 1)

    # The level on which points are closest to one pixel apart
    impyr = ImagePyramid(Image(rand(128, 128), 0.0, 0.0, 2.0)) # Levels of 2, 1 and 0.5 pixels per unit
    @test length(impyr) == 3
    level(spacing) = VisualGeometryOptimization.nearestlevel(impyr, spacing, 2)
    @test level.([0.01, 0.5, 0.7, 0.72, 1.0, 1.4, 1.42, 2.0, 100.0]) == [1, 1, 1, 2, 2, 2, 3, 3, 3]
    @test level.([0.0, Inf, NaN]) == [2, 2, 2]
    @test level.([nextfloat(0.0), floatmax()]) == [1, 3]
    @test VisualGeometryOptimization.nearestlevel(impyr[1], 1.0, 3) == 3

    # The scale's numbers are promoted to a float type, and the scale must be positive
    @test ImageScale(0, 1, 2) === ImageScale(0.0, 1.0, 2.0)
    @test ImageScale(0, 0, 2f0) isa ImageScale{Float32}
    @test ImageScale(SVector(320, 240)) === ImageScale(320.0, 240.0, 320.0)
    @test Image(rand(4, 4), 0, 0, 1.0).imscale === ImageScale(0.0, 0.0, 1.0)
    @test_throws ArgumentError ImageScale(0, 0, 0)

    # The coordinate conversions of a vector of points are those of each point
    points = [SVector(10.0, 20.0), SVector(-3.0, 4.5), SVector(0.0, 7.0)]
    imscale = ImageScale(2.0, -1.0, 1.5)
    @test image2pixel(imscale, points) == [image2pixel(imscale, x) for x in points]
    @test pixel2image(imscale, image2pixel(imscale, points)) ≈ points
    # and those of an image are its scale's
    image = Image(rand(4, 4), imscale)
    @test image2pixel(image, points) == image2pixel(imscale, points)
    @test pixel2image(image, points[1]) == pixel2image(imscale, points[1])
    @test pixel2image(image, points[1], [1.0 0; 0 1]) == pixel2image(imscale, points[1], [1.0 0; 0 1])

    # The pyramid keeps the fill value
    @test sample(VisualGeometryOptimization.halfsize(Image(rand(8, 8), 0.0, 0.0, 1.0; fill = -100)), SVector(0.0, 1.0)) == -100.0
end