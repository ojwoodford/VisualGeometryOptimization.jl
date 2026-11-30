using VisualGeometryOptimization, Test, TestImages, StaticArrays, ForwardDiff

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

    # Test image pyramid generation
    impyr = ImagePyramid(Image(testimage("cameraman.tif"), 0.0, 0.0, 1.0))
    @test length(impyr.level) == 5
    @test size(impyr.level[1]) == (512, 512)
    @test size(impyr.level[5]) == (32, 32)

    # Test sampling from the image: points are (x, y), x the column, pixel centres at integers
    x = SVector(205.0, 267.0)
    @test sample(impyr.level[1], x) == baseimage(impyr.level[1])[267, 205]

    # An asymmetric image: the value is 10 * row + column
    im = [10.0 * r + c for r in 1:4, c in 1:6]
    image = Image(im, 0.0, 0.0, 1.0)
    @test sample(image, SVector(5.0, 2.0)) == 25.0 # x = 5 is the column, y = 2 the row
    @test sample(image, SVector(2.25, 3.5)) ≈ 37.25 # Bilinear between pixel centres
    @test sample(image, [SVector(1.0, 1.0), SVector(6.0, 4.0)]) == [11.0, 46.0]
    @test sample(image, SVector(SVector(1.0, 1.0), SVector(6.0, 4.0))) === SVector(11.0, 46.0)
end