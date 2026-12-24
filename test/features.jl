using VisualGeometryOptimization, StaticArrays, Test, TestImages, Random, ImageCore

# Brute-force reference for computeorder, without the stopping radius
function computeorder_reference(X, W, n)
    order = [findmax(abs, W)[2]]
    while length(order) < min(n, length(X))
        score = [minimum(sum(abs2, X[k] - X[i]) for i in order) * W[k]^2 for k in eachindex(X)]
        maximum(score) == 0 && break
        push!(order, argmax(score))
    end
    return order
end

# An image of a straight edge through the point (32.5 + offset * normal), with the given unit normal: each pixel
# is the fraction of its area (supersampled 8 × 8) on the bright side
function edgeimage(normal, offset)
    s = ((1:8) .- 4.5) ./ 8
    return [sum((x + sx - 32.5) * normal[1] + (y + sy - 32.5) * normal[2] > offset for sx in s, sy in s) / 64 for y in 1:64, x in 1:64]
end

@testset "features.jl" begin
    # The gradients of the Bickley kernel, exact on a quadratic away from the border, where the edge pixels are repeated
    Ix, Iy = VisualGeometryOptimization.imagegradients([2.0 * x - 3.0 * y + 0.5 * x * y + 0.25 * x^2 for y in 1:7, x in 1:9])
    @test Ix[2:6, 2:8] ≈ [2 + 0.5 * y + 0.5 * x for y in 2:6, x in 2:8]
    @test Iy[2:6, 2:8] ≈ [-3 + 0.5 * x for y in 2:6, x in 2:8]
    impulse = zeros(5, 5)
    impulse[1, 3] = 12
    Ix, Iy = VisualGeometryOptimization.imagegradients(impulse)
    @test Ix[1:2, :] == [0 5 0 -5 0; 0 1 0 -1 0]
    @test Iy[1:2, :] == [0 -1 -4 -1 0; 0 -1 -4 -1 0]

    # computeorder
    X = rand(SVector{2, Float64}, 50)
    W = rand(50)
    order = computeorder(X, W, 10)
    @test length(order) == 10
    @test allunique(order)
    @test order[1] == argmax(W)
    @test order == computeorder_reference(X, W, 10)
    @test computeorder(X, W, 100) == computeorder_reference(X, W, 100)
    @test computeorder(X, W, 0) == Int[]
    @test computeorder(X[1:1], W[1:1], 5) == [1]
    # Stops at the first point that would be closer than the radius to a chosen point
    X = [SVector(x, 0.0) for x in (0.0, 10.0, 0.5, 20.0)]
    W = [4.0, 3.0, 2.0, 1.0]
    @test computeorder(X, W, 4) == [1, 2, 4, 3]
    @test computeorder(X, W, 4; radius=1.0) == [1, 2, 4]
    # Coincident points are not chosen twice
    @test computeorder([SVector(x, 0.0) for x in (0.0, 0.0, 1.0)], [1.0, 1.0, 1.0], 3) == [1, 3]
    @test_throws DimensionMismatch computeorder(rand(SVector{2, Float64}, 3), rand(4), 2)
    # It allocates only its output and one buffer, however many points it chooses
    X = rand(SVector{2, Float64}, 500)
    W = rand(500)
    computeorder(X, W, 100)
    @test (@allocations computeorder(X, W, 100)) == (@allocations computeorder(X, W, 10)) <= 6

    # extractedgelets: positions and directions on straight edges
    for θ in (0.0, 30.0, 45.0, 120.0, 200.0), offset in (0.0, 0.3, 0.7)
        normal = (cosd(θ), sind(θ))
        X, dir, gradmag = extractedgelets(edgeimage(normal, offset))
        @test X isa Vector{SVector{2, Float64}} && typeof(dir) == typeof(X)
        inner = [all(20 .< x .< 45) for x in X]
        @test count(inner) >= 8
        # Positions are on the edge, to within 0.15 pixels
        dist = [(x - 32.5) * normal[1] + (y - 32.5) * normal[2] - offset for (x, y) in X[inner]]
        @test maximum(abs, dist) < 0.15
        # Directions are unit gradients, pointing towards the bright side
        @test all(d -> isapprox(sqrt(d[1]^2 + d[2]^2), 1.0), dir)
        @test all(d -> d[1] * normal[1] + d[2] * normal[2] > 0.95, dir[inner])
        @test all(>(1/255), gradmag)
    end
    # Edgelets are at least the suppression radius apart
    X, _, _ = extractedgelets(edgeimage((cosd(30.0), sind(30.0)), 0.3))
    pixels = [round.(Int, x) for x in X]
    @test all(sum(abs2, pixels[i] - pixels[j]) > 1.5^2 for i in eachindex(X) for j in 1:i-1)

    # The mask restricts the edgelets, and is not modified
    im = edgeimage((1.0, 0.0), 0.3)
    mask = trues(size(im))
    mask[:, 33:end] .= false
    X, _, _ = extractedgelets(im; mask)
    @test all(x -> x[1] < 33.5, X)
    @test count(mask) == 64 * 32
    X, _, _ = extractedgelets(im; mask=falses(size(im)))
    @test isempty(X)
    @test_throws DimensionMismatch extractedgelets(im; mask=trues(3, 3))
    # Nothing within 6 pixels of the border, and nothing in a flat image
    X, _, _ = extractedgelets(rand(MersenneTwister(1), 40, 50))
    @test all(x -> 6.5 < x[1] < 50 - 5.5 && 6.5 < x[2] < 40 - 5.5, X)
    @test isempty(extractedgelets(fill(0.5, 40, 50))[1])

    # The numeric type of the image only changes the intensities' scale
    im = round.(UInt8, 255 .* edgeimage((0.8, 0.6), 0.3))
    X, dir, gradmag = extractedgelets(im; mingradmag = 1)
    @test !isempty(X)
    Xn, _, gradmagn = extractedgelets(reinterpret(N0f8, im))
    @test Xn ≈ X && 255 .* gradmagn ≈ gradmag
    @test extractedgelets(Gray.(reinterpret(N0f8, im)))[1] == Xn

    # The cameraman gives about 29500 edgelets (hundreds of ties along the gradient, decided by rounding)
    X, dir, gradmag = extractedgelets(testimage("cameraman.tif"))
    @test 20000 < length(X) < 35000
    @test length(dir) == length(gradmag) == length(X)
end
