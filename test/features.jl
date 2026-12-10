using VisualGeometryOptimization, Test, TestImages, Random

# Brute-force reference for compute_order, without the stopping radius
function compute_order_reference(X, W, n)
    order = [findmax(abs, W)[2]]
    while length(order) < min(n, size(X, 2))
        score = [minimum(sum(abs2, X[:, k] - X[:, i]) for i in order) * W[k]^2 for k in axes(X, 2)]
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
    # compute_order
    X = rand(2, 50)
    W = rand(50)
    order = compute_order(X, W, 10)
    @test length(order) == 10
    @test allunique(order)
    @test order[1] == argmax(W)
    @test order == compute_order_reference(X, W, 10)
    @test compute_order(X, W, 100) == compute_order_reference(X, W, 100)
    @test compute_order(X, W, 0) == Int[]
    @test compute_order(X[:, 1:1], W[1:1], 5) == [1]
    # Stops at the first point that would be closer than the radius to a chosen point
    X = [0.0 10.0 0.5 20.0; 0.0 0.0 0.0 0.0]
    W = [4.0, 3.0, 2.0, 1.0]
    @test compute_order(X, W, 4) == [1, 2, 4, 3]
    @test compute_order(X, W, 4; radius=1.0) == [1, 2, 4]
    # Coincident points are not chosen twice
    @test compute_order([0.0 0.0 1.0; 0.0 0.0 0.0], [1.0, 1.0, 1.0], 3) == [1, 3]
    @test_throws DimensionMismatch compute_order(rand(2, 3), rand(4), 2)
    # It allocates only its output and one buffer, however many points it chooses
    X = rand(2, 500)
    W = rand(500)
    compute_order(X, W, 100)
    @test (@allocations compute_order(X, W, 100)) == (@allocations compute_order(X, W, 10)) <= 6

    # extract_edgelets: positions and directions on straight edges
    for θ in (0.0, 30.0, 45.0, 120.0, 200.0), offset in (0.0, 0.3, 0.7)
        normal = (cosd(θ), sind(θ))
        X, dir, gradmag = extract_edgelets(edgeimage(normal, offset))
        inner = [all(20 .< X[:, k] .< 45) for k in axes(X, 2)]
        @test count(inner) >= 8
        # Positions are on the edge, to within 0.15 pixels
        dist = (X[1, inner] .- 32.5) .* normal[1] .+ (X[2, inner] .- 32.5) .* normal[2] .- offset
        @test maximum(abs, dist) < 0.15
        # Directions are unit gradients, pointing towards the bright side
        @test all(k -> isapprox(sqrt(dir[1, k]^2 + dir[2, k]^2), 1.0), axes(dir, 2))
        @test all(k -> dir[1, k] * normal[1] + dir[2, k] * normal[2] > 0.95, findall(inner))
        @test all(>(1/255), gradmag)
    end
    # Edgelets are at least the suppression radius apart
    X, _, _ = extract_edgelets(edgeimage((cosd(30.0), sind(30.0)), 0.3))
    pixels = round.(Int, X)
    @test all(sum(abs2, pixels[:, i] - pixels[:, j]) > 1.5^2 for i in axes(X, 2) for j in 1:i-1)

    # The mask restricts the edgelets, and is not modified
    im = edgeimage((1.0, 0.0), 0.3)
    mask = trues(size(im))
    mask[:, 33:end] .= false
    X, _, _ = extract_edgelets(im; mask)
    @test all(X[1, :] .< 33.5)
    @test count(mask) == 64 * 32
    X, _, _ = extract_edgelets(im; mask=falses(size(im)))
    @test isempty(X)
    @test_throws DimensionMismatch extract_edgelets(im; mask=trues(3, 3))
    # Nothing within 6 pixels of the border, and nothing in a flat image
    X, _, _ = extract_edgelets(rand(MersenneTwister(1), 40, 50))
    @test all(6.5 .< X[1, :] .< 50 - 5.5) && all(6.5 .< X[2, :] .< 40 - 5.5)
    @test isempty(extract_edgelets(fill(0.5, 40, 50))[1])

    # On the cameraman, MATLAB's extract_edgelets (image-align 9262510, default settings, Gaussian gradients) finds
    # 21854 edgelets more than 6 pixels from the border; with Bickley gradients this implementation finds 29462
    X, dir, gradmag = extract_edgelets(testimage("cameraman.tif"))
    @test 20000 < size(X, 2) < 35000
    @test size(dir) == size(X) && length(gradmag) == size(X, 2)
end
