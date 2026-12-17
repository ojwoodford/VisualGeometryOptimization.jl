using VisualGeometryOptimization, StaticArrays, Static, Test

@testset "layouts.jl" begin
    # Dense: a 49 x 49-pixel region (x2 - x1 = 49) holds the 48 x 48 grid of pixel corners inside pixels x1 to x2 - 1
    region = SVector(101, 201, 150, 250)
    X = dense_patches(region)
    @test X isa Matrix{Float64}
    @test size(X) == (2, 48 * 48)
    @test X[:, 1] == [101.5, 201.5] # Between pixels 101 and 102, rows 201 and 202
    @test X[:, 2] == [101.5, 202.5] # y varies fastest
    @test X[:, 49] == [102.5, 201.5]
    @test X[:, end] == [148.5, 248.5] # Between pixels 148 and 149 (= x2 - 1), the last pixel of the region
    @test sort(unique(X[1, :])) == collect(101.5:148.5)
    @test sort(unique(X[2, :])) == collect(201.5:248.5)
    # A rectangular region, drawn by hand: pixels 1 to 4 across, 1 to 3 down, so corners at x = 1.5:3.5, y = 1.5:2.5
    @test dense_patches(SVector(1, 1, 5, 4)) == [1.5 1.5 2.5 2.5 3.5 3.5; 1.5 2.5 1.5 2.5 1.5 2.5]

    # Blocks, in MATLAB's order (ncc_experiment.m's reshape and permute of the grid)
    for B in (2, 3, 4, 6, 8)
        P = dense_patches(region, static(B))
        @test P isa Vector{SMatrix{2, B * B, Float64, 2 * B * B}}
        @test length(P) == (48 ÷ B)^2
        nb = 48 ÷ B
        # MATLAB: reshape(permute(reshape(X, 2, B, nb, B, nb), [1 2 4 3 5]), 2, B * B, [])
        M = reshape(permutedims(reshape(X, 2, B, nb, B, nb), (1, 2, 4, 3, 5)), 2, B * B, :)
        @test all(P[k] == M[:, :, k] for k in eachindex(P))
    end
    @test dense_patches(SVector(1, 1, 6, 6), static(2))[2] == [1.5 1.5 2.5 2.5; 3.5 4.5 3.5 4.5] # The block below the first
    @test_throws ArgumentError dense_patches(region, static(5))
    @test_throws ArgumentError dense_patches(SVector(1, 1, 2, 5))

    # Edgelets: the offsets rotated to the gradient direction and scaled so a unit step is a pixel in x or y
    p = SVector(50.3, 60.7)
    @test edgelet_patch(p, SVector(0.0, 1.0)) ≈ EDGELET_OFFSETS .* SVector(-1, 1) .+ p # Gradient along +y: x across is -1 times row 1
    @test edgelet_patch(p, SVector(1.0, 0.0)) ≈ reverse(EDGELET_OFFSETS, dims=1) .+ p
    d = SVector(cosd(30), sind(30))
    P = edgelet_patch(p, d)
    @test P isa SMatrix{2, 16, Float64, 32}
    @test P[:, 1] ≈ p + 6 * d / cosd(30) # Along the gradient, scaled by 1 / max(|d|)
    @test P[:, 4] ≈ p + 0.5 * SVector(-d[2], d[1]) / cosd(30) + 1.5 * d / cosd(30)
    @test sort(collect(eachcol(edgelet_patch(p, -d)))) ≈ sort(collect(eachcol(P))) # Same points for either sign
    @test edgelet_patch(p, 3 * d) ≈ P # Only the direction matters

    # DSO: fixed offsets from the floored position
    Q = dso_patch(p)
    @test Q isa SMatrix{2, 8, Float64, 16}
    @test Q == [50.5 50.5 49.5 48.5 49.5 50.5 51.5 52.5; 60.5 58.5 59.5 60.5 61.5 62.5 61.5 60.5]
end
