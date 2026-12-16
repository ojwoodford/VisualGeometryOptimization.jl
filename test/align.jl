using VisualGeometryOptimization, StaticArrays, Static, LinearAlgebra, Test

@testset "align.jl" begin
    # A smooth source image, and a target that is it warped by a known homography Ht (source to target)
    f(x, y) = 128 + 60 * sin(x / 7) * cos(y / 5) + 30 * sin((x + y) / 11)
    Ht = SMatrix{3, 3}(1.02, 0.01, 1e-5, -0.02, 0.98, -2e-5, 2.3, -1.7, 1.0)
    function g(c, r)
        p = Ht \ SVector(c, r, 1.0)
        return f(p[1] / p[3], p[2] / p[3])
    end
    source = Image([f(c, r) for r in 1:120, c in 1:160], 0.0, 0.0, 1.0; fill = -100)
    target = Image([g(c, r) for r in 1:120, c in 1:160], 0.0, 0.0, 1.0; fill = -100)
    region = SVector(40, 30, 89, 79)
    corners = SMatrix{2, 4}(40.0, 30.0, 40.0, 79.0, 89.0, 79.0, 89.0, 30.0)
    cornererror(W) = maximum(i -> norm(transform(W, corners[:, i]) - transform(HomographyWarp(Ht), corners[:, i])), 1:4)
    D = SMatrix{2, 4}(0.3, -0.8, 1.1, 0.2, -0.5, 0.7, 0.4, -0.9) # Corner offsets, mean length about 1
    start = HomographyWarp(Ht * fourpointhomography(corners, corners + 4 * D))
    @test cornererror(start) > 4

    for normalize in (false, true), jacobian in (ForwardJacobian(), InverseJacobian(), ESMJacobian()), patches in (dense_patches(region, static(6)), dense_patches(region))
        alignment = PatchAlignment(source, target, patches; jacobian, normalize)
        result = align!(alignment, start; storecosts = true)
        @test result isa AlignmentResult{HomographyWarp{Float64}}
        @test result.warp.mat[3, 3] == 1
        @test cornererror(result.warp) < 0.05 # Bilinear sampling leaves the minimum about 0.01 to 0.02 pixels away
        @test 0 < result.iterations <= 100
        @test length(result.costs) == result.iterations
        @test result.cost <= result.startcost
        @test result.cost == minimum([result.startcost; result.costs])
        @test result.time > 0
        # A reused alignment gives the same result as a fresh one, whatever it was run from before
        align!(alignment, HomographyWarp())
        again = align!(alignment, start; storecosts = true)
        fresh = align!(PatchAlignment(source, target, patches; jacobian, normalize), start; storecosts = true)
        @test again.warp == result.warp == fresh.warp
        @test again.costs == result.costs == fresh.costs
        # Without storecosts (the default) the costs are not recorded, and the result is the same, to rounding: with no
        # callback NLLSModel accumulates a static system in values, which can round differently (1e-14 measured)
        quiet = align!(alignment, start)
        @test isempty(quiet.costs)
        @test quiet.warp.mat ≈ result.warp.mat rtol = 1e-10
        @test quiet.cost ≈ result.cost rtol = 1e-8
        @test quiet.iterations == result.iterations
    end

    # align: the one-call form; a lower warp; one patch given as a matrix
    result = align(source, target, dense_patches(region), start; jacobian = ESMJacobian())
    @test cornererror(result.warp) < 0.05
    T = SMatrix{3, 3}(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 2.3, -1.7, 1.0)
    shifted = Image([f(c - 2.3, r + 1.7) for r in 1:120, c in 1:160], 0.0, 0.0, 1.0; fill = -100)
    result = align(source, shifted, dense_patches(region, static(4)), TranslationWarp(); normalize = true)
    @test result.warp isa TranslationWarp{Float64}
    @test result.warp.mat ≈ T atol = 0.02
    @test_throws ArgumentError PatchAlignment(source, target, SMatrix{2, 4, Float64, 8}[])
    # The optimizer options given whole replace the stopping keywords
    options = VisualGeometryOptimization.OptimizationOptions(; iterator = :dogleg, maxiters = 2)
    result = align(source, target, dense_patches(region, static(6)), start; options, maxiters = 50, storecosts = true)
    @test result.iterations <= 2 && length(result.costs) == result.iterations
end
