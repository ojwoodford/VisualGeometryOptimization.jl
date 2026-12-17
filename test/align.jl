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
    spyramid, tpyramid = ImagePyramid(source), ImagePyramid(target) # Two levels each

    for normalize in (false, true), jacobian in (ForwardJacobian(), InverseJacobian(), ESMJacobian()), patches in (dense_patches(region, static(6)), dense_patches(region))
        alignment = PatchAlignment(spyramid, patches; jacobian, normalize)
        warp, result = align!(alignment, tpyramid, start)
        @test warp isa HomographyWarp{Float64}
        @test warp.mat[3, 3] == 1
        @test cornererror(warp) < 0.05 # Bilinear sampling leaves the minimum about 0.01 to 0.02 pixels away
        @test 0 < result.niterations <= 100
        @test result.bestcost <= result.startcost
        # A reused alignment gives the same result as a fresh one, whatever it was run from before
        align!(alignment, spyramid, HomographyWarp())
        warpagain, again = align!(alignment, tpyramid, start)
        warpfresh, fresh = align!(PatchAlignment(spyramid, patches; jacobian, normalize), tpyramid, start)
        @test warpagain == warp == warpfresh
        @test again.startcost == result.startcost == fresh.startcost
        @test again.bestcost == result.bestcost == fresh.bestcost
        @test again.niterations == result.niterations == fresh.niterations
    end

    # align: the one-call form; a lower warp; one patch given as a matrix
    warp, _ = align(source, target, dense_patches(region), start; jacobian = ESMJacobian())
    @test cornererror(warp) < 0.05
    T = SMatrix{3, 3}(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 2.3, -1.7, 1.0)
    shifted = Image([f(c - 2.3, r + 1.7) for r in 1:120, c in 1:160], 0.0, 0.0, 1.0; fill = -100)
    warp, _ = align(source, shifted, dense_patches(region, static(4)), TranslationWarp(); normalize = true)
    @test warp isa TranslationWarp{Float64}
    @test warp.mat ≈ T atol = 0.02
    @test_throws ArgumentError PatchAlignment(spyramid, SMatrix{2, 4, Float64, 8}[])
    # One alignment against several targets in turn: each gives what a fresh alignment to that target gives
    for normalize in (false, true)
        alignment = PatchAlignment(ImagePyramid([source]), dense_patches(region, static(6)); warp = TranslationWarp(), normalize)
        for tgt in (shifted, source, shifted)
            warp, result = align!(alignment, ImagePyramid([tgt]), TranslationWarp())
            warpfresh, fresh = align(source, tgt, dense_patches(region, static(6)), TranslationWarp(); normalize)
            @test warp == warpfresh
            @test result.bestcost == fresh.bestcost
        end
    end
    # A target of another image type than the source's
    alignment = PatchAlignment(spyramid, dense_patches(region, static(6)))
    @test_throws ArgumentError align!(alignment, ImagePyramid(Image(rand(Float32, 120, 160), 0.0, 0.0, 1.0)), start)

    # Patches of pyramid level 2 sample level 2 of the source and of each target: as an alignment of those levels alone
    for normalize in (false, true)
        alignment = PatchAlignment(spyramid, dense_patches(region, static(6)); level = 2, normalize)
        warp, result = align!(alignment, tpyramid, start)
        warplevel, resultlevel = align(spyramid.level[2], tpyramid.level[2], dense_patches(region, static(6)), start; normalize)
        @test warp == warplevel
        @test result.bestcost == resultlevel.bestcost
        @test cornererror(warp) < cornererror(start) / 4
        # A target without that level
        @test_throws ArgumentError align!(alignment, ImagePyramid([target]), start)
    end
    @test_throws ArgumentError PatchAlignment(spyramid, dense_patches(region, static(6)); level = 3)
    # The optimizer options given whole replace the stopping keywords
    options = VisualGeometryOptimization.OptimizationOptions(; iterator = :dogleg, maxiters = 2)
    _, result = align(source, target, dense_patches(region, static(6)), start; options, maxiters = 50)
    @test result.niterations <= 2
end
