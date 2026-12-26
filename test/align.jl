using VisualGeometryOptimization, OptimizationVariableInterface, StaticArrays, Static, LinearAlgebra, Test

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

    # SSD, from the same start
    for jacobian in (ForwardJacobian(), ESMJacobian()), patches in (regionblocks(region, static(6)), regionpoints(region))
        @test cornererror(align(source, target, patches, start; jacobian, metric = SSDMetric())[1]) < 0.05
    end
    for normalize in (false, true), jacobian in (ForwardJacobian(), InverseJacobian(), ESMJacobian()), patches in (regionblocks(region, static(6)), regionpoints(region))
        alignment = PatchAlignment(source, patches; jacobian, normalize)
        warp, result = align!(alignment, tpyramid, start)
        @test warp isa HomographyWarp{Float64}
        @test warp.mat[3, 3] == 1
        @test cornererror(warp) < 0.05 # Bilinear sampling leaves the minimum about 0.01 to 0.02 pixels away
        @test 0 < result.niterations <= 100
        @test result.bestcost <= result.startcost
        # A reused alignment gives the same result as a fresh one, whatever it was run from before
        align!(alignment, spyramid, HomographyWarp())
        warpagain, again = align!(alignment, tpyramid, start)
        warpfresh, fresh = align!(PatchAlignment(source, patches; jacobian, normalize), tpyramid, start)
        @test warpagain == warp == warpfresh
        @test again.startcost == result.startcost == fresh.startcost
        @test again.bestcost == result.bestcost == fresh.bestcost
        @test again.niterations == result.niterations == fresh.niterations
    end

    # align: the one-call form; a lower warp; one patch
    warp, _ = align(source, target, regionpoints(region), start; jacobian = ESMJacobian())
    @test cornererror(warp) < 0.05
    T = SMatrix{3, 3}(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 2.3, -1.7, 1.0)
    shifted = Image([f(c - 2.3, r + 1.7) for r in 1:120, c in 1:160], 0.0, 0.0, 1.0; fill = -100)
    warp, _ = align(source, shifted, regionblocks(region, static(4)), TranslationWarp(); normalize = true)
    @test warp isa TranslationWarp{Float64}
    @test warp.mat ≈ T atol = 0.02
    @test_throws ArgumentError PatchAlignment(source, SMatrix{2, 4, Float64, 8}[])
    # One alignment against several targets in turn: each gives what a fresh alignment to that target gives
    for normalize in (false, true)
        alignment = PatchAlignment(source, regionblocks(region, static(6)); warp = TranslationWarp(), normalize)
        for tgt in (shifted, source, shifted)
            warp, result = align!(alignment, ImagePyramid(tgt; nlevels = 1), TranslationWarp())
            warpfresh, fresh = align(source, tgt, regionblocks(region, static(6)), TranslationWarp(); normalize)
            @test warp == warpfresh
            @test result.bestcost == fresh.bestcost
        end
    end
    # With the inverse Jacobian the Hessian is formed once per solve: afresh in each, whatever the alignment was run on before
    for patches in (regionblocks(region, static(6)), regionpoints(region)), metric in (NCCMetric(), SSDMetric())
        alignment = PatchAlignment(source, patches; jacobian = InverseJacobian(), metric)
        @test alignment.workspace.setup.obj.constanthessian === static(true)
        for tgt in (target, source, target)
            warp, result = align!(alignment, ImagePyramid(tgt), start)
            warpfresh, fresh = align!(PatchAlignment(source, patches; jacobian = InverseJacobian(), metric), ImagePyramid(tgt), start)
            @test warp == warpfresh
            @test result.bestcost == fresh.bestcost && result.niterations == fresh.niterations
        end
    end
    @test PatchAlignment(source, regionpoints(region)).workspace.setup.obj.constanthessian === static(false)
    # A target of another image type than the source's
    alignment = PatchAlignment(source, regionblocks(region, static(6)))
    @test_throws ArgumentError align!(alignment, ImagePyramid(Image(rand(Float32, 120, 160), 0.0, 0.0, 1.0)), start)

    # Patches of pyramid level 2, of the source's level 2, sample level 2 of each target: as an alignment of that level alone
    for normalize in (false, true)
        alignment = PatchAlignment(spyramid[2], regionblocks(region, static(6)); normalize)
        warp, result = align!(alignment, tpyramid, start)
        warplevel, resultlevel = align(spyramid[2], tpyramid[2], regionblocks(region, static(6)), start; normalize)
        @test warp == warplevel
        @test result.bestcost == resultlevel.bestcost
        @test cornererror(warp) < cornererror(start) / 4
        # A target without that level: the closest it has, whether or not the level is selected by the warp
        @test cornererror(align!(alignment, ImagePyramid(target; nlevels = 1), start)[1]) < cornererror(start) / 4
        fixed = PatchAlignment(spyramid[2], regionblocks(region, static(6)); normalize, selectlevel = false)
        @test align!(fixed, tpyramid, start)[1] == warp
        @test cornererror(align!(fixed, ImagePyramid(target; nlevels = 1), start)[1]) < cornererror(start) / 4
    end
    # A start of another element type or kind of warp
    alignment = PatchAlignment(source, regionblocks(region, static(6)); warp = AffineWarp(SMatrix{3, 3, Float32}(I)))
    warp, _ = align!(alignment, tpyramid, AffineWarp(SMatrix{3, 3, Float32}(I)))
    @test warp isa AffineWarp{Float64}
    @test warp == align!(alignment, tpyramid, AffineWarp())[1]
    @test_throws ArgumentError align!(alignment, tpyramid, start)
    # The optimizer options
    options = VisualGeometryOptimization.OptimizationOptions(; iterator = :dogleg, maxiters = 2)
    _, result = align(source, target, regionblocks(region, static(6)), start; options)
    @test result.niterations <= 2
end

@testset "align! to scaled targets" begin
    # A texture with detail up to a few pixels' wavelength, integrated over a target's pixels by averaging 8 x 8 samples of
    # each, and a target that shows it scaled by `scale`
    waves = [(cos(a), sin(a), 2pi / l, 3.1a) for (a, l) in ((0.3, 3.1), (1.2, 3.7), (2.1, 4.3), (2.8, 5.9), (0.8, 9.0), (1.7, 14.0), (2.5, 23.0), (0.1, 37.0))]
    texture(x, y) = 128 + 12 * sum(w -> sin(w[3] * (w[1] * x + w[2] * y) + w[4]), waves)
    offsets = ((1:8) .- 4.5) ./ 8
    render(H, h, w) = Image([sum(begin p = transform(H, SVector(c + dx, r + dy)); texture(p[1], p[2]) end for dx in offsets, dy in offsets) / 64 for r in 1:h, c in 1:w], 0.0, 0.0, 1.0; fill = 128)
    source = render(HomographyWarp(), 256, 256)
    region = SVector(60, 60, 157, 157)
    corners = (SVector(60.0, 60.0), SVector(157.0, 60.0), SVector(60.0, 157.0), SVector(157.0, 157.0))
    for scale in (0.5, 1.0, 2.0)
        s, c = scale .* sincos(0.3)
        truth = HomographyWarp(SMatrix{3, 3}(c, s, 0.0, -s, c, 0.0, 120.0 * scale, 20.0 * scale, 1.0))
        n = round(Int, 256 * scale) + 100
        target = ImagePyramid(render(HomographyWarp(inv(truth.mat)), n, n))
        cornererror(W) = maximum(x -> norm(transform(W, x) - transform(truth, x)), corners) / scale # In source pixels
        start = update(truth, [0.5, -0.4, 0.003, 0.002, -0.002, 0.001, 0.0, 0.0])
        errors, costs = map((true, false)) do selectlevel
            warp, result = align!(PatchAlignment(source, regionblocks(region, static(6)); selectlevel), target, start)
            return cornererror(warp), result.bestcost
        end |> r -> (first.(r), last.(r))
        @test errors[1] < 0.1
        # Magnified, the target is sampled without aliasing on level 2, so it matches better there than on the patches' level.
        # Otherwise the patches' level, 1, is the one selected: the closest, or the finest there is
        scale > 1 ? (@test costs[1] < costs[2] / 2 && errors[1] < errors[2]) : (@test costs[1] == costs[2])
    end
end
