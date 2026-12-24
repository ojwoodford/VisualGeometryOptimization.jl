using VisualGeometryOptimization, OptimizationVariableInterface, Static, StaticArrays, LinearAlgebra, Test

# Bytes allocated by transform, after warm-up: measured inside a function, so the testset's variables (untyped on Julia
# 1.10) do not make the call dynamic and box its result
transformallocations(H, x) = (transform(H, x); @allocated transform(H, x))

@testset "warp.jl" begin
    # Test projective warp definition
    warp = HomographyWarp()
    @test nvars(warp) == static(8)
    @test nvars(TranslationWarp()) == static(2)
    @test nvars(ShiftRotateScaleWarp()) == static(4)
    @test nvars(AffineWarp()) == static(6)

    # The update's generators, term by term against known matrices (column-major) for this v and warps of
    # 2, 4, 6 and 8 parameters
    v = [0.11, -0.07, 0.05, 0.03, -0.02, 0.04, 0.006, -0.008]
    expected = Dict(2 => [1, 0, 0, 0, 1, 0, 0.11, -0.070000000000000007, 1],
                  4 => [1.03, 0.050000000000000003, 0, -0.050000000000000003, 1.03, 0, 0.11, -0.070000000000000007, 0.93999999999999995],
                  6 => [1.01, 0.089999999999999997, 0, -0.010000000000000002, 1.05, 0, 0.11, -0.070000000000000007, 0.93999999999999995],
                  8 => [1.01, 0.089999999999999997, 0.0060000000000000001, -0.010000000000000002, 1.05, -0.0080000000000000002, 0.11, -0.070000000000000007, 0.93999999999999995])
    for W in (TranslationWarp, ShiftRotateScaleWarp, AffineWarp, HomographyWarp)
        n = Int(nvars(W()))
        @test vec(update(W(), v[1:n]).mat) ≈ expected[n] atol=1e-15
        # Right composition, with an offset into the update vector
        A = W(SMatrix{3, 3}(1.1, 0.2, 0.001, -0.1, 0.9, 0.002, 5.0, -3.0, 1.0))
        @test update(A, [0.0; v[1:n]], 2).mat ≈ A.mat * reshape(expected[n], 3, 3)
    end

    @test HomographyWarp([1.0 2 3; 4 5 6; 7 8 9]) === HomographyWarp(SMatrix{3, 3}(1.0, 4, 7, 2, 5, 8, 3, 6, 9))
    @test_throws DimensionMismatch AffineWarp(rand(2, 3))

    H33 = SMatrix{3, 3}(1.1, 0.2, 0.001, -0.1, 0.9, 0.002, 5.0, -3.0, 1.0)
    # homographyupdate inverts the homography's update, exactly, at any scale of a matrix whose trace is kept
    @test VisualGeometryOptimization.homographyupdate(update(HomographyWarp(), v).mat) ≈ v

    # and with a number of parameters, the update of the warp that has them
    for W in (TranslationWarp, ShiftRotateScaleWarp, AffineWarp, HomographyWarp)
        n = nvars(W())
        @test VisualGeometryOptimization.homographyupdate(update(W(), v[1:dynamic(n)]).mat, n) ≈ v[1:dynamic(n)]
        @test VisualGeometryOptimization.castwarp(W(), H33) === W(H33)
    end

    # Test transform function, against the definition, for points as columns, homogeneous columns and single points
    H = update(warp, [0.4, 0.1, 0.2, 0.01, 0.02, 0.03, -0.01, 0.04, 0.05, 0.7], 2)
    coords = SMatrix{2, 3, Float64, 6}(1.0, 2.0, 1.0, 3.0, 4.0, 1.0)
    gt = hcat([(H.mat * [p; 1])[1:2] / (H.mat * [p; 1])[3] for p in eachcol(coords)]...)
    @test transform(H, coords) ≈ gt
    @test transform(H, SMatrix{3, 3, Float64, 9}(1.0, 2.0, 1.0, 1.0, 3.0, 1.0, 2.0, 0.5, 0.5)) ≈ gt
    @test transform(H, SVector(1.0, 3.0)) ≈ gt[:, 2]
    @test transform(H, SVector(1.0, 3.0)) isa SVector{2, Float64}

    @test transform(H, [SVector(1.0, 2.0), SVector(1.0, 3.0)]) ≈ [gt[:, 1], gt[:, 2]]
    @test transform(H, SVector(SVector(1.0, 2.0), SVector(1.0, 3.0))) isa SVector{2, SVector{2, Float64}}

    # transform allocates nothing
    transform(H, coords); transform(H, coords[:, 1])
    @test transformallocations(H, coords) == 0
    @test transformallocations(H, SVector(1.0, 3.0)) == 0

    # The four-point homography: maps each corner of a region to its perturbed position
    X = SMatrix{2, 4}(101.0, 201.0, 101.0, 250.0, 150.0, 250.0, 150.0, 201.0)
    D = SMatrix{2, 4}(0.3, -0.8, 1.1, 0.2, -0.5, 0.7, 0.4, -0.9) * 7
    Hp = fourpointhomography(X, X + D)
    @test Hp isa SMatrix{3, 3, Float64, 9}
    @test Hp[3, 3] == 1
    for i in 1:4
        @test transform(HomographyWarp(Hp), X[:, i]) ≈ X[:, i] + D[:, i]
    end
    @test fourpointhomography(X, X) ≈ I(3) # No perturbation: the identity
    # A known homography is recovered
    Hk = H.mat / H.mat[3, 3]
    @test fourpointhomography(X, transform(H, X)) ≈ Hk
    @test fourpointhomography(Matrix(X), Matrix(transform(H, X))) ≈ Hk
    @test fourpointhomography([X[:, i] for i in 1:4], [transform(H, X[:, i]) for i in 1:4]) ≈ Hk
    @test_throws DimensionMismatch fourpointhomography([X[:, i] for i in 1:3], [X[:, i] for i in 1:3])
    @test_throws DimensionMismatch fourpointhomography(X[:, 1:3], X[:, 1:3])
end

@testset "samplespacing" begin
    samplespacing = VisualGeometryOptimization.samplespacing
    x = SVector(12.0, -7.0)
    # A shift, rotation and scale: the scale, whatever the rotation
    for scale in (0.3, 1.0, 2.5), angle in (0.0, 0.4, pi / 4, 2.0)
        s, c = scale .* sincos(angle)
        @test samplespacing(ShiftRotateScaleWarp(SMatrix{3, 3}(c, s, 0.0, -s, c, 0.0, 5.0, 3.0, 1.0)), x) ≈ scale
    end
    # Foreshortened: that of the direction least compressed
    @test samplespacing(AffineWarp(SMatrix{3, 3}(0.2, 0.0, 0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 1.0)), x) ≈ 0.9
    # A homography: finite differences, at any scale of its matrix
    H = SMatrix{3, 3}(1.2, 0.1, 1e-3, -0.3, 0.8, -2e-3, 2.3, -1.7, 1.0)
    W = HomographyWarp(H)
    fd(e) = norm(transform(W, x + 1e-5 * e) - transform(W, x - 1e-5 * e)) / 2e-5
    @test samplespacing(W, x) ≈ max(fd(SVector(1, 0)), fd(SVector(0, 1))) rtol=1e-6
    @test samplespacing(HomographyWarp(-3 * H), x) ≈ samplespacing(W, x)
end
