using VisualGeometryOptimization, NLLSModel, OptimizationVariableInterface, StaticArrays, Static, ForwardDiff, LinearAlgebra, Test

@testset "photometric.jl" begin
    # A smooth image on a 0-255 scale, and a generic warp
    im = [128 + 60 * sin(c / 7) * cos(r / 5) + 30 * sin((r + c) / 11) for r in 1:120, c in 1:160]
    source = Image(im, 0.0, 0.0, 1.0; fill = -100)
    W = update(HomographyWarp(), [1.3, -0.8, 0.02, 0.01, -0.015, 0.01, 1e-4, -2e-4])
    region = SVector(40, 30, 89, 79)

    # Central finite differences of the residual in the warp's update, with steps that move the points by about 1e-4
    # pixels (the translation parameters by 1e-4, the others by 1e-4 / 60, and the projective ones by 1e-4 / 60^2)
    function finitediff(res, warp)
        h = [1e-4, 1e-4, 2e-6, 2e-6, 2e-6, 2e-6, 3e-8, 3e-8]
        return hcat([(copy(computeresidual(res, update(warp, h .* (1:8 .== j)))) - copy(computeresidual(res, update(warp, -h .* (1:8 .== j))))) / (2 * h[j]) for j in 1:8]...)
    end
    # Bytes allocated by a call, after warm-up
    allocations(f, args...) = (f(args...); @allocated f(args...))

    for (name, points) in (("static", dense_patches(region, static(6))[11]), ("edgelet", edgelet_patch(SVector(70.2, 50.6), SVector(0.6, 0.8))), ("dynamic", dense_patches(region)))
        @testset "$name" begin
            res = NCCPatchResidual(source, points, source, 1)
            N = size(points, 2)
            @test nres(res) == N
            @test (nres(res) isa StaticInt) == (points isa StaticMatrix)
            @test ndeps(res) == static(1)
            @test varindices(res) == SVector(1)
            @test getvars(res, [W]) == (W,)
            @test robustkernel(res) === NoRobust()

            # The source samples are normalized: zero mean and unit norm
            @test abs(sum(res.source)) < 1e-12
            @test sum(abs2, res.source) ≈ 1

            # Zero residual at the identity on the same image
            @test maximum(abs, computeresidual(res, HomographyWarp())) < 1e-12

            # At a generic warp: the residual of computeresjac is computeresidual's, its Jacobian matches ForwardDiff (on
            # computeresidual) and finite differences
            r, J = copy.(computeresjac(static(1), res, W)) # A dynamic residual returns its own buffers
            @test size(J) == (N, 8)
            @test collect(r) ≈ collect(computeresidual(res, W))
            @test norm(r) > 0.01
            Jad = ForwardDiff.jacobian(d -> computeresidual(res, update(W, d)), zeros(8))
            @test J ≈ Jad
            @test norm(J - finitediff(res, W)) < 1e-4 * norm(J)

            # No allocation per evaluation after warm-up
            @test allocations(computeresidual, res, W) == 0
            @test allocations(computeresjac, static(1), res, W) == 0

            # A patch wholly out of bounds: a finite residual and a zero Jacobian
            far = HomographyWarp(SMatrix{3, 3}(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1000.0, 0.0, 1.0))
            r, J = computeresjac(static(1), res, far)
            @test all(isfinite, r)
            @test all(iszero, J)
            @test sum(abs2, r) ≈ 1 # The source patch, against zero

            # A robust kernel
            @test robustkernel(NCCPatchResidual(source, points, source, 1; kernel = GemanMcclureKernel(0.5))) === GemanMcclureKernel(0.5)
        end
    end

    # Another warp type: the variable's type and the Jacobian's width follow it
    res = NCCPatchResidual(source, dense_patches(region, static(4))[5], source, 2; warp = AffineWarp())
    @test getvars(res, [HomographyWarp(), AffineWarp()]) == (AffineWarp(),)
    A = update(AffineWarp(), [0.5, 0.2, 0.01, 0.02, -0.01, 0.01])
    r, J = computeresjac(static(1), res, A)
    @test size(J) == (16, 6)
    @test J ≈ ForwardDiff.jacobian(d -> computeresidual(res, update(A, d)), zeros(6))
end
