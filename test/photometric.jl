using VisualGeometryOptimization, NLLSModel, SecondOrderOptimization, OptimizationVariableInterface, StaticArrays, Static, ForwardDiff, LinearAlgebra, Test

# Bytes allocated by a call, after warm-up. A function at file scope, specialized on the function and every argument
# (F, N): as a closure in the testset, with plain varargs, Julia 1.10 calls `f` dynamically and boxes its result
allocations(f::F, args::Vararg{Any, N}) where {F, N} = (f(args...); @allocated f(args...))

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

    for (name, points) in (("static", dense_patches(region, static(6))[11]), ("edgelet", edgelet_patch(SVector(70.2, 50.6), SVector(0.6, 0.8))), ("dynamic", dense_patches(region)))
        @testset "$name" begin
            res = NCCPatchResidual(source, points, source, 1)
            N = size(points, 2)
            @test nres(res) == N
            @test (nres(res) isa StaticInt) == (points isa StaticMatrix)
            @test ndeps(res) == static(1)
            @test varindices(res) == SVector(1)
            @test vartypes(typeof(res)) == Tuple{typeof(W)}
            @test VisualGeometryOptimization.costvariables(res, [W]) == (W,)
            @test robustkernel(res) === NoRobust()

            # The source samples are normalized: zero mean and unit norm
            @test abs(sum(res.patch.source)) < 1e-12
            @test sum(abs2, res.patch.source) ≈ 1
            # The same patch against another target: no copy of the patch, and the residual of a residual built whole
            other = Image(reverse(im; dims = 2), 0.0, 0.0, 1.0; fill = -100)
            res2 = NCCPatchResidual(res.patch, other)
            @test res2.patch === res.patch
            @test collect(computeresidual(res2, W)) ≈ collect(computeresidual(NCCPatchResidual(source, points, other, 1), W))
            # A patch of pyramid level 2 samples level 2 of a source and a target pyramid
            pyramid = ImagePyramid(source)
            r2 = collect(computeresidual(NCCPatchResidual(NCCPatch(pyramid.level[2], points; level = 2), pyramid), W))
            @test r2 ≈ collect(computeresidual(NCCPatchResidual(pyramid.level[2], points, pyramid.level[2], 1), W))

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

    # The inverse and ESM Jacobians
    for points in (dense_patches(region, static(6))[11], dense_patches(region))
        res = NCCPatchResidual(source, points, source, 1)
        resinv = NCCPatchResidual(source, points, source, 1; jacobian = InverseJacobian())
        resesm = NCCPatchResidual(source, points, source, 1; jacobian = ESMJacobian())
        # Inverse: the Jacobian of the normalized source at the identity, whatever the warp
        Jsrc = ForwardDiff.jacobian(d -> computeresidual(res, update(HomographyWarp(), d)), zeros(8))
        r, J = copy.(computeresjac(static(1), resinv, W))
        @test J ≈ Jsrc
        @test r ≈ copy(computeresidual(res, W))
        # ESM: the mean of the forward and inverse ones
        Jfwd = copy(computeresjac(static(1), res, W)[2])
        r, J = copy.(computeresjac(static(1), resesm, W))
        @test J ≈ (Jfwd + Jsrc) / 2
        @test r ≈ copy(computeresidual(res, W))
        # At the solution on identical images (the identity), all three agree
        @test copy(computeresjac(static(1), res, HomographyWarp())[2]) ≈ copy(computeresjac(static(1), resinv, HomographyWarp())[2])
        @test copy(computeresjac(static(1), resesm, HomographyWarp())[2]) ≈ Jsrc
        @test allocations(computeresjac, static(1), resinv, W) == 0
        @test allocations(computeresjac, static(1), resesm, W) == 0
    end

    # Each converges on a synthetic translation, from the identity: the target is the source function shifted by t
    f(x, y) = 128 + 60 * sin(x / 7) * cos(y / 5) + 30 * sin((x + y) / 11)
    t = SVector(2.3, -1.7)
    target = Image([f(c - t[1], r - t[2]) for r in 1:120, c in 1:160], 0.0, 0.0, 1.0; fill = -100)
    source = Image([f(c, r) for r in 1:120, c in 1:160], 0.0, 0.0, 1.0; fill = -100)
    for jacobian in (ForwardJacobian(), InverseJacobian(), ESMJacobian()), points in (dense_patches(region, static(6)), [dense_patches(region)])
        model = Model(HomographyWarp{Float64}, eltype(map(p -> NCCPatchResidual(source, p, target, 1; jacobian), points)))
        addvariable!(model, HomographyWarp())
        for p in points
            addcost!(model, NCCPatchResidual(source, p, target, 1; jacobian))
        end
        optimize!(model, OptimizationOptions(iterator = :dogleg, maxiters = 100); numthreads = 1)
        # The region's corners land within 0.05 pixels of their translation (bilinear sampling of the shifted function
        # leaves the minimum about 0.01 pixels from it)
        corners = (SVector(40.0, 30.0), SVector(40.0, 79.0), SVector(89.0, 79.0), SVector(89.0, 30.0))
        @test maximum(c -> norm(transform(model.variables[1], c) - (c + t)), corners) < 0.05
    end

    # Another warp type: the variable's type and the Jacobian's width follow it
    res = NCCPatchResidual(source, dense_patches(region, static(4))[5], source, 2; warp = AffineWarp())
    @test VisualGeometryOptimization.costvariables(res, [HomographyWarp(), AffineWarp()]) == (AffineWarp(),)
    A = update(AffineWarp(), [0.5, 0.2, 0.01, 0.02, -0.01, 0.01])
    r, J = computeresjac(static(1), res, A)
    @test size(J) == (16, 6)
    @test J ≈ ForwardDiff.jacobian(d -> computeresidual(res, update(A, d)), zeros(6))
end
