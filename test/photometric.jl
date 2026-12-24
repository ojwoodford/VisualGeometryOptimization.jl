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

    for (name, points) in (("static", regionblocks(region, static(6))[11]), ("edgelet", edgeletpatch(SVector(70.2, 50.6), SVector(0.6, 0.8))), ("dynamic", regionpoints(region)))
        @testset "$name" begin
            res = PhotometricResidual(PhotometricPatch(source, points), source)
            N = points isa StaticMatrix ? size(points, 2) : length(points)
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
            res2 = PhotometricResidual(res.patch, other)
            @test res2.patch === res.patch
            @test collect(computeresidual(res2, W)) ≈ collect(computeresidual(PhotometricResidual(PhotometricPatch(source, points), other), W))
            # A patch of pyramid level 2 samples level 2 of a source and a target pyramid
            pyramid = ImagePyramid(source)
            r2 = collect(computeresidual(PhotometricResidual(PhotometricPatch(pyramid[2], points), pyramid), W))
            @test r2 ≈ collect(computeresidual(PhotometricResidual(PhotometricPatch(pyramid[2], points), pyramid[2]), W))

            # and it can be a function of another variable
            @test varindices(PhotometricResidual(res.patch, other, 3)) == SVector(3)
            @test_throws ArgumentError PhotometricResidual(res.patch, other, 0)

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
            @test robustkernel(PhotometricResidual(PhotometricPatch(source, points; kernel = GemanMcclureKernel(0.5)), source)) === GemanMcclureKernel(0.5)
        end
    end

    # The inverse and ESM Jacobians
    for points in (regionblocks(region, static(6))[11], regionpoints(region))
        res = PhotometricResidual(PhotometricPatch(source, points), source)
        resinv = PhotometricResidual(PhotometricPatch(source, points; jacobian = InverseJacobian()), source)
        resesm = PhotometricResidual(PhotometricPatch(source, points; jacobian = ESMJacobian()), source)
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
    for jacobian in (ForwardJacobian(), InverseJacobian(), ESMJacobian()), points in (regionblocks(region, static(6)), [regionpoints(region)])
        model = Model(HomographyWarp{Float64}, eltype(map(p -> PhotometricResidual(PhotometricPatch(source, p; jacobian), target), points)))
        addvariable!(model, HomographyWarp())
        for p in points
            addcost!(model, PhotometricResidual(PhotometricPatch(source, p; jacobian), target))
        end
        optimize!(model, OptimizationOptions(iterator = :dogleg, maxiters = 100); numthreads = 1)
        # The region's corners land within 0.05 pixels of their translation (bilinear sampling of the shifted function
        # leaves the minimum about 0.01 pixels from it)
        corners = (SVector(40.0, 30.0), SVector(40.0, 79.0), SVector(89.0, 79.0), SVector(89.0, 30.0))
        @test maximum(c -> norm(transform(model.variables[1], c) - (c + t)), corners) < 0.05
    end

    # SSD differs only in the normalization: its residual is the difference of the samples, whatever the Jacobian strategy
    for X in (regionblocks(region, static(6))[11], regionpoints(region)), jacobian in (ForwardJacobian(), InverseJacobian(), ESMJacobian())
        res = PhotometricResidual(PhotometricPatch(source, X; jacobian, metric = SSDMetric()), target)
        points = X isa StaticMatrix ? [X[:, i] for i in axes(X, 2)] : X
        r = [sample(target, transform(W, x)) - sample(source, x) for x in points]
        @test computeresidual(res, W) ≈ r
        J(img, V) = ForwardDiff.jacobian(d -> [sample(img, transform(update(V, d), x)) for x in points], zeros(8))
        Jfwd, Jsrc = J(target, W), J(source, HomographyWarp())
        r_, J_ = computeresjac(static(1), res, W)
        @test r_ ≈ r
        @test J_ ≈ (jacobian isa ForwardJacobian ? Jfwd : jacobian isa InverseJacobian ? Jsrc : (Jfwd + Jsrc) / 2)
        @test allocations(computeresidual, res, W) == 0
        @test allocations(computeresjac, static(1), res, W) == 0
    end

    # Another warp type: the variable's type and the Jacobian's width follow it
    res = PhotometricResidual(PhotometricPatch(source, regionblocks(region, static(4))[5]; warp = AffineWarp()), source, 2)
    @test VisualGeometryOptimization.costvariables(res, [HomographyWarp(), AffineWarp()]) == (AffineWarp(),)
    A = update(AffineWarp(), [0.5, 0.2, 0.01, 0.02, -0.01, 0.01])
    r, J = computeresjac(static(1), res, A)
    @test size(J) == (16, 6)
    @test J ≈ ForwardDiff.jacobian(d -> computeresidual(res, update(A, d)), zeros(6))
end

# Homographies, functions of variables, for PhotometricResidual{VT}. For a plane [n; w] in the source camera's frame, and points
# X of that frame at R * X + t in the target camera's
calibration(c) = SMatrix{3, 3}(c.fx.val, 0, 0, 0, c.fy.val, 0, c.c[1], c.c[2], 1)
planemotion(pose, plane) = plane.v[4] * pose.rot.m - pose.trans.v * plane.v[SOneTo(3)]'
twocameras(source, target, pose, plane) = calibration(target) * planemotion(pose, plane) / calibration(source)
# A shift, rotation and scale, whatever the pose
similarity(pose) = SMatrix{3, 3}(pose.rot.m[1, 1], pose.rot.m[2, 1], 0, -pose.rot.m[2, 1], pose.rot.m[1, 1], 0, pose.trans.v[1], pose.trans.v[2], 1 + pose.trans.v[3])
struct ConstantCamera
    K::SMatrix{3, 3, Float64, 9}
end
(h::ConstantCamera)(pose, plane) = h.K * planemotion(pose, plane) / h.K
# A sphere, of a variable centre and constant radius, by its tangent plane where the ray of the patch's centre meets it
struct TangentPlane
    K::SMatrix{3, 3, Float64, 9}
    ray::SVector{3, Float64}
    radius::Float64
end
function (h::TangentPlane)(pose, centre)
    b = h.ray' * centre.v
    X = h.ray * (b - sqrt(b^2 - centre.v' * centre.v + h.radius^2))
    n = X - centre.v
    return h.K * (pose.rot.m + pose.trans.v * n' / (n' * X)) / h.K
end

@testset "PhotometricResidual of other variables" begin
    im = [128 + 60 * sin(c / 7) * cos(r / 5) + 30 * sin((r + c) / 11) for r in 1:120, c in 1:160]
    source = Image(im, 0.0, 0.0, 1.0; fill = -100)
    patch = PhotometricPatch(source, edgeletpatch(SVector(70.2, 50.6), SVector(0.6, 0.8)); kernel = HuberKernel(0.5))
    camera1, camera2 = NoDistortionCamera(150.0, 160.0, 80.0, 60.0), NoDistortionCamera(170.0, 165.0, 78.0, 63.0)
    K = calibration(camera1)
    pose = Pose3D(0.02, -0.01, 0.03, 0.02, 0.01, -0.03)
    plane = UnitQuaternion(0.1, -0.2, 1.0, -1.1)
    ray = normalize(K \ SVector(70.2, 50.6, 1.0))

    @testset "$name" for (name, homography, vars) in (("two cameras", twocameras, (camera1, camera2, pose, plane)),
                                                      ("constant camera", ConstantCamera(K), (pose, plane)),
                                                      ("curved surface", TangentPlane(K, ray, 2.0), (pose, Point3D(0.1, -0.2, 3.0))))
        N = length(vars)
        VT = typeof(vars)
        res = PhotometricResidual{VT}(patch, source, homography, N:-1:1)
        @test ndeps(res) === static(N)
        @test nres(res) === static(16)
        @test varindices(res) === SVector(ntuple(i -> N + 1 - i, N))
        @test vartypes(typeof(res)) == VT
        @test robustkernel(res) === HuberKernel(0.5)
        @test eltype(res) == Float64

        # The residual is that of the homography, and its Jacobian matches finite differences, whichever variables are fixed
        r = computeresidual(res, vars...)
        @test r ≈ computeresidual(PhotometricResidual(patch, source), HomographyWarp(homography(vars...)))
        @test norm(r) > 0.01
        fd = map(1:N) do i
            shifted(d) = computeresidual(res, Base.setindex(vars, update(vars[i], d), i)...)
            n = dynamic(nvars(vars[i]))
            return reduce(hcat, (shifted(1e-6 * (1:n .== j)) - shifted(-1e-6 * (1:n .== j))) / 2e-6 for j in 1:n)
        end
        for flags in 1:2^N-1
            r_, J = computeresjac(static(flags), res, vars...)
            @test r_ ≈ r
            @test J ≈ reduce(hcat, fd[i] for i in 1:N if isodd(flags >> (i - 1))) rtol=1e-5
        end
        @test allocations(computeresidual, res, vars...) == 0
        @test allocations(computeresjac, static(2^N - 1), res, vars...) == 0
        @test allocations(computeresjac, static(2^N - 2), res, vars...) == 0
    end

    # A dynamic patch gives the residual and Jacobian of the static patch with the same points
    points = regionblocks(SVector(60, 40, 67, 47), static(6))[1]
    vars = (camera1, camera2, pose, plane)
    for jacobian in (ForwardJacobian(), InverseJacobian(), ESMJacobian())
        static_, dynamic_ = (PhotometricResidual{typeof(vars)}(PhotometricPatch(source, X; jacobian), source, twocameras, 1:4) for X in (points, [points[:, i] for i in 1:36]))
        @test nres(dynamic_) == 36
        @test computeresidual(dynamic_, vars...) ≈ computeresidual(static_, vars...)
        for flags in (static(15), static(12), static(1))
            rs, Js = computeresjac(static(dynamic(flags)), static_, vars...)
            rd, Jd = computeresjac(static(dynamic(flags)), dynamic_, vars...)
            @test rd ≈ rs
            @test Jd ≈ Js
        end
    end

    # The patch's warp type reduces the Jacobian to the first parameters of the homography's update, but not the residual
    H = twocameras(vars...)
    D = VisualGeometryOptimization.homographyjacobian(static(15), twocameras, inv(H), vars, static(8))
    for warp in (TranslationWarp(), SimilarityWarp(), AffineWarp()), X in (points, [points[:, i] for i in 1:36])
        full, reduced = (PhotometricResidual{typeof(vars)}(PhotometricPatch(source, X; warp = w), source, twocameras, 1:4) for w in (HomographyWarp(), warp))
        n = dynamic(nvars(warp))
        J8 = copy(computeresjac(static(1), PhotometricResidual(full.patch, source), HomographyWarp(H))[2])
        r, J = computeresjac(static(15), reduced, vars...)
        @test r ≈ computeresidual(full, vars...)
        @test J ≈ J8[:, 1:n] * D[1:n, :]
        X === points && @test allocations(computeresjac, static(15), reduced, vars...) == 0
    end
    # and is exact if the homography is always of that type
    full, reduced = (PhotometricResidual{Tuple{Pose3D{Float64}}}(PhotometricPatch(source, points; warp), source, similarity, SVector(1)) for warp in (HomographyWarp(), SimilarityWarp()))
    @test computeresjac(static(1), reduced, pose)[2] ≈ computeresjac(static(1), full, pose)[2]

    # With the SSD cost: the difference of the samples, at the homography
    ssd = PhotometricResidual{typeof(vars)}(PhotometricPatch(source, points; metric = SSDMetric()), source, twocameras, 1:4)
    @test computeresidual(ssd, vars...) ≈ [sample(source, transform(HomographyWarp(H), points[:, i])) - sample(source, points[:, i]) for i in 1:36]
    @test computeresjac(static(15), ssd, vars...)[2] ≈ copy(computeresjac(static(1), PhotometricResidual(ssd.patch, source), HomographyWarp(H))[2]) * D

    # The number of indices must be the number of variables
    @test_throws DimensionMismatch PhotometricResidual{Tuple{Pose3D{Float64}, UnitQuaternion{Float64}}}(patch, source, ConstantCamera(K), SVector(1))

    # Optimized: the target is the source, so the homography found is the identity's, up to scale
    residuals = [PhotometricResidual{Tuple{Pose3D{Float64}, UnitQuaternion{Float64}}}(PhotometricPatch(source, points), source, ConstantCamera(K), SVector(1, 2))
                 for points in regionblocks(SVector(30, 20, 127, 99), static(6))]
    model = Model(Union{Pose3D{Float64}, UnitQuaternion{Float64}}, Union{eltype(residuals), PlaneDistanceResidual{Float64}})
    addvariable!(model, Pose3D(0.004, -0.003, 0.01, 0.0, 0.0, 0.0))
    addvariable!(model, UnitQuaternion(0, 0, 1, -1))
    foreach(r -> addcost!(model, r), residuals)
    addcost!(model, PlaneDistanceResidual(camera1, SVector(80.0, 60.0), 1.0, 2))
    result = optimize!(model, OptimizationOptions(; reldcost = 1e-12))
    @test result.bestcost < 1e-8 < result.startcost
    H = ConstantCamera(K)(model.variables...)
    @test maximum(norm(transform(HomographyWarp(H), x) - x) for x in (SVector(30.0, 20.0), SVector(126.0, 20.0), SVector(30.0, 98.0), SVector(126.0, 98.0))) < 1e-3
end

@testset "selectlevels!" begin
    im = [128 + 60 * sin(c / 7) * cos(r / 5) + 30 * sin((r + c) / 11) for r in 1:256, c in 1:256]
    pyramid = ImagePyramid(Image(im, 0.0, 0.0, 1.0; fill = 128)) # 4 levels
    @test length(pyramid) == 4
    scaling(s) = SMatrix{3, 3}(s, 0.0, 0.0, 0.0, s, 0.0, 3.0, 4.0, 1.0)
    points = regionblocks(SVector(60, 40, 67, 47), static(6))[1]
    selected(model) = only(only(values(model.costs))).level
    for X in (points, [points[:, i] for i in 1:36]), l in 1:3
        patch = PhotometricPatch(pyramid[l], X)
        res = PhotometricResidual(patch, pyramid)
        @test res.level == l # The source's own, until one is selected
        @test PhotometricResidual(patch, ImagePyramid(pyramid[1]; nlevels = 1)).level == 1 # The closest there is
        model = Model(HomographyWarp{Float64}, typeof(res))
        addvariable!(model, HomographyWarp())
        addcost!(model, res)
        # A warp that doubles the source's pixels' spacing in the target selects one level coarser, and one that halves it one
        # level finer, if there is one
        for (scale, offset) in ((1.0, 0), (1.3, 0), (0.75, 0), (2.0, 1), (0.5, -1), (0.6, -1), (4.0, 2), (0.01, -9), (50.0, 9))
            W = HomographyWarp(scaling(scale))
            model.variables[1] = W
            @test selectlevels!(model) === model
            level = clamp(l + offset, 1, 4)
            @test selected(model) == level
            @test copy(computeresidual(only(only(values(model.costs))), W)) ≈ copy(computeresidual(PhotometricResidual(patch, pyramid[level]), W))
        end
    end

    # A function of other variables selects by its homography, whatever the patch's warp; other costs are left as they are
    camera = NoDistortionCamera(150.0, 150.0, 128.0, 128.0)
    K = calibration(camera)
    vars = (Pose3D(0.0, 0.0, 0.0, 0.0, 0.0, -0.5), UnitQuaternion(0, 0, 1, -1)) # Twice as close to the plane
    for warp in (HomographyWarp(), SimilarityWarp())
        res = PhotometricResidual{typeof(vars)}(PhotometricPatch(pyramid[1], points; warp), pyramid, ConstantCamera(K), SVector(1, 2))
        gauge = PlaneDistanceResidual(camera, SVector(128.0, 128.0), 1.0, 2)
        model = Model(Union{Pose3D{Float64}, UnitQuaternion{Float64}}, Union{typeof(res), typeof(gauge)})
        foreach(v -> addvariable!(model, v), vars)
        addcost!(model, res)
        addcost!(model, gauge)
        selectlevels!(model)
        @test only(model.costs[typeof(res)]).level == 2 # Twice the scale
        @test only(model.costs[typeof(gauge)]) === gauge
    end
end

# The Jacobian declared constant (NLLSModel's `hasconstantjacobian`): the inverse one, of a warp variable
@testset "constant Jacobian" begin
    im = [128 + 60 * sin(c / 7) * cos(r / 5) + 30 * sin((r + c) / 11) for r in 1:120, c in 1:160]
    source, target = Image(im, 0.0, 0.0, 1.0; fill = -100), Image(reverse(im; dims = 2), 0.0, 0.0, 1.0; fill = -100)
    region = SVector(40, 30, 89, 79)
    W = update(HomographyWarp(), [1.3, -0.8, 0.02, 0.01, -0.015, 0.01, 1e-4, -2e-4])
    for points in (regionblocks(region, static(6))[11], regionpoints(region)), metric in (NCCMetric(), SSDMetric()), jacobian in (InverseJacobian(), ForwardJacobian(), ESMJacobian())
        res = PhotometricResidual(PhotometricPatch(source, points; jacobian, metric), target)
        constant = jacobian isa InverseJacobian
        @test NLLSModel.hasconstantjacobian(typeof(res)) == constant
        @test NLLSModel.hasconstanthessian(res) === static(constant)
        # What is declared: the same matrix at two warps
        J1, J2 = (copy(computeresjac(static(1), res, w)[2]) for w in (HomographyWarp(), W))
        @test (J1 == J2) == constant
    end
    # Not with a robust kernel, nor for a homography of other variables
    patch(kernel) = PhotometricPatch(source, edgeletpatch(SVector(70.2, 50.6), SVector(0.6, 0.8)); jacobian = InverseJacobian(), kernel)
    @test NLLSModel.hasconstanthessian(PhotometricResidual(patch(HuberKernel(0.5)), target)) === static(false)
    @test NLLSModel.hasconstanthessian(PhotometricResidual(patch(Scaled(NoRobust(), 2.0)), target)) === true
    identityhomography(w) = w.mat
    @test !NLLSModel.hasconstantjacobian(typeof(PhotometricResidual{Tuple{HomographyWarp{Float64}}}(patch(NoRobust()), target, identityhomography, SVector(1))))
end
