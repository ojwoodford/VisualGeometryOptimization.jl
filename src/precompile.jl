# Precompile workload: the package's entry points on small synthetic data, so that a first call in a session compiles
# little. Every type here is one a user gets from the package's own constructors or VisualGeometryDatasets' loaders:
# - Images and pyramids, from Float64, Gray and RGB matrices; sampling; edgelets and their ordering; the sample layouts.
# - Patch alignment for each warp type of the coarse-to-fine tracker (translation, similarity, affine, homography), with
#   6 × 6 dense blocks and 16-point edgelets, no robust kernel, the ESM and forward Jacobians; with the ESM Jacobian,
#   HuberKernel, GemanMcclureKernel and Scaled(NoRobust(), height); and one whole-region (run-time-sized) patch.
# - Bundle adjustment of a BAL dataset (Schur elimination, variable projection and joint), and essential matrix
#   refinement of a two-view pair, with their AUCs.
# Other combinations (other kernels, such as the second-order ones, other patch sizes, user-defined residuals) compile on first use. Disable the
# workload in development with Preferences:
#     set_preferences!(VisualGeometryOptimization, "precompile_workload" => false; force = true)

using VisualGeometryDatasets: VisualGeometryDatasets
using NLLSModel: HuberKernel, GemanMcclureKernel, Scaled

# A smooth image, intensities 0 to 255, shifted by s
precompile_image(s) = [127.5 + 60 * sin(0.21 * x + s) * cos(0.17 * y) + 40 * sin(0.05 * (x + y)) for y in 1:48, x in 1:48]

# A small BAL dataset, as VisualGeometryDatasets' loadbaldataset returns: three cameras looking down the z axis, ten
# landmarks near the origin, every landmark seen by every camera, the measurements offset slightly from the projections
function precompile_baldataset()
    cameras = [SVector(0.01i, -0.02i, 0.005i, 0.1i, -0.05i, -10.0, 500.0, 0.0, 0.0) for i in 1:3]
    landmarks = [SVector(sin(1.3j), cos(0.7j), 0.3 * sin(2.1j)) for j in 1:10]
    data = VisualGeometryDatasets.BALDataset{Float64}(30, 3, 10)
    data.cameras .= cameras
    data.landmarks .= landmarks
    k = 0
    for c in 1:3, l in 1:10
        x = generatemeasurement(BALImage(cameras[c]), Point3D(landmarks[l]...))
        data.measurements[k += 1] = VisualGeometryDatasets.BALMeasurement{Float64}(x[1] + 0.1 * sin(k), x[2] - 0.1 * cos(k), c, l)
    end
    return data
end

# A two-view pair, as VisualGeometryDatasets' loadransac2020twoview returns, of points in front of both cameras
function precompile_twoviewpair()
    R, t = rodrigues(0.1, -0.2, 0.05), SVector(1.0, 0.2, 0.3)
    K = SMatrix{3, 3, Float64, 9}(800.0, 0.0, 0.0, 0.0, 800.0, 0.0, 320.0, 240.0, 1.0)
    XA = [SVector(sin(1.3j), cos(0.7j), 6.0 + 2 * sin(2.1j)) for j in 1:12]
    x1 = [project(K * X) for X in XA]
    x2 = [project(K * (R * X + t)) + SVector(0.3 * sin(j), 0.3 * cos(j)) for (j, X) in enumerate(XA)]
    return VisualGeometryDatasets.TwoViewPair{Float64}("synthetic", x1, x2, zeros(12), K, K, nothing, nothing, R, t, "", "")
end

# The setup block may run at module scope (PrecompileTools on Julia 1.10), so its variables must not shadow imported
# names: `im`, for one, is Base.im
@setup_workload begin
    img = precompile_image(0.0)
    blocks = dense_patches(SVector(12, 12, 37, 37), static(6))
    edgelets = [edgelet_patch(SVector(x, y), SVector(cos(a), sin(a))) for (x, y, a) in ((18.0, 20.0, 0.3), (30.0, 24.0, 1.4), (24.0, 31.0, 2.6))]
    region = dense_patches(SVector(12, 12, 37, 37))
    baldata = precompile_baldataset()
    twoview = precompile_twoviewpair()
    @compile_workload begin
        # Images: from the matrices image loaders give, pyramids, sampling
        for m in (img, Gray.(N0f8.(img ./ 255)), RGB.(N0f8.(img ./ 255), N0f8.(img ./ 255), N0f8.(img ./ 255)))
            ImagePyramid(Image(m, 0.0, 0.0, 1.0; fill = 128))
        end
        spyramid = ImagePyramid(Image(img, 0.0, 0.0, 1.0; fill = 128))
        tpyramid = ImagePyramid(Image(precompile_image(0.3), 0.0, 0.0, 1.0; fill = 128))
        source, target = spyramid.level[1], tpyramid.level[1]
        sample(source, SVector(20.5, 21.5))
        sample(source, [SVector(20.5, 21.5), SVector(22.0, 23.0)])
        halfsize(source)

        # Features and layouts
        X, dir, gradmag = extract_edgelets(img; mingradmag = 1, mask = trues(size(img)))
        compute_order(X, log1p.(gradmag), 5)
        isempty(dir) || edgelet_patch(X[:, 1], dir[:, 1])
        dso_patch(SVector(20.3, 21.7))

        # Patch alignment
        for W in (TranslationWarp, ShiftRotateScaleWarp, AffineWarp, HomographyWarp)
            a = PatchAlignment(spyramid, blocks; warp = W(), jacobian = ESMJacobian(), maxiters = 2)
            align!(a, tpyramid, W())
            a = PatchAlignment(spyramid, blocks; warp = W(), maxiters = 2) # ForwardJacobian, the default
            align!(a, tpyramid, W())
            align!(PatchAlignment(spyramid, edgelets; warp = W(), jacobian = ESMJacobian(), maxiters = 2), tpyramid, W())
            # Robust kernels (first order, as their plain constructors give), with the ESM Jacobian
            for kernel in (HuberKernel(0.5), GemanMcclureKernel(0.5), Scaled(NoRobust(), 2.0)), P in (blocks, edgelets)
                align!(PatchAlignment(spyramid, P; warp = W(), jacobian = ESMJacobian(), kernel, maxiters = 2), tpyramid, W())
            end
        end
        align(spyramid, tpyramid, region, HomographyWarp(); jacobian = ESMJacobian(), maxiters = 2)
        align(source, target, blocks, HomographyWarp(); maxiters = 2)

        # Bundle adjustment and essential matrix refinement, which print their progress and display their result: both
        # silenced (display goes to the display stack, not to stdout)
        pushdisplay(TextDisplay(devnull))
        try
            redirect_stdout(devnull) do
                for reduction in (:auto, :project, :none)
                    optimizeBAproblem(makeBALproblem(baldata); reduction, maxiters = 2)
                end
                optimizeEssentialMatrixproblem(makeEssentialMatrixproblem(twoview); maxiters = 2)
            end
        finally
            popdisplay()
        end
    end
end
