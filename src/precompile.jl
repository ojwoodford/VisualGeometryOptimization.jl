# Precompile workload: patch alignment for each warp type of the coarse-to-fine tracker (translation, similarity, affine,
# homography), so that a first alignment in a session compiles little. Every type here is the one a user gets: an
# ImagePyramid level of a Matrix{Float64}, 6 × 6 dense blocks and 16-point edgelets, no robust kernel, and the optimizer
# given nullcallback (align!'s default) or StoreCosts (storecosts = true). Other combinations compile on first use.
# Disable in development with Preferences:
#     set_preferences!(VisualGeometryOptimization, "precompile_workload" => false; force = true)

@setup_workload begin
    # A smooth image and a shifted copy, intensities 0 to 255
    image(s) = ImagePyramid(Image([127.5 + 60 * sin(0.21 * x + s) * cos(0.17 * y) + 40 * sin(0.05 * (x + y)) for y in 1:48, x in 1:48],
                                  0.0, 0.0, 1.0; fill = 128)).level[1]
    blocks = dense_patches(SVector(12, 12, 37, 37), static(6))
    edgelets = [edgelet_patch(SVector(x, y), SVector(cos(a), sin(a))) for (x, y, a) in ((18.0, 20.0, 0.3), (30.0, 24.0, 1.4), (24.0, 31.0, 2.6))]
    @compile_workload begin
        source, target = image(0.0), image(0.3)
        for W in (TranslationWarp, ShiftRotateScaleWarp, AffineWarp, HomographyWarp)
            a = PatchAlignment(source, target, blocks; warp = W(), jacobian = ESMJacobian(), maxiters = 2)
            align!(a, W())
            align!(a, W(); storecosts = true)
            align!(PatchAlignment(source, target, blocks; warp = W(), maxiters = 2), W()) # ForwardJacobian, the default
            align!(PatchAlignment(source, target, edgelets; warp = W(), jacobian = ESMJacobian(), maxiters = 2), W())
        end
    end
end
