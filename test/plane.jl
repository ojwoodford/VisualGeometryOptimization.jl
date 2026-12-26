using VisualGeometryOptimization, NLLSModel, SecondOrderOptimization, OptimizationVariableInterface, ForwardDiff, LinearAlgebra, StaticArrays, Static, Test

@testset "plane.jl" begin
    camera = NoDistortionCamera(700.0, 720.0, 400.5, 300.5)
    imagepoint = SVector(100.0, 450.0)

    # Against a point constructed on a generic plane: X at 2.5 along the pixel's ray
    X = 2.5 * normalize(SVector(-300.5 / 700, 149.5 / 720, 1.0))
    n = normalize(SVector(0.2, -0.3, 1.1))
    plane = UnitQuaternion(n..., -n' * X)
    res = PlaneDistanceResidual(camera, imagepoint, 2.0, 1)
    @test computeresidual(res, plane) ≈ SVector(0.5)
    @test computeresidual(res, UnitQuaternion(-plane.v)) ≈ SVector(0.5)   # The same plane
    @test computeresidual(res, UnitQuaternion(n..., n' * X)) ≈ SVector(-4.5) # Behind the camera
    # Euclidean distance, not depth: the plane z = 1
    @test computeresidual(PlaneDistanceResidual(camera, imagepoint, 0.0), UnitQuaternion(0, 0, 1, -1))[1] ≈ norm(X) / X[3]

    # Interface
    @test NLLSModel.nres(res) === static(1)
    @test NLLSModel.varindices(res) == SVector(1)
    @test eltype(res) == Float64
    @test eltype(PlaneDistanceResidual(NoDistortionCamera(700f0, 720f0, 400f0, 300f0), SVector(1f0, 2f0), 1f0)) == Float32

    # The Jacobian the optimizer uses, against finite differences
    r, J = NLLSModel.computeresjac(static(1), res, plane)
    fd = [(computeresidual(res, update(plane, 1e-6 * e)) - computeresidual(res, update(plane, -1e-6 * e)))[1] / 2e-6 for e in eachcol(SMatrix{3, 3, Float64}(I))]
    @test r ≈ computeresidual(res, plane)
    @test vec(J) ≈ fd rtol=1e-7

    # Three image points' distances determine a plane, if they are not in line
    points = (imagepoint, SVector(700.0, 80.0), SVector(420.0, 310.0))
    model = Model(UnitQuaternion{Float64}, PlaneDistanceResidual{Float64})
    addvariable!(model, UnitQuaternion(0, 0, 1, -1))
    for p in points
        d = computeresidual(PlaneDistanceResidual(camera, p, 0.0), plane)[1]
        addcost!(model, PlaneDistanceResidual(camera, p, d))
    end
    result = optimize!(model, OptimizationOptions(; reldcost = 1e-15, dstep = 1e-12))
    @test result.bestcost < 1e-20
    @test abs(model.variables[1].v' * plane.v) ≈ 1
end
