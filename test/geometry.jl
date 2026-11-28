using VisualGeometryOptimization, OptimizationVariableInterface, ForwardDiff, LinearAlgebra, StaticArrays, Static, Test

# All the numbers in a variable, in field order, so variables can be compared elementwise
flatten(x::Number) = [x]
flatten(x::AbstractArray{<:Number}) = vec(collect(x))
flatten(x) = reduce(vcat, (flatten(getfield(x, i)) for i in 1:fieldcount(typeof(x))))
# The generators of so(3): skew(e_i)
const GENERATORS = (SMatrix{3, 3, Float64, 9}(0, 0, 0, 0, 0, 1, 0, -1, 0),
                    SMatrix{3, 3, Float64, 9}(0, 0, -1, 0, 0, 0, 1, 0, 0),
                    SMatrix{3, 3, Float64, 9}(0, 1, 0, -1, 0, 0, 0, 0, 0))
# Central finite difference of the rotation update, through the plain (Float64) rodrigues
function fdjacobian(rot, h=1e-6)
    return reduce(hcat, (vec(update(rot, h * e).m) - vec(update(rot, -h * e).m)) / (2h) for e in (SVector(1., 0., 0.), SVector(0., 1., 0.), SVector(0., 0., 1.)))
end
const getvec = VisualGeometryOptimization.getvec
const inverse = VisualGeometryOptimization.inverse

@testset "geometry.jl" begin
    # Test utility functions
    O = proj2rot(randn(5, 5))
    @test O' * O ≈ I

    # Test SO(3) conversions
    @test rodrigues(0., 0., 0.) == I
    @test rodrigues(Float64(π), 0., 0.) ≈ Diagonal(SVector(1., -1., -1.))
    sv(x, y, z) = SVector(Float64(x), Float64(y), Float64(z))
    testrots = [sv(0, 0, 0), sv(π, 0, 0), sv(0, π, 0), sv(0, 0, π)]
    for v in testrots
        @test invrodrigues(rodrigues(v[1], v[2], v[3])) ≈ v
    end
    for i in 1:100
        R = proj2rot(randn(SMatrix{3, 3, Float64, 9}) * 10)
        @test rodrigues(invrodrigues(R)) ≈ R
    end

    # Test points
    updatevec = zeros(3)
    point = update(Point3D(normalize(SVector(0.9, 1.1, -1.0))), updatevec)
    pointu = update(UnitVec3D(getvec(point)), updatevec)
    @test project(point) == SVector(-0.9, -1.1)
    @test project(pointu) == SVector(-0.9, -1.1)
    @test point - pointu == Point3D()

    # Test rotations
    updatevec = randn(3)
    rotr = update(Rotation3DR(), updatevec)
    rotl = update(Rotation3DL(), -updatevec)
    @test getvec((rotl * rotr) * point) ≈ getvec(point)
    @test getvec((inverse(rotl) * inverse(rotr)) * point) ≈ getvec(point)

    # Test rotation autodiff updates: differentiating at a zero update takes the RotMatLie path in autodiff.jl
    rotr = Rotation3DR(randn(), randn(), randn())
    rotl = Rotation3DL(randn(), randn(), randn())
    jacr = ForwardDiff.jacobian(δ -> vec(update(rotr, δ).m), zeros(3))
    jacl = ForwardDiff.jacobian(δ -> vec(update(rotl, δ).m), zeros(3))
    @test jacr ≈ reduce(hcat, vec(rotr.m * G) for G in GENERATORS)
    @test jacl ≈ reduce(hcat, vec(G * rotl.m) for G in GENERATORS)
    # ... and agrees with a finite difference of the plain path
    @test isapprox(jacr, fdjacobian(rotr); rtol=1e-6)
    @test isapprox(jacl, fdjacobian(rotl); rtol=1e-6)

    # Test poses
    updatevec = zeros(6)
    pose = update(Pose3D(rotr, point), updatevec)
    poseu = update(UnitPose3D(rotr, pointu), updatevec)
    @test getvec(pose * (inverse(poseu) * point)) ≈ getvec(point)
    @test getvec(poseu * (inverse(pose) * point)) ≈ getvec(point)
    posee = update(EffPose3D(pose), updatevec)
    @test getvec(inverse(pose) * (posee * point)) ≈ getvec(point)
    @test getvec(pose * (inverse(posee) * point)) ≈ getvec(point)

    # A zero update leaves every geometry type unchanged
    for x in (Point3D(0.3, -0.2, 1.5), Rotation3DR(0.1, 0.2, -0.3), Rotation3DL(-0.2, 0.4, 0.1), UnitVec3D(0.3, -0.2, 1.5),
              Pose3D(0.1, 0.2, -0.3, 1., 2., 3.), UnitPose3D(Rotation3DR(0.1, 0.2, -0.3), UnitVec3D(0.3, -0.2, 1.5)),
              EffPose3D(0.1, 0.2, -0.3, 1., 2., 3.))
        @test flatten(update(x, zeros(dynamic(nvars(x))))) == flatten(x)
    end
end
