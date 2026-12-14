using VisualGeometryOptimization, NLLSModel, SecondOrderOptimization, OptimizationVariableInterface, ForwardDiff, Static, Test, StaticArrays, LinearAlgebra

function create_bal_problem(ncameras, nlandmarks, propvisible)
    problem = VisualGeometryOptimization.BALProblem()

    # Generate the cameras on a radius 10 sphere, pointing to the origin
    for i = 1:ncameras
        camcenter = normalize(randn(SVector{3, Float64}))
        addvariable!(problem, VisualGeometryOptimization.BALImage{Float64}(EffPose3D(Rotation3DL(SMatrix{3, 3}(0., 0., 1., 0., -1., 0., 1., 0., 0.) * UnitVec3D(camcenter).v.m'), Point3D(camcenter * 10)), SimpleCamera{Float64}(rand() * 10 + 1), BarrelDistortion{Float64}(randn()*1.e-3, randn()*1.e-5)))
    end
    
    # Generate the landmarks in a unit-sized cube centered on the origin
    for i = 1:nlandmarks
        addvariable!(problem, Point3D{Float64}(rand(SVector{3, Float64}) .- 0.5))
    end

    # Generate the measurements
    visibility = abs.(repeat(vec(1:ncameras), outer=(1, nlandmarks)) .- LinRange(2, ncameras-1, nlandmarks)')
    visibility = visibility .<= sort(vec(visibility))[Int(ceil(length(visibility)*propvisible))]
    for camind = 1:ncameras
        camera = problem.variables[camind]::VisualGeometryOptimization.BALImage{Float64}
        for (landmark, tf) in enumerate(view(visibility, camind, :)')
            if tf
                landmarkind = landmark + ncameras
                addcost!(problem, VisualGeometryOptimization.BALResidual(generatemeasurement(camera, problem.variables[landmarkind]::Point3D{Float64}), (camind, landmarkind)))
            end
        end
    end

    # Return the model
    return problem
end

function perturb_bal_problem(problem, pointnoise, posenoise)
    for ind in 1:lastindex(problem.variables)
        if isa(problem.variables[ind], Point3D)
            problem.variables[ind]::Point3D{Float64} = update(problem.variables[ind]::Point3D{Float64}, (randn(SVector{3, Float64})) * pointnoise)
        else
            problem.variables[ind]::VisualGeometryOptimization.BALImage{Float64} = update(problem.variables[ind]::VisualGeometryOptimization.BALImage{Float64}, vcat(randn(SVector{6, Float64}) * posenoise, zeros(SVector{3, Float64})))
        end
    end
    return problem
end

@testset "optimizeba.jl" begin
    # Generate some test data for a dense problem
    problem = create_bal_problem(3, 5, 1.0)

    # The hand-written Jacobian for both variables matches ForwardDiff's, and is computed without allocating.
    # The variables are perturbed so that the residual is not zero, which a relative comparison could not check.
    res = first(problem.costs[VisualGeometryOptimization.BALResidual{Float64}])
    im, point = VisualGeometryOptimization.costvariables(res, problem.variables)
    im = update(im, vcat(randn(SVector{6, Float64}) * 0.01, zeros(SVector{3, Float64})))
    point = update(point, randn(SVector{3, Float64}) * 0.1)
    r, jac = computeresjac(static(3), res, im, point)
    @test r ≈ computeresidual(res, im, point)
    @test jac ≈ ForwardDiff.jacobian(δ -> computeresidual(res, update(im, δ[SVector(1, 2, 3, 4, 5, 6, 7, 8, 9)]), update(point, δ[SVector(10, 11, 12)])), zeros(12))
    jacallocs(res, im, point) = @allocated computeresjac(static(3), res, im, point)
    jacallocs(res, im, point)
    @test jacallocs(res, im, point) == 0

    # Optimze just the landmarks
    problem = perturb_bal_problem(problem, 0.1, 0.0)
    optimizesingles!(problem, OptimizationOptions(), Point3D{Float64})
    @test cost(problem) < 1.e-10

    # Optimize problem
    problem = perturb_bal_problem(problem, 0.1, 0.01)
    result = optimize!(problem)
    # The model's cost is recomputed after the run, so it differs from bestcost by rounding (here at the 1e-23 level)
    @test isapprox(cost(problem), result.bestcost; rtol=1e-6, atol=1e-18)
    @test result.bestcost < 1.e-10

    # Optimize problem using Variable Projection (the landmarks are re-solved at every evaluated point)
    problem = perturb_bal_problem(problem, 0.1, 0.01)
    problem, result, aucs = optimizeBAproblem(problem; reduction=:project)
    @test result.bestcost < 1.e-10
    @test isapprox(cost(problem), result.bestcost; rtol=1e-6, atol=1e-18)

    # Generate & optimize a sparse problem
    problem = create_bal_problem(10, 50, 0.3)
    problem = perturb_bal_problem(problem, 0.3, 0.3)
    problem, result, aucs = optimizeBAproblem(problem; maxiters=50);
    @test result.bestcost < 1.e-10
    @test aucs[2] > aucs[1]
end
