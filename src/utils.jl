# Compute the Area Under Curve for errors, truncated at a given threshold
function computeauc(errors::Vector, threshold)
    # Add the origin and scale the errors by the threshold
    nerrors = length(errors)
    errors = vcat(0.0, abs.(errors) .* (1.0 / threshold))

    # Sort the errors and truncate, compute recall
    sort!(errors)
    if errors[end] > 1.0
        cutoff = findfirst(x -> x > 1.0, errors)
        recall = (cutoff - 2.0) / nerrors # errors[1] is the added origin, so cutoff - 2 errors are below the threshold
        recallfinal = (1.0 - errors[cutoff-1]) / ((errors[cutoff] - errors[cutoff-1]) * nerrors)
        errors[cutoff] = 1.0
        resize!(errors, cutoff)
        recall = vcat(LinRange(0.0, recall, cutoff-1), recall + recallfinal)
    else
        recall = vcat(LinRange(0.0, 1.0, nerrors+1), 1.0)
        errors = vcat(errors, 1.0)
    end

    # Compute the AUC
    return 0.5 * sum(diff(errors) .* (recall[1:end-1] .+ recall[2:end]))
end

# The variables a cost depends on, in the order of its varindices, each asserted to the type its vartypes declares
costvariables(cost, variables::AbstractVector) = costvariables(cost, variables, vartypes(typeof(cost)))
costvariables(cost, variables::AbstractVector, ::Type{VT}) where VT <: Tuple =
    ntuple(i -> variables[varindices(cost)[i]]::fieldtype(VT, i), Val(fieldcount(VT)))

function computeerrors(residuals, variables)
    # Compute all the errors
    errors = Vector{Float64}(undef, length(residuals))
    for (ind, res) in enumerate(residuals)
        errors[ind] = norm(computeresidual(res, costvariables(res, variables)...))
    end
    return errors
end

computeauc(problem::Model, threshold, restype::DataType=first(keys(problem.costs))) = computeauc(computeerrors(problem.costs[restype], problem.variables), threshold)
