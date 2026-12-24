# Residuals on planes, a plane being a UnitQuaternion

"""
    PlaneDistanceResidual(camera, point, distance, varind = 1)

An NLLSModel `AbstractResidual` of one variable, a plane (a [`UnitQuaternion`](@ref), `model.variables[varind]`) in the
coordinate frame of an image's camera: the distance from the camera's centre to the point of the plane seen at `point`,
minus `distance`.

`point` is given in image coordinates, `(x, y)`, and `camera` is the image's camera (such as a
[`NoDistortionCamera`](@ref)), which is constant: the point's ray is `[image2ideal(camera, point); 1]`, the camera looking
down its positive z axis. The distance is Euclidean, along the ray (not the depth, along the z axis), and signed: it is
negative if the ray meets the plane behind the camera. It is infinite if the ray is parallel to the plane.

A reconstruction from images alone has an arbitrary scale. One of these residuals, on the plane in the frame of a fixed
camera, fixes it: the other costs do not depend on the scale, so the residual is zero at the optimum, whatever its weight
relative to theirs.
"""
struct PlaneDistanceResidual{T<:Real} <: AbstractResidual
    ray::SVector{3, T} # Unit vector from the camera's centre through the image point
    distance::T        # The distance wanted
    varind::Int        # Index of the plane variable
    PlaneDistanceResidual{T}(ray, distance, varind) where T<:Real = new{T}(ray, distance, varind)
end
function PlaneDistanceResidual(camera, point::StaticVector{2}, distance::Real, varind::Integer = 1)
    ray = normalize(push(image2ideal(camera, SVector(point)), 1))
    T = promote_type(eltype(ray), typeof(distance))
    return PlaneDistanceResidual{T}(ray, distance, varind)
end
ndeps(::PlaneDistanceResidual) = static(1)
nres(::PlaneDistanceResidual) = static(1)
varindices(res::PlaneDistanceResidual) = SVector(res.varind)
vartypes(::Type{PlaneDistanceResidual{T}}) where T = Tuple{UnitQuaternion{T}}
Base.eltype(::PlaneDistanceResidual{T}) where T = T
# The plane's point on the ray, t * ray, satisfies n' * (t * ray) + w = 0
computeresidual(res::PlaneDistanceResidual, plane::UnitQuaternion) = SVector(-plane.v[4] / (plane.v[SOneTo(3)]' * res.ray) - res.distance)
