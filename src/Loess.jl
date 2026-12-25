module Loess

import Distances: euclidean
import StatsAPI: fitted, modelmatrix, predict, residuals, response

using Statistics, LinearAlgebra
using StatsFuns: tdistinvcdf

export loess, fitted, modelmatrix, predict, residuals, response

include("kd.jl")


struct LoessModel{T <: AbstractFloat}
    # An n by m predictor matrix containing n observations from m predictors
    xs::Matrix{T}
    # A length n response vector
    ys::Vector{T}
    # kd-tree vertexes mapped to prediction and gradient at each vertex
    predictions_and_gradients::Dict{Vector{T}, Vector{T}}
    # kd-tree vertexes mapped to generating vectors for prediction (first row)
    # and gradient (second row) at each vertex. The values values of the
    # predictions_and_gradients field are the values of hatmatrix_generator
    # multiplied by ys
    hatmatrix_generator::Dict{Vector{T}, Matrix{T}}
    # The kd-tree
    kdtree::KDTree{T}
end

modelmatrix(model::LoessModel) = model.xs

response(model::LoessModel) = model.ys

function _loess(
    xs::AbstractMatrix{T},
    ys::AbstractVector{T};
    normalize::Bool = true,
    span::AbstractFloat = 0.75,
    degree::Integer = 2,
    cell::AbstractFloat = 0.2
) where T<:AbstractFloat
    Base.require_one_based_indexing(xs)
    Base.require_one_based_indexing(ys)

    if size(xs, 1) != length(ys)
        throw(DimensionMismatch("Predictor and response arrays must of the same length"))
    end
    if isempty(ys)
        throw(ArgumentError("input arrays are empty"))
    end

    n, m = size(xs)
    q = max(1, floor(Int, span * n))

    # TODO: We need to keep track of how we are normalizing so we can
    # correctly apply predict to unnormalized data. We should have a normalize
    # function that just returns a vector of scaling factors.
    if normalize && m > 1
        throw(ArgumentError("higher dimensional models not yet supported"))
        xs = tnormalize!(copy(xs))
    end

    kdtree = KDTree(xs, cell * span, 0)

    # map verticies to their prediction and prediction gradient
    predictions_and_gradients = Dict{Vector{T}, Vector{T}}()

    # Fit each vertex
    ds = Array{T}(undef, n) # distances
    perm = collect(1:n)

    # Initialize the regression arrays
    us = Array{T}(undef, q, 1 + degree * m)
    vs = Array{T}(undef, q)
    # The hat matrix and the derivative at the vertices of kdtree
    F = Dict{Vector{T},Matrix{T}}()


    for vert in kdtree.verts
        # reset perm
        for i in 1:n
            perm[i] = i
        end

        # distance to each point
        @inbounds for i in 1:n
            s = zero(T)
            for j in 1:m
                s += (xs[i, j] - vert[j])^2
            end
            ds[i] = sqrt(s)
        end

        # find the q closest points
        partialsort!(perm, 1:q, by=i -> ds[i])
        dmax = maximum([ds[perm[i]] for i = 1:q])
        dmax = iszero(dmax) ? one(dmax) : dmax

        # We center the predictors since this will greatly simplify subsequent
        # calculations. With centering, the intercept is the prediction at the
        # the vertex and the derivative is linear coefficient.
        #
        # We still only support m == 1 so we hard code for m=1 below. If support
        # for more predictors is introduced then this code would have to be adjusted.
        #
        # See Cleveland and Grosse page 54 column 1. The results assume centering
        # but I'm not sure, the centering is explicitly stated in the paper.
        x₁ = xs[perm[1], 1]
        for i in 1:q
            pᵢ = perm[i]
            w = sqrt(tricubic(ds[pᵢ] / dmax))
            us[i, 1] = w
            for j in 1:m # we still only support m == 1
                x = xs[pᵢ, j] - x₁ # center
                wxl = w
                for l in 1:degree
                    wxl *= x
                    us[i, 1 + (j - 1)*degree + l] = wxl # w*x^l
                end
            end
            vs[i] = ys[pᵢ]
        end

        Fact = svd(us)

        # compute the inverse of the singular values with thresholding similar
        # to pinv (relative to the largest singular value)
        S₁ = first(Fact.S)
        Sinv = map!(t -> t > eps(one(t)) * q * S₁ ? inv(t) : zero(t), Fact.S, Fact.S)
        # Compute S⁻¹ * Uᵗ * W in place
        Fact.U .*= view(us, :, 1) .* Sinv'
        # Finalize the pseudo inverse
        Ftmp = Fact.V * Fact.U'
        FF = zeros(T, 2, n)
        FF[:, view(perm, 1:q)] = view(Ftmp, 1:2, :)
        F[vert] = FF

        coefs = Ftmp * vs

        predictions_and_gradients[vert] = coefs[1:2]
    end

    LoessModel(
        convert(Matrix{T}, xs),
        convert(Vector{T}, ys),
        predictions_and_gradients,
        F,
        kdtree,
    )
end

"""
    loess(xs, ys; normalize=true, span=0.75, degree=2)

Fit a loess model.

Args:
  - `xs`: A `n` by `m` matrix with `n` observations from `m` independent predictors
  - `ys`: A length `n` response vector.
  - `normalize`: Normalize the scale of each predicitor. (default true when `m > 1`)
  - `span`: The degree of smoothing, typically in [0,1]. Smaller values result in smaller
      local context in fitting.
  - `degree`: Polynomial degree.
  - `cell`: Control parameter for bucket size. Internal interpolation nodes will be
    added to the K-D tree until the number of bucket element is below `n * cell * span`.

Returns:
  A fit `LoessModel`.

"""
function loess(
    xs::AbstractMatrix{T},
    ys::AbstractVector{T};
    normalize::Bool = true,
    span::AbstractFloat = 0.75,
    degree::Integer = 2,
    cell::AbstractFloat = 0.2
) where T<:AbstractFloat
    _loess(xs, ys; normalize, span, degree, cell)
end

loess(xs::AbstractVector{T}, ys::AbstractVector{S}; kwargs...) where {T,S} =
    loess(reshape(xs, (length(xs), 1)), ys; kwargs...)

function loess(xs::AbstractMatrix{T}, ys::AbstractVector{S}; kwargs...) where {T,S}
    R = float(promote_type(T, S))
    # Dispatch to another function here to avoid potential infinite recursion
    _loess(convert(AbstractMatrix{R}, xs), convert(AbstractVector{R}, ys); kwargs...)
end


# Predict response values from a trained loess model and predictor observations.
#
# Loess (or at least most implementations, including this one), does not perform,
# extrapolation, so none of the predictor observations can exceed the range of
# values in the data used for training.
#
# Args:
#   zs/z: An n' by m matrix of n' observations from m predictors. Where m is the
#       same as the data used in training.
#
# Returns:
#   A length n' vector of predicted response values.
#
function predict(model::LoessModel{T}, x::Number) where T
    adjacent_verts = traverse(model.kdtree, (T(x),))

    @assert(length(adjacent_verts) == 2)
    v₁, v₂ = adjacent_verts[1][1], adjacent_verts[2][1]

    if x == v₁ || x == v₂
        return first(model.predictions_and_gradients[[x]])
    end

    y₁, dy₁ = model.predictions_and_gradients[[v₁]]
    y₂, dy₂ = model.predictions_and_gradients[[v₂]]

    w₁, dw₁, w₂, dw₂ = cubic_interpolation_weights(x, v₁, v₂)

    return w₁ * y₁ + dw₁ * dy₁ + w₂ * y₂ + dw₂ * dy₂
end

struct LoessPrediction{T}
    predictions::Vector{T}
    lower::Vector{T}
    upper::Vector{T}
    sₓ::Vector{T}
    δ₁::T
    δ₂::T
    s::T
    ρ::T
end

"""
    predict(
        model::LoessModel,
        x::AbstractVecOrMat = modelmatrix(model);
        interval::Union{Symbol, Nothing}=nothing,
        level::Real=0.95
    )

Compute predictions from the fitted Loess `model` at the values in `x`.
By default, only the predictions are returned. If `interval` is set to
:confidence` then a `LoessPrediction` struct is returned which contains
upper and lower confidence bounds at `level` as well the the quantities
used for computing the confidence bounds.

When the prodictor takes values at the edges of the KD tree, the predictions
are already computed and the function is simply a look-up. For other values
of the preditor, a cubic spline approximation is used for the prediction.

The confidence bounds are computed without constructing the ``n \times n`` hat
matrix, where ``n`` is the length of the fitted data vector. For a given `span`,
time and memory grow linearly with ``n``. For details on the calculations, see
the cited reference. The bounds are `NaN` when the fit leaves no residual degrees
of freedom, e.g. when it interpolates the data.

Reference: Cleveland, William S., and Eric Grosse. "Computational methods
for local regression." Statistics and computing 1, no. 1 (1991): 47-62.
"""
function predict(
    model::LoessModel{T},
    x::AbstractVecOrMat = modelmatrix(model);
    interval::Union{Symbol, Nothing}=nothing,
    level::Real=0.95
) where T
    if size(model.xs, 2) > 1
        throw(ArgumentError("multivariate blending not yet implemented"))
    end
    # FIXME! Adjust this when multivariate predictors are supported
    x_v = vec(x)

    if interval !== nothing && interval !== :confidence
        if interval === :prediction
            throw(ArgumentError("predictions not implemented. If you know how to compute them then please file an issue and explain how."))
        end
        throw(ArgumentError(LazyString("interval must be either :prediction or :confidence but was :", interval)))
    end

    if !(0 < level < 1)
        throw(ArgumentError(LazyString("level must be between zero and one but was ", level)))
    end

    predictions = [predict(model, _x) for _x in x_v]

    if interval === nothing
        return predictions
    else
        # see Cleveland and Grosse 1991 p.50.
        δ₁, δ₂, norms = _hatmatrix_statistics(model, x_v)
        ε̂ = model.xs === x ? predictions - model.ys : residuals(model)
        if δ₁ > length(model.ys) * sqrt(eps(T))
            s = sqrt(sum(abs2, ε̂) / δ₁)
            ρ = δ₁^2 / δ₂
            qt = tdistinvcdf(ρ, (1 + level) / 2)
        else
            # Without residual degrees of freedom, δ₁ and δ₂ are only rounding error
            # and there is nothing to estimate the residual scale from
            δ₁ = δ₂ = zero(T)
            s = ρ = qt = T(NaN)
        end
        sₓ = s .* norms
        lower = muladd(-qt, sₓ, predictions)
        upper = muladd(qt, sₓ, predictions)
        return LoessPrediction(predictions, lower, upper, sₓ, δ₁, δ₂, s, ρ)
    end
end

fitted(model::LoessModel) = predict(model, modelmatrix(model))

residuals(model::LoessModel) = response(model) .- fitted(model)

function hatmatrix(model::LoessModel{T}) where T
    n = length(model.ys)
    L = zeros(T, n, n)
    for (i, r) in enumerate(eachrow(model.xs))
        z = only(r) # we still only support one predictor
        L[i, :] = _hatmatrix_x(model, z)
    end
    return L
end

# Compute elements of the hat matrix of `model` at `x`.
# See Cleveland and Grosse 1991 p. 54.
function _hatmatrix_x(model::LoessModel{T}, x::Number) where T
    n = length(model.ys)

    adjacent_verts = traverse(model.kdtree, (T(x),))

    @assert(length(adjacent_verts) == 2)
    v₁, v₂ = adjacent_verts[1], adjacent_verts[2]

    if x == v₁ || x == v₂
        Lx = model.hatmatrix_generator[[x]][1, :]
    else
        Lx = zeros(T, n)
        Lv₁ = model.hatmatrix_generator[[v₁]]
        Lv₂ = model.hatmatrix_generator[[v₂]]
        w₁, dw₁, w₂, dw₂ = cubic_interpolation_weights(x, v₁, v₂)
        for j in 1:n
            Lx[j] = w₁ * Lv₁[1, j] + dw₁ * Lv₁[2, j] + w₂ * Lv₂[1, j] + dw₂ * Lv₂[2, j]
        end
    end
    return Lx
end

# Compute δ₁ = tr((I - L)'(I - L)), δ₂ = tr(((I - L)'(I - L))^2) and the norms of the rows
# of the hat matrix at the elements of `x` without constructing the hat matrix `L`.
#
# At any point, the row of the hat matrix is a combination of the generating vectors at the
# two adjacent vertices, see Cleveland and Grosse 1991 p. 54. Hence, L = C * F where F stacks
# the generating vectors of all vertices and each row of C holds the weights at one
# observation, of which at most four are non-zero. The size of A = C'C, B = FF' and H = FC
# is twice the number of vertices, which depends on `span` and `cell` but not on the number
# of observations, and
#
#   δ₁ = n - 2tr(H) + tr(AB)
#   δ₂ = 2δ₁ - n + 2tr(AB) + 2tr(H^2) - 4tr(AHB) + tr((AB)^2)
#
# while the squared norm of the row with the weights c is c'Bc.
function _hatmatrix_statistics(model::LoessModel{T}, x::AbstractVector) where T
    n = length(model.ys)
    verts = [only(v) for v in model.kdtree.verts] # we still only support one predictor
    p = 2 * length(verts)
    # The first of the two rows of F for each vertex
    row = Dict(v => 2i - 1 for (i, v) in enumerate(verts))
    F = Matrix{T}(undef, p, n)
    for v in verts
        F[row[v]:(row[v] + 1), :] = model.hatmatrix_generator[[v]]
    end

    A = zeros(T, p, p)
    H = zeros(T, p, p)
    for (i, z) in enumerate(model.xs)
        js, ws = _vertex_weights(model, row, z)
        for (j, w) in zip(js, ws)
            iszero(w) && continue
            for (k, u) in zip(js, ws)
                A[k, j] += u * w
            end
            @views H[:, j] .+= w .* F[:, i]
        end
    end
    B = F * F'

    AB = A * B
    HB = H * B
    δ₁ = n - 2 * tr(H) + tr(AB)
    δ₂ = 2 * δ₁ - n + 2 * tr(AB) + 2 * dot(H', H) - 4 * dot(A, HB) + dot(AB', AB)

    norms = map(x) do z
        js, ws = _vertex_weights(model, row, z)
        sqrt(max(sum(w * u * B[k, j] for (j, w) in zip(js, ws), (k, u) in zip(js, ws)), zero(T)))
    end

    return δ₁, δ₂, norms
end

# The rows of the generating vectors of the vertices adjacent to `x`, and their weights
function _vertex_weights(model::LoessModel{T}, row, x::Number) where T
    z = T(x)
    v₁, v₂ = traverse(model.kdtree, (z,))
    ws = if z == v₁
        (one(T), zero(T), zero(T), zero(T))
    elseif z == v₂
        (zero(T), zero(T), one(T), zero(T))
    else
        cubic_interpolation_weights(z, v₁, v₂)
    end
    return (row[v₁], row[v₁] + 1, row[v₂], row[v₂] + 1), ws
end

"""
    tricubic(u)

Tricubic weight function.

Args:
  - `u`: Distance between 0 and 1

Returns:
  A weighting of the distance `u`

"""
tricubic(u) = (1 - u^3)^3

"""
    cubic_interpolation_weights(x, x₁, x₂)

Compute the weights `(w₁, dw₁, w₂, dw₂)` for which the cubic polynomial ``f`` with
```math
\begin{aligned}
    y₁  &= f(x₁)  \\
    dy₁ &= f'(x₁) \\
    y₂  &= f(x₂)  \\
    dy₂ &= f'(x₂) \\
\end{aligned}
```
has the value `w₁ * y₁ + dw₁ * dy₁ + w₂ * y₂ + dw₂ * dy₂` at `x`.

The weights only depend on differences between `x`, `x₁` and `x₂`, so they are also
accurate when the distance between `x₁` and `x₂` is small compared to their size.
"""
function cubic_interpolation_weights(x, x₁, x₂)
    h = x₂ - x₁
    t = (x - x₁) / h
    return ((1 + 2t) * (1 - t)^2, h * t * (1 - t)^2, t^2 * (3 - 2t), -h * t^2 * (1 - t))
end

"""
    tnormalize!(x,q)

Default normalization procedure for predictors.

This simply normalizes by the mean of everything between the 10th an 90th percentiles.

Args:
  - `xs`: a matrix of predictors
  - `q`: cut the ends of at quantiles `q` and `1-q`

Modifies:
  `xs`
"""
function tnormalize!(xs::AbstractMatrix{T}, q::T=0.1) where T <: AbstractFloat
    n, m = size(xs)
    cut = ceil(Int, (q * n))
    for j in 1:m
        tmp = sort!(xs[:,j])
        xs[:,j] ./= mean(tmp[cut+1:n-cut])
    end
    xs
end


end
