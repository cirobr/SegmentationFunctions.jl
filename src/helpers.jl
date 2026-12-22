function _valid_pixel_mask(
    y::AbstractArray;
    exclude_voids::Bool=true
)
    if !exclude_voids
        return nothing
    end

    return dropdims(
        sum(y; dims=3) .> 0;
        dims=3
    )
end


function _active_class_view(
    x;
    include_background::Bool=true
)
    x === nothing && return nothing

    if !include_background
        size(x, 3) > 1 ||
            throw(ArgumentError(
                "Cannot exclude background: only one class available"
            ))

        return @view x[:, :, 2:end, :]
    end

    return x
end