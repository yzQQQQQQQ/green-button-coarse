"""Right-TCP preapproach offset in the robot base frame, in metres."""
STANDOFF = .100
TOLERANCE = .002
OFFSET_FRAME = "base_link_-X"
MAX_LATERAL_OFFSET_M = .020


def backward_target(point, distance=STANDOFF):
    import numpy as np

    return np.asarray(point, dtype=float) - [distance, 0., 0.]


def planned_backward_target(point, selected):
    import numpy as np

    lateral = np.asarray(selected.get("base_lateral_offset_m", [0., 0.]), dtype=float)
    if (lateral.shape != (2,) or not np.isfinite(lateral).all()
            or np.linalg.norm(lateral) > MAX_LATERAL_OFFSET_M + 1.e-9):
        raise ValueError("invalid planned preapproach lateral offset")
    return backward_target(point) + [0., *lateral]
