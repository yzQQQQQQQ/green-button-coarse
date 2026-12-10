"""Right-TCP preapproach offset in the robot base frame, in metres."""
STANDOFF = .100
TOLERANCE = .002
OFFSET_FRAME = "base_link_-X"


def backward_target(point, distance=STANDOFF):
    import numpy as np

    return np.asarray(point, dtype=float) - [distance, 0., 0.]
