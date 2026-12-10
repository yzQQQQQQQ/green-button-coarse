from geometry_msgs.msg import Pose
from moveit_msgs.msg import CollisionObject
from shape_msgs.msg import SolidPrimitive


def wall_object():
    wall = CollisionObject()
    wall.header.frame_id = "base_link"
    wall.id = "wall_x75"
    wall.operation = CollisionObject.ADD
    wall.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[.020, 4., 2.])]
    pose = Pose()
    pose.orientation.w = 1.
    pose.position.x = .760
    pose.position.z = 1.
    wall.primitive_poses = [pose]
    return wall
