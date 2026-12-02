"""The boundary between the "brain" (director) and the hardware.

The director only ever talks to these two interfaces. The simulator implements
them in `laundrybot.sim.world`; a real robot (e.g. LeKiwi base + SO-101 arm) and
a real ceiling webcam would implement the same methods, and the director code
would not change.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

# The rod tool (RobotDriver.hold_tool("rod")): length across the hand, width along it,
# thickness, in metres. Held level, its middle where the fingertip would be.
ROD_SIZE = (0.40, 0.03, 0.006)
# The rod's handle is bent: the rod lies level when the hand is tilted this far forward
# from pointing straight down (radians). With the hand straight down an SO-101 reaches only
# ~35 cm at floor height; tilted 40 degrees, ~44 cm.
ROD_GRIP_TILT = 0.698


class Camera(Protocol):
    #: 3x3 pinhole intrinsics. For a real camera, measure once with a
    #: checkerboard (cv2.calibrateCamera). Position/orientation are NOT needed:
    #: the director works them out from markers on the floor.
    K: np.ndarray

    def capture(self) -> np.ndarray:
        """Latest RGB frame, HxWx3 uint8."""
        ...


class RobotDriver(Protocol):
    name: str
    marker_id: int  # ArUco id printed on top of the robot

    def set_base_velocity(self, vx: float, vy: float, wz: float) -> None:
        """Body-frame velocity command: forward m/s, left m/s, turn rad/s.

        Like real wheels, the robot will NOT move exactly as commanded (slip,
        uneven floor). The director corrects using the overhead camera.
        """
        ...

    def set_arm_joints(self, q: np.ndarray) -> None:
        """Target angles for the 3 pitch joints; servos move there at their own speed."""
        ...

    def set_gripper(self, closed: bool, depth: float | None = None) -> None:
        """Close/open. With depth=None the fingers close at their current height
        and take everything between them (e.g. a stack of folded layers). With a
        depth, they take only the fabric within `depth` metres below the first
        surface they touched (the top layer of a pile)."""
        ...

    def touching(self) -> bool:
        """Fingertip is resting on fabric (real grippers: a contact switch, or
        the arm servos' load rising as the arm is lowered)."""
        ...

    def gripper_force(self) -> np.ndarray:
        """Force the held cloth pulls on the fingertip, world frame, newtons
        (real arms: estimated from the servos' reported load)."""
        ...

    def wrist_camera(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(RGB image, 3x3 intrinsics, 4x4 pose of the camera in the robot frame,
        OpenCV axes: x right, y down, z forward). The pose comes from the arm's
        joint encoders and the camera's fixed mount on the wrist."""
        ...

    def wrist_depth(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Optional. (HxW depth in metres along the optical axis, NaN = unknown,
        intrinsics, camera pose in the robot frame) for the wrist camera. No
        depth sensor needed: software makes it from a few wrist images taken
        from known arm poses (stereo), or with a learned depth model."""
        ...

    def front_camera(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Same, for the camera on the front of the base (fixed pose)."""
        ...

    def holding(self) -> bool:
        """True if the gripper closed on something (real grippers sense this
        from the jaw opening / motor current)."""
        ...

    def hold_tool(self, tool: str | None) -> None:
        """Optional. Take a tool from its clip on the base, or put it back (None).
        "rod": a light flat rod (ROD_SIZE: 40 x 3 x 0.6 cm, e.g. a wooden slat with a
        tapered edge) held crosswise at the fingertip, level when the hand is tilted
        forward by ROD_GRIP_TILT: arm commands then place the rod's middle where
        the fingertip would be. While a tool is held the gripper can't take fabric. Real robots: a
        short scripted arm motion to the clip; the director allows a few seconds."""
        ...
