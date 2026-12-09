"""Apply a viewer-style drag in headless MuJoCo sessions."""

import mujoco
import numpy as np


class MousePerturbation:
    def __init__(self, env):
        self.model = env.model
        self.data = env.data
        self.perturb = mujoco.MjvPerturb()
        self.perturb.select = env.body_id
        self.scene = mujoco.MjvScene(self.model, maxgeom=32)
        self.options = mujoco.MjvOption()
        self.camera = mujoco.MjvCamera()
        self.rotation_offset = np.empty(4)

    def start(self, local_point, rotation_axis=None):
        self.rotation_axis = rotation_axis
        self.perturb.localpos[:] = local_point
        self.perturb.active = (
            mujoco.mjtPertBit.mjPERT_TRANSLATE if rotation_axis is None
            else mujoco.mjtPertBit.mjPERT_ROTATE
        )
        mujoco.mjv_updateScene(
            self.model, self.data, self.options, self.perturb, self.camera,
            mujoco.mjtCatBit.mjCAT_ALL, self.scene,
        )
        mujoco.mjv_initPerturb(self.model, self.data, self.scene, self.perturb)
        self.start_position = self.perturb.refpos.copy()
        self.start_point = self.perturb.refselpos.copy()
        self.start_rotation = self.perturb.refquat.copy()

    def apply(self, translation, angle):
        if self.rotation_axis is None:
            self.perturb.refpos[:] = self.start_position + translation
            self.perturb.refselpos[:] = self.start_point + translation
        else:
            mujoco.mju_axisAngle2Quat(self.rotation_offset, self.rotation_axis, angle)
            mujoco.mju_mulQuat(self.perturb.refquat, self.rotation_offset, self.start_rotation)
        mujoco.mjv_applyPerturbForce(self.model, self.data, self.perturb)
