"""lab_autonomy: autonomous OpenYAM skills for the Physical AI R&D Lab twin.

Runs against the openyam_bench SDK (Isaac backend, or the real Anvil robot): perception from the robot's own
cameras, collision-free planning around the lab geometry, physics grasping under Anvil's gripper law, and the
controls-layer capacity limits (motor torque/velocity, gripper force) that the model and server never enforce.
"""
