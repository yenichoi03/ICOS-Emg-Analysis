import numpy as np
import scipy.io as sio

# Sampling parameters
dt = 0.002  # 2ms or 500 Hz
t = np.arange(0, 5.002, dt)  # 0 to 5 seconds

# Flex from 0 to 5Nm (0–2s), then hold at 5Nm (2–5s)
flex_duration = 2  
flex_points = int(flex_duration / dt) + 1
desired_torque_flex = np.linspace(0, 5, flex_points)
desired_torque_hold = 5 * np.ones(len(t) - flex_points)
desired_torque_total = np.concatenate((desired_torque_flex, desired_torque_hold))

# Arm Angle
arm_angle_flex = np.linspace(0, 130, flex_points)
arm_angle_hold = 130 * np.ones(len(t) - flex_points)
arm_angle_total = np.concatenate((arm_angle_flex, arm_angle_hold))

desired_torque_simulink = np.column_stack((t, desired_torque_total))
arm_angle_simulink = np.column_stack((t, arm_angle_total))

sio.savemat("SEA_ramp_hold_500Hz.mat", {
    'desired_torque': desired_torque_simulink,
    'arm_angle': arm_angle_simulink
})
