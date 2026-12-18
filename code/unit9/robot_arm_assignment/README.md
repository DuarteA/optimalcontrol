# Assignment 1 (4SC000, 2022-2023): time-optimal trajectories for robot arms

- `Assignment_TimeOptimalRobotArm_2022-2023.pdf` -- the assignment text.
- `timeoptimalpathspeed.m` -- Assignment 1.1: minimum-time speed along a path of
  lines and circular arcs, by dynamic programming on the (s, v) grid.
- `timeoptimalarmspeed.m` -- Assignment 1.2: the same for the end effector of a
  two-link arm with torque bounds; uses `constraintsviolated.m`.
- `tests1_1.m`, `tests1_2.m` -- test scripts (choose the case with `opt1`).

The MATLAB code follows the assignment literally: the centripetal bound in 1.1
uses the curvature at s_k, and the torque bound in 1.2 is checked at the start
of each interval with the acceleration c_{1,k}. The Python notebook
`../A_9_TimeOptimalPathSpeed.ipynb` is stricter (largest curvature over the
interval; torques at both ends of the interval), so it can need a few more
steps. Test case 1 of `tests1_1.m`: 9 steps here, 10 in the notebook;
`tests1_2.m` with taubar = 0.5: 3 steps here, 6 in the notebook.

`tests1_2.m` takes a few minutes, since `constraintsviolated` is called for
every pair of grid points.
