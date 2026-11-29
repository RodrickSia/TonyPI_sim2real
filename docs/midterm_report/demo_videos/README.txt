TonyPi self-charging module: midterm demo videos. All videos are from the MuJoCo simulation.

1_built_in_walk
  rigid_walk.mp4           Built-in walking clips on flat ground: 0.45 m in 9.3 s, no fall.
  rigid_terrain_fail.mp4   Same clips on 0.5 cm random bumps: falls at 5.8 s.
  rigid_push_fail.mp4      Same clips with a 10 N side push: falls at 4.1 s.

2_rl_walking_policy
  policy_rollout.mp4       PPO walking policy, 20 s: keeps its balance but stays almost in place.

3_mpc_walking
  mpc_walk.mp4             MPC walking on flat ground at a 0.1 m/s command.
  mpc_terrain.mp4          MPC walking over 1 cm random bumps without falling.
  mpc_push.mp4             MPC taking a 10 N side push at 3 s and walking on.

4_navigation
  nav_teacher_astar.mp4        A* teacher reaching the goal through a box cluster in 36 moves.
  nav_3p2M_stuck.mp4           Navigation policy after 3.2 M training steps: stuck after 240 moves.
  nav_4p3M_open.mp4            Policy after 4.3 M steps in an open room: arrives in 19 moves.
  nav_4p3M_wall_collision.mp4  Policy after 4.3 M steps in a box cluster: collides at move 20.
  nav_final_wall.mp4           Final policy, 10 M steps, teacher removed: around a wall in 41 moves.
  nav_final_utrap.mp4          Final policy: out of a U-shaped trap in 39 moves.
  nav_final_scatter.mp4        Final policy: through scattered boxes in 52 moves.

5_simulation_model
  joint_sweep.mp4          Joints of the MuJoCo model moved one at a time.
