"""Reference scenarios: the same assemblies in CRANE-AC and in MuJoCo (explicit-roller mecanum), with metrics.

s1_single    one M-base: forward, strafe, rotate on dry and wet floors
s2_pair      two M-bases latched side by side driving as one: kinematics, load sharing, face load, merge time
s3_stack     M-base + L-lin lifter + stacked M-base: raise, then a slope ramp to tipping; box-on-box sliding
s4_arm       2-joint arm with a 2 kg payload on a merged base: joint torques vs statics, tipping at reach
s5_dock      docking from offsets inside / outside the acceptance zone: capture, draw-in, seat time
speed        steps/s at batch 1, 1k, 10k for both engines
run_all      regenerates results/crane_ac/validation.csv
"""
