AE 352 QUADCOPTER SIMULATION
============================

RUN
  1. Install Python packages: pip install numpy matplotlib
  2. Run in terminal: python ae352_drone.py
  3. Outputs appear in the ae352_outputs/ folder.

FILES
  ae352_drone.py            Complete model and all three flight tests
  ae352_outputs/*results.png   Report plots (position, velocity, attitude, 3D)
  ae352_outputs/maneuver_detail.png   Position and velocity for the first 45 s
  ae352_outputs/energy_results.png   Energy consumption for all missions
  ae352_outputs/*data.npz    Time histories if you need numerical data
  ae352_outputs/simulation_summary.txt   Printed verification results

MODEL
  6 DOF: x,y,z position; roll,pitch,yaw orientation, with linear and angular velocities.
  Four rotor speeds are added as dynamic states. Input = four independent motor torques.
  Thrust = kT * speed^2; motor acceleration = (motor torque - kQ*speed^2)/Jr.
  Body moments match the rotor numbering in the 2026 AE352 team report:
  tau_x = L*(T2-T4), tau_y = L*(T3-T1), tau_z = u1-u2+u3-u4.
  The transient yaw reaction acts directly on the body; at steady rotor speed,
  u_i = kQ*speed_i^2. No reference position or attitude is applied as a state
  update. The ground-contact clamp is separate from the flight dynamics.
  Rigid-body equations: m*rddot = R*[0,0,sum(T)] - m*g*ez,
  I*wdot = tau - w cross (I*w).
  Feedback is simple PD control for position and attitude. Numerical integration is RK4.
  Airframe drag and propeller gyroscopic effects are omitted as in the team report.

HARDWARE-INFORMED ESTIMATES (not a verified bill of materials)
  Vehicle mass 1.40 kg; arm length 0.25 m; inertias 0.025,0.025,0.045 kg*m^2.
  Published reference: T-Motor MN3110 KV700 with 11x3.7CF prop at 14.8 V.
  The manufacturer's test table gives 350 gf thrust and 38.48 W electrical
  input per motor at 4900 rpm. This is a bench operating point, not a limit.
  Four such operating points total 153.92 W before avionics, compared with
  about 161 W total in the modeled hover. This informs the estimated kT
  and kQ; it does not validate the transient torque or full vehicle model.
  Example 4S 14.8 V 5200 mAh LiPo battery, 76.96 Wh nominal;
  61.57 Wh assumed usable after a 20% reserve.
  Rotor and vehicle inertias, mass budget, powertrain efficiency, loaded
  speed cap and transient torque cap are estimates needing team verification.

SOURCE EXAMPLES
  https://store.tmotor.com/product/mn3110-motor-navigator-type.html
  https://www.ufobattery.com/4S-LiPo-Drone-Battery-Series-29.html

PERFORMANCE FLIGHTS
  1. Hover: 120 s at z=1 m (initialized in hovering flight).
  2. Circle: 60 s, radius 2 m, speed 0.5 m/s, z=1 m (initialized
     on the flight path with its corresponding velocity and small inward tilt).
  3. Maneuver: starts on the ground with motors stopped; takes off,
     travels approximately 5 m in 5 s along x, settles, turns left 90 deg,
     travels approximately 5 m in 5 s along y, settles, and lands.
     Descent is commanded over 200 s to keep vertical speed <=0.01 m/s.
     Ground contact is resolved to a 0.1-mm numerical height tolerance.

IMPORTANT LIMITS
  Motor/power parameters are preliminary estimates, NOT a validated physical
  propulsion system or a complete off-the-shelf parts list. Confirm motor current
  ratings, propeller coefficients, battery capability, frame mass and inertias
  before saying physical feasibility is experimentally verified.
  The three independent tests start with their own initial battery capacity.
  Upload code to a GitHub repository yourself to satisfy course reporting RR5.
