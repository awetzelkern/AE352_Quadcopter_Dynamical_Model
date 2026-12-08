# AE 352 Quadcopter Simulation

Python simulation of a six-degree-of-freedom quadcopter developed for the AE 352 final project. The model uses four independently controlled motors, rigid-body equations of motion, a PD controller, and SciPy's RK45 numerical solver.

The simulation evaluates three flight scenarios: hovering, circular flight, and a multi-maneuver flight involving takeoff, translation, yaw, and landing.

## Running the Simulation

Install the required packages:

```bash
pip install numpy scipy matplotlib
```

Run the simulation:

```bash
python ae352_drone.py
```

Figures and simulation data are saved to the `ae352_outputs/` folder.

## Quadcopter Components

| Component | Quantity | Mass |
|---|---:|---:|
| [T-Motor MN3110 KV700](https://store.tmotor.com/product/mn3110-motor-navigator-type.html) | 4 | 392 g |
| T-Motor 11×3.7 carbon-fiber propellers | 4 | 40 g |
| [TBS 500 carbon-fiber frame](https://www.theengineerstore.in/or/collections/drone-parts/products/tbs-500-carbon-fiber-frame-kit) | 1 | 400 g |
| [Tattu 4S 5200 mAh LiPo](https://www.grepow.com/uav-battery/tattu-4s-lipo-drone-battery.html) | 1 | 436.5 g |
| [Hobbywing XRotor Micro 30A ESC](https://www.hobbywing.com/en/uploads/file/20221024/b3004bf25b5ffa47a79930b3cdb87c39.pdf) | 4 | 27.2 g |
| [Holybro Pixhawk 6C Mini](https://holybro.com/products/pixhawk-6c-mini) | 1 | 42.4 g |
| [Holybro PM06 V2](https://holybro.com/collections/power-modules-pdbs/products/micro-power-module-pm06-v2) | 1 | 24 g |
| [Holybro Micro M10 GPS](https://holybro.com/products/micro-m10-gps) | 1 | 16 g |
| [RadioMaster R81 V2 receiver](https://radiomasterrc.com/collections/newest-product/products/r81-receiver) | 1 | 2 g |
| Landing gear, wiring, and fasteners | — | 120 g |
| **Total estimated mass** | | **1.50 kg** |

Some component masses are estimates, including the propellers, frame, and additional hardware.

## Model Parameters

| Parameter | Value |
|---|---|
| Mass | 1.50 kg |
| Motor arm length | 0.25 m |
| Moments of inertia | 0.025, 0.025, 0.045 kg·m² |
| Thrust coefficient | 1.30 × 10⁻⁵ N/(rad/s)² |
| Propeller torque coefficient | 2.15 × 10⁻⁷ N·m/(rad/s)² |
| Maximum rotor speed | 9,000 RPM |
| Maximum motor torque | 0.18 N·m |
| Battery | 14.8 V, 5200 mAh |
| Estimated usable battery energy | 61.57 Wh |

The model uses preliminary estimates for several parameters, including the inertias, rotor coefficients, and motor torque limit.

## Flight Tests

1. **Hover:** Maintain an altitude of 1 m for 120 seconds.
2. **Circular Flight:** Fly at a radius of 2 m, altitude of 1 m, and speed of 0.5 m/s for 60 seconds.
3. **Multi-Maneuver Flight:** Take off to 1 m, fly 5 m at an average speed of 1 m/s, hover, yaw 90° left, fly another 5 m, and land at a vertical speed no greater than 0.01 m/s.

The script generates position, velocity, attitude, 3D trajectory, and battery energy plots. Numerical results and verification checks are printed in the terminal.

## Assumptions

The simulation assumes still air and neglects airframe drag, propeller gyroscopic effects, and detailed motor electrical behavior. Battery consumption is estimated using motor mechanical power, assumed efficiency, and avionics power.

The selected components provide a preliminary physical basis for the model but have not been experimentally validated.
