"""AE 352 torque-driven quadcopter simulation. Run: python ae352_drone.py."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

# ------------------ Parameters (SI units) ------------------
m = 1.50                       # kg, component-mass budget estimate
G = 9.81                       # m/s^2
L = 0.25                       # m, assumed center-to-rotor arm; 500-class frame
I = np.diag([0.025, 0.025, 0.045])  # kg m^2, estimated vehicle inertias
kT = 1.30e-5                  # N/(rad/s)^2, retained preliminary coefficient
kQ = 2.15e-7                  # N m/(rad/s)^2, calculated estimate from 38.48 W at 4900 rpm
Jr = 4.0e-5                   # kg m^2, effective rotor inertia estimate
OMEGA_MAX = 9000.0 * 2*np.pi/60  # rad/s, published MN3110 KV700 4S test point
U_MAX = 0.18                  # N m, assumed transient motor torque limit
BATTERY_V = 14.8              # V, published nominal 4S battery voltage
BATTERY_AH = 5.2              # Ah, published nominal capacity
USABLE_WH = 0.8 * BATTERY_V * BATTERY_AH  # reserve 20% capacity
EFFICIENCY = 0.75             # estimated net motor/ESC efficiency
AVIONICS_W = 5.0              # W, assumed electronics draw
DT = 0.02                     # seconds between saved samples
CONTACT_HEIGHT = 1e-4         # m, numerical touchdown threshold
MISSIONS = (('hover', 120, 'Hover'), ('circle', 60, 'Circular Flight'),
            ('maneuver', 241, 'Multi-Maneuver Flight'))

# Position and attitude PD gains.
KP_POS = np.array([2.5, 2.5, 7.0])
KD_POS = np.array([3.0, 3.0, 5.0])
KP_ATT = np.array([1.00, 1.00, 0.24])
KD_ATT = np.array([0.35, 0.35, 0.18])
MOTOR_RESPONSE = 0.07         # s, rotor speed tracking time constant

# Squared rotor speeds to thrust and moments; rotors 1–4 are +x, +y, -x, -y.
MIX = np.array([
    [kT,      kT,       kT,       kT],
    [0.0,     L*kT,     0.0,     -L*kT],
    [-L*kT,   0.0,      L*kT,     0.0],
    [kQ,      -kQ,      kQ,       -kQ],
])
MIX_INV = np.linalg.inv(MIX)


def rotation(phi, theta, psi):
    """Body to inertial (z-up) rotation: Rz(yaw) Ry(pitch) Rx(roll)."""
    cp, sp = np.cos(phi), np.sin(phi)
    ct, st = np.cos(theta), np.sin(theta)
    cy, sy = np.cos(psi), np.sin(psi)
    return np.array([
        [cy*ct, cy*st*sp - sy*cp, cy*st*cp + sy*sp],
        [sy*ct, sy*st*sp + cy*cp, sy*st*cp - cy*sp],
        [-st,   ct*sp,            ct*cp],
    ])


def segment(t, start, duration, distance):
    """Smooth position profile; return position, velocity, acceleration."""
    q = (t - start) / duration
    if q <= 0:
        return 0.0, 0.0, 0.0
    if q >= 1:
        return distance, 0.0, 0.0
    s = 10*q**3 - 15*q**4 + 6*q**5
    ds = 30*q**2 - 60*q**3 + 30*q**4
    d2s = 60*q - 180*q**2 + 120*q**3
    return distance*s, distance*ds/duration, distance*d2s/duration**2


def target(t, mission):
    """Desired position, velocity, acceleration, yaw angle and yaw rate."""
    if mission == 'hover':
        return np.array([0., 0., 1.]), np.zeros(3), np.zeros(3), 0., 0.
    if mission == 'circle':
        w = 0.5 / 2.0
        a = w*t
        pos = np.array([2*np.cos(a), 2*np.sin(a), 1.])
        vel = np.array([-0.5*np.sin(a), 0.5*np.cos(a), 0.])
        acc = np.array([-0.125*np.cos(a), -0.125*np.sin(a), 0.])
        return pos, vel, acc, 0., 0.
    if mission == 'maneuver':
        # takeoff 0-8 s; 5 m x in 8-13 s; hover 13-18 s;
        # yaw +90 deg 18-24 s; 5 m y in 24-29 s; hover 29-35 s;
        # slow descent 35-235 s; 6 s settling on the ground.
        zup = segment(t, 0., 8., 1.)
        x = segment(t, 8., 5., 5.)
        yaw = segment(t, 18., 6., np.pi/2)
        y = segment(t, 24., 5., 5.)
        zdown = segment(t, 35., 200., -1.)
        p = np.array([x[0], y[0], zup[0]+zdown[0]])
        v = np.array([x[1], y[1], zup[1]+zdown[1]])
        a = np.array([x[2], y[2], zup[2]+zdown[2]])
        return p, v, a, yaw[0], yaw[1]
    raise ValueError(mission)


def motor_torques(t, state, mission):
    """Position PD -> desired attitude/thrust -> four rotor-speed commands -> motor torques."""
    p, v = state[0:3], state[3:6]
    angles, w_body = state[6:9], state[9:12]
    omega = state[12:16]
    R = rotation(*angles)
    p_ref, v_ref, a_ref, yaw_ref, yaw_rate_ref = target(t, mission)

    a_cmd = a_ref + KP_POS*(p_ref-p) + KD_POS*(v_ref-v)
    # Practical maximum tilt demand; only motor forces still affect the state.
    horizontal = np.linalg.norm(a_cmd[0:2])
    if horizontal > 2.5:
        a_cmd[0:2] *= 2.5/horizontal
    a_cmd[2] = np.clip(a_cmd[2], -4., 4.)

    force = m * (a_cmd + np.array([0., 0., G]))
    z_des = force / np.linalg.norm(force)
    x_yaw = np.array([np.cos(yaw_ref), np.sin(yaw_ref), 0.])
    y_des = np.cross(z_des, x_yaw)
    y_des /= np.linalg.norm(y_des)
    x_des = np.cross(y_des, z_des)
    R_des = np.column_stack((x_des, y_des, z_des))

    # Small-angle orientation error from the rotation matrices.
    skew = 0.5 * (R_des.T @ R - R.T @ R_des)
    angle_error = np.array([skew[2, 1], skew[0, 2], skew[1, 0]])
    w_ref = np.array([0., 0., yaw_rate_ref])
    tau_des = -KP_ATT*angle_error - KD_ATT*(w_body-w_ref)
    thrust_des = max(0., np.dot(force, R[:, 2]))

    desired_sq = MIX_INV @ np.r_[thrust_des, tau_des]
    omega_des = np.sqrt(np.clip(desired_sq, 0., OMEGA_MAX**2))

    # With bounded speed commands, rotor acceleration points inward at either speed limit.
    u = kQ*omega**2 + Jr*(omega_des - omega)/MOTOR_RESPONSE
    return np.clip(u, 0., U_MAX)


def derivative(t, state, mission):
    """17 first-order ODEs: position, velocity, Euler angles, rates, rotor speeds, energy."""
    v = state[3:6]
    phi, theta, psi = state[6:9]
    w_body = state[9:12]
    omega = np.maximum(state[12:16], 0.)
    R = rotation(phi, theta, psi)
    u = motor_torques(t, state, mission)
    thrust_i = kT * omega**2
    thrust = thrust_i.sum()

    force = R @ np.array([0., 0., thrust]) - np.array([0., 0., m*G])
    tau = np.array([
        L*(thrust_i[1]-thrust_i[3]),
        L*(thrust_i[2]-thrust_i[0]),
        u[0]-u[1]+u[2]-u[3],
    ])
    w_dot = np.linalg.solve(I, tau - np.cross(w_body, I @ w_body))
    p_rate, q_rate, r_rate = w_body
    cp, sp = np.cos(phi), np.sin(phi)
    ct = np.cos(theta)
    # Euler rate conversion (omega is body-frame angular velocity).
    euler_dot = np.array([
        p_rate + (q_rate*sp + r_rate*cp)*np.tan(theta),
        q_rate*cp - r_rate*sp,
        (q_rate*sp + r_rate*cp) / ct,
    ])
    omega_dot = (u - kQ*omega**2) / Jr
    power_w = (np.dot(u, omega)/EFFICIENCY) + AVIONICS_W
    return np.r_[v, force/m, euler_dot, w_dot, omega_dot, power_w/3600.]


def simulate(mission, duration):
    times = np.linspace(0., duration, round(duration/DT) + 1)
    data = np.empty((times.size, 17))
    initial = np.zeros(17)  # Maneuver starts at rest with motors off.
    if mission == 'hover':
        initial[2] = 1.
        initial[12:16] = np.sqrt(m*G/(4*kT))
    elif mission == 'circle':
        initial[:6] = [2., 0., 1., 0., 0.5, 0.]
        initial[7] = -np.arctan2(0.125, G)
        initial[12:16] = np.sqrt(m*np.hypot(G, 0.125)/(4*kT))

    def integrate(start, state, grounded=False, event=None):
        def rhs(t, y):
            rates = derivative(t, y, mission)
            if grounded:
                rates[[2, 5]] = 0.  # Ground reaction holds z and vertical speed at zero.
            return rates

        first = np.searchsorted(times, start)
        result = solve_ivp(rhs, (start, duration), state, events=event,
                           t_eval=times[first:], rtol=1e-8, atol=1e-10, max_step=0.1)
        if not result.success:
            raise RuntimeError(f'{mission}: {result.message}')
        if len(result.t):
            data[first:first + len(result.t)] = result.y.T
        if start == duration:
            data[-1] = state
        return result

    if mission != 'maneuver':
        integrate(0., initial)
        return times, data, np.nan, np.nan

    def liftoff(t, y):
        return derivative(t, y, mission)[5]  # Upward thrust first balances weight.

    def touchdown(t, y):
        return y[2] - CONTACT_HEIGHT

    liftoff.terminal = touchdown.terminal = True
    liftoff.direction, touchdown.direction = 1, -1
    spinup = integrate(0., initial, grounded=True, event=liftoff)
    if not spinup.t_events[0].size:
        return times, data, np.nan, np.nan
    flight = integrate(spinup.t_events[0][0], spinup.y_events[0][0], event=touchdown)
    if not flight.t_events[0].size:
        return times, data, np.nan, np.nan

    time = flight.t_events[0][0]
    landed = flight.y_events[0][0].copy()
    speed = abs(landed[5])  # Measure before the impact arrests vertical motion.
    landed[[2, 5]] = 0.
    integrate(time, landed, grounded=True)
    return times, data, speed, time


def plot_history(ax, times, values, labels, ylabel):
    for series, label in zip(values.T, labels):
        ax.plot(times, series, label=label)
    ax.set(xlabel='Time (s)', ylabel=ylabel)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)


def plot_mission(mission, title, times, data, folder):
    fig = plt.figure(figsize=(12, 8), layout='constrained')
    plot_history(fig.add_subplot(221), times, data[:, :3], 'xyz', 'Position (m)')
    plot_history(fig.add_subplot(222), times, data[:, 3:6], ('vx', 'vy', 'vz'), 'Velocity (m/s)')
    plot_history(fig.add_subplot(223), times, np.rad2deg(data[:, 6:9]),
                 ('roll', 'pitch', 'yaw'), 'Euler angles (deg)')

    ax = fig.add_subplot(224, projection='3d')
    if mission == 'hover':
        ax.scatter(*data[0, :3], label='Hover point')
        ax.set(xlim=(-0.2, 0.2), ylim=(-0.2, 0.2), xticks=[-0.1, 0, 0.1], yticks=[-0.1, 0, 0.1])
    else:
        ax.plot(*data[:, :3].T, label='Actual')
        ax.scatter(*data[0, :3], label='Start')
    if mission in ('hover', 'circle'):
        ax.set_zlim(0.9, 1.1)
    if mission == 'circle':
        angle = np.linspace(0, 2*np.pi, 400)
        ax.plot(2*np.cos(angle), 2*np.sin(angle), np.ones_like(angle), '--', label='Target')
    ax.set(xlabel='x (m)', ylabel='y (m)', zlabel='z (m)', title='3D trajectory')
    ax.legend(fontsize=8)
    fig.suptitle(title)
    fig.savefig(folder/f'{mission}_results.png', dpi=170)
    plt.close(fig)

    if mission == 'maneuver':
        early = times <= 45.
        fig, (pos, vel) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, layout='constrained')
        plot_history(pos, times[early], data[early, :3], 'xyz', 'Position (m)')
        plot_history(vel, times[early], data[early, 3:6], ('vx', 'vy', 'vz'), 'Velocity (m/s)')
        pos.set(xlabel='', xlim=(0., 45.))
        fig.suptitle('Multi-Maneuver Flight: First 45 Seconds')
        fig.savefig(folder/'maneuver_detail.png', dpi=170)
        plt.close(fig)


def report(mission, times, data, touchdown_speed, touchdown_time):
    flight_checks = []

    def check(passed, message):
        print(f"  [{'PASS' if passed else 'FAIL'}] {message}")
        return passed

    def flight(passed, message):
        flight_checks.append(check(passed, message))

    def hover(mask, waypoint, label):
        drift = np.linalg.norm(data[mask, :3] - waypoint, axis=1).max()
        peak = np.linalg.norm(data[mask, 3:6], axis=1).max()
        flight(drift <= 0.02 and peak <= 0.01,
               f'{label}: position error {drift:.5f} m, peak speed {peak:.5f} m/s')

    altitude_error = abs(data[:, 2] - 1.)
    horizontal_speed = np.linalg.norm(data[:, 3:5], axis=1)
    if mission in ('hover', 'circle'):
        minimum = 120 if mission == 'hover' else 60
        flight(times[-1] >= minimum, f'Duration {times[-1]:.2f} s (minimum {minimum} s)')
    if mission == 'hover':
        hover(slice(None), [0., 0., 1.], 'Hover at 1 m')
    elif mission == 'circle':
        for label, values, target_value, tolerance, unit in (
            ('Radius', np.linalg.norm(data[:, :2], axis=1), 2., 0.02, 'm'),
            ('Altitude', data[:, 2], 1., 0.02, 'm'),
            ('Speed', horizontal_speed, 0.5, 0.01, 'm/s'),
        ):
            error = abs(values - target_value).max()
            flight(error <= tolerance, f'{label}: mean {values.mean():.4f} {unit},'
                   f' max error {error:.5f} {unit} (limit {tolerance:g})')
    else:
        climb = times <= 8.
        height = data[climb, 2][-1]
        drift = np.linalg.norm(data[climb, :2], axis=1).max()
        flight(abs(data[0, 2]) <= 0.02 and abs(height - 1.) <= 0.02 and drift <= 0.02,
               f'Climb: {data[0, 2]:.5f} to {height:.5f} m, drift {drift:.5f} m')
        for axis, start, stop, hover_end in ((0, 8, 13, 18), (1, 24, 29, 35)):
            leg = (times >= start) & (times <= stop)
            along = data[leg, axis]
            distance = along[-1] - along[0]
            mean_speed = np.trapezoid(horizontal_speed[leg], times[leg]) / (stop - start)
            cross_track = abs(data[leg, 1 - axis] - 5.*axis).max()
            height_error = altitude_error[leg].max()
            flight(abs(distance - 5.) <= 0.05 and abs(mean_speed - 1.) <= 0.02
                   and max(cross_track, height_error) <= 0.02,
                   f'{"XY"[axis]} leg: {distance:.4f} m, {mean_speed:.4f} m/s average,'
                   f' cross-track/altitude errors {cross_track:.5f}/{height_error:.5f} m')
            hover((times >= hover_end - 1) & (times <= hover_end),
                  [5., 5.*axis, 1.], f'Hover {hover_end - 1}-{hover_end} s')

        turn = (times >= 18.) & (times <= 24.)
        yaw = np.rad2deg(data[turn, 8])
        angle, final = yaw[-1] - yaw[0], np.rad2deg(data[-1, 8])
        drift = np.linalg.norm(data[turn, :3] - [5., 0., 1.], axis=1).max()
        flight(max(abs(angle - 90.), abs(final - 90.)) <= 3. and drift <= 0.02,
               f'Left yaw: {angle:.3f} deg, final {final:.3f} deg, drift {drift:.5f} m')

        descent = times >= 35.
        peak = abs(data[descent, 5]).max()
        drift = np.linalg.norm(data[descent, :2] - [5., 5.], axis=1).max()
        flight(np.isfinite(touchdown_time) and peak <= 0.01 and touchdown_speed <= 0.01
               and drift <= 0.02 and abs(data[-1, 2]) <= CONTACT_HEIGHT,
               f'Landing: peak {peak:.6f} m/s, contact {touchdown_speed:.6f} m/s at'
               f' {touchdown_time:.3f} s (limit 0.01 m/s), drift {drift:.5f} m')
    check(all(flight_checks), 'Flight performance')

    speeds = data[:, 12:16]
    torques = np.array([motor_torques(t, s, mission) for t, s in zip(times, data)])
    rpm = 60 / (2*np.pi)
    check(speeds.min() >= 0. and speeds.max() <= OMEGA_MAX
          and torques.min() >= 0. and torques.max() <= U_MAX,
          f'Peak {speeds.max()*rpm:.1f}/{OMEGA_MAX*rpm:.0f} rpm and'
          f' {torques.max():.5f}/{U_MAX:.5f} Nm (model caps)')
    current = (np.sum(torques*speeds, axis=1)/EFFICIENCY + AVIONICS_W) / BATTERY_V
    energy = data[-1, 16]
    check(0. <= energy < USABLE_WH, f'ER3: {energy:.3f} Wh used,'
          f' {USABLE_WH - energy:.3f} Wh left, {current.max():.2f} A peak (pack estimate)')
    return torques


def main():
    folder = Path(__file__).resolve().parent/'ae352_outputs'
    folder.mkdir(exist_ok=True)
    mass_check = 'PASS' if 0.1 <= m <= 10. else 'FAIL'
    print(f'[{mass_check}] ER4 mass: {m:.2f} kg (allowed 0.1-10 kg)')
    print('Assignment targets: 120 s hover at 1 m; 60 s circle at 2 m, 1 m, 0.5 m/s;')
    print('5 m legs at 1 m/s, 90 deg left yaw, and landing at no more than 0.01 m/s.')
    print('Simulation bands: position/drift 0.02 m, hover/circle speed 0.01 m/s,')
    print('leg distance 0.05 m, leg mean speed 0.02 m/s, yaw 3 deg.')
    print(f'Battery budget: {USABLE_WH:.3f} usable Wh per flight (20% reserve).')
    fig, energy_ax = plt.subplots(figsize=(8, 4.5), layout='constrained')
    for order, (mission, duration, title) in enumerate(MISSIONS):
        print(f'\n{title}')
        times, data, speed, touchdown = simulate(mission, duration)
        torques = report(mission, times, data, speed, touchdown)
        plot_mission(mission, title, times, data, folder)
        energy_ax.plot(times, data[:, 16], (':', '--', '-')[order], label=title, zorder=4-order)
        np.savez_compressed(folder/f'{mission}_data.npz', time=times, state=data, motor_torques=torques)
    energy_ax.set(xlabel='Time (s)', ylabel='Energy consumed (Wh)',
                  title=f'Battery Energy ({USABLE_WH:.1f} Wh usable)')
    energy_ax.grid(alpha=0.3)
    energy_ax.legend()
    fig.savefig(folder/'energy_results.png', dpi=170)
    plt.close(fig)
    print(f'\nFigures and simulation data saved in: {folder}')


if __name__ == '__main__':
    main()
