"""AE 352 quadcopter: 6-DOF, torque-driven rotors, three required missions.

Run: python ae352_drone.py
Requires: numpy, matplotlib

Model matches the rotor numbering and equations in AE352_Team_Project.pdf:
1=+body x, 2=+body y, 3=-body x, 4=-body y.
Motor torques u_i change propeller speed; only thrust and moments move the aircraft.
The values below are a plausible preliminary design, NOT a validated digital twin.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import proj3d
from pathlib import Path

# ------------------ Parameters (SI units) ------------------
m = 1.40                       # kg, estimated total mass
G = 9.81                       # m/s^2
L = 0.25                       # m, center to each rotor (11-inch prop clearance)
I = np.diag([0.025, 0.025, 0.045])  # kg m^2, estimated inertias
kT = 1.30e-5                  # N/(rad/s)^2, ~350 gf at 4900 rpm
kQ = 2.15e-7                  # N m/(rad/s)^2, estimated from power data
Jr = 4.0e-5                   # kg m^2, effective rotor inertia estimate
OMEGA_MAX = 650.0             # rad/s, ~6207 rpm, loaded speed limit
U_MAX = 0.18                  # N m, assumed transient motor torque limit
BATTERY_V = 14.8              # V, nominal rating of the example 4S LiPo
BATTERY_AH = 5.2              # Ah, nominal rating (not measured usable capacity)
USABLE_WH = 0.8 * BATTERY_V * BATTERY_AH  # reserve 20% capacity
EFFICIENCY = 0.75             # estimated net motor/ESC efficiency
AVIONICS_W = 5.0              # W, assumed electronics draw
DT = 0.02                     # seconds, RK4 integration step

# Simplest possible two-loop position / attitude PD feedback controller.
KP_POS = np.array([2.5, 2.5, 7.0])
KD_POS = np.array([3.0, 3.0, 5.0])
KP_ATT = np.array([1.00, 1.00, 0.24])
KD_ATT = np.array([0.35, 0.35, 0.18])
MOTOR_RESPONSE = 0.07         # s, rotor speed tracking time constant

# From thrust/moment equations to the FOUR squared motor speeds.
# Columns correspond to rotors +x, +y, -x, -y.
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


def from_rotation(R):
    """Extract roll, pitch, yaw from rotation (all maneuvers avoid singularities)."""
    phi = np.arctan2(R[2, 1], R[2, 2])
    theta = np.arcsin(np.clip(-R[2, 0], -1.0, 1.0))
    psi = np.arctan2(R[1, 0], R[0, 0])
    return np.array([phi, theta, psi])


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

    # Actual control INPUTS are four MOTOR TORQUES (not position or rotor speed).
    # Jr*omega_dot = u - kQ*omega^2, as in the team report.
    u = kQ*omega**2 + Jr*(omega_des - omega)/MOTOR_RESPONSE
    u = np.clip(u, 0., U_MAX)
    return u


def derivative(t, state, mission):
    """17 first-order ODEs: position, velocity, Euler angles, rates, rotor speeds, energy."""
    p, v = state[0:3], state[3:6]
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
    times = np.arange(0., duration + DT/2, DT)
    data = np.zeros((len(times), 17))
    hover_speed = np.sqrt(m*G/(4*kT))
    data[0, 12:16] = hover_speed
    if mission == 'hover':
        data[0, 2] = 1.
    elif mission == 'circle':
        data[0, 0:3] = [2., 0., 1.]
        data[0, 3:6] = [0., 0.5, 0.]
        # Begin on the steady circular trajectory, with the required inward tilt.
        tilt = -np.arctan2(0.125, G)
        data[0, 7] = tilt
        data[0, 12:16] = np.sqrt(m*np.hypot(G, 0.125)/(4*kT))
    elif mission == 'maneuver':
        # From ground, motors are initially off and spin up using commanded torques.
        data[0, 12:16] = 0.

    touchdown_speed = np.nan
    touchdown_time = np.nan
    for j, t in enumerate(times[:-1]):
        s = data[j]
        a = derivative(t, s, mission)
        b = derivative(t+DT/2, s+DT*a/2, mission)
        c = derivative(t+DT/2, s+DT*b/2, mission)
        d = derivative(t+DT, s+DT*c, mission)
        nxt = s + DT*(a+2*b+2*c+d)/6
        nxt[12:16] = np.clip(nxt[12:16], 0., OMEGA_MAX)
        if mission == 'maneuver' and t >= 35. and nxt[2] <= 1e-4:
            # Treat the last 0.1 mm as contact with the ground.
            if np.isnan(touchdown_speed) and s[2] > 1e-4:
                touchdown_speed = abs(nxt[5])
                touchdown_time = t+DT
            nxt[2] = 0.
            nxt[5] = max(0., nxt[5])
        elif nxt[2] < 0:
            nxt[2] = 0.
            nxt[5] = max(0., nxt[5])
        data[j+1] = nxt
    return times, data, touchdown_speed, touchdown_time


def plot_mission(mission, times, data, out_dir):
    labels = {'hover': 'Hover', 'circle': 'Circular Flight', 'maneuver': 'Multi-Maneuver Flight'}
    fig = plt.figure(figsize=(12, 8))
    ax1 = fig.add_subplot(221)
    ax2 = fig.add_subplot(222)
    ax3 = fig.add_subplot(223)
    ax4 = fig.add_subplot(224, projection='3d')
    trajectory_labels = []
    for i, label in enumerate(('x','y','z')):
        ax1.plot(times, data[:,i], label=label)
        ax2.plot(times, data[:,i+3], label='v'+label)
    for i, label in enumerate(('roll','pitch','yaw')):
        ax3.plot(times, np.rad2deg(data[:,i+6]), label=label)
    ax1.set(xlabel='Time (s)', ylabel='Position (m)', title='Position')
    ax2.set(xlabel='Time (s)', ylabel='Velocity (m/s)', title='Velocity')
    ax3.set(xlabel='Time (s)', ylabel='Angle (deg)', title='Euler Angles')
    if mission == 'hover':
        ax4.scatter([0.], [0.], [1.], label='Hover point', s=40)
        ax4.set_xlim(-0.2, 0.2)
        ax4.set_ylim(-0.2, 0.2)
        ax2.set_ylim(-0.05, 0.05)
        ax3.set_ylim(-0.5, 0.5)
    else:
        ax4.plot(*[data[:,i] for i in range(3)], label='Actual')
        if mission == 'circle':
            # Mark the initial position requested for the circular-flight result.
            ax4.scatter(*data[0, 0:3], color='tab:green', marker='o', s=55,
                        label='Start position', zorder=5)
            trajectory_labels.append(('Start', data[0, 0:3], 'tab:green', (7, -5), 'left'))
        elif mission == 'maneuver':
            # Mark the major maneuver events on the 3D trajectory.
            events = (
                ('Start', 0.0, 'tab:green', (7, 5), 'left'),
                ('End of climb', 8.0, 'tab:orange', (7, 5), 'left'),
                ('Yaw (90 deg)', 24.0, 'tab:red', (-12, -13), 'center'),
                ('Start of descent', 35.0, 'tab:purple', (-7, 5), 'right'),
                ('End', times[-1], 'black', (-7, 5), 'right'),
            )
            for label, event_time, color, offset, alignment in events:
                event_index = np.argmin(np.abs(times - event_time))
                point = data[event_index, 0:3]
                ax4.scatter(*point, color=color, marker='o', s=48,
                            label=label, zorder=5)
                trajectory_labels.append((label, point, color, offset, alignment))
    if mission in ('hover', 'circle'):
        ax4.set_zlim(0.9, 1.1)
    if mission == 'circle':
        a = np.linspace(0, 2*np.pi, 400)
        ax4.plot(2*np.cos(a),2*np.sin(a),np.ones_like(a),'--',label='Target circle',alpha=.65)
    ax4.set(xlabel='x (m)', ylabel='y (m)', zlabel='z (m)', title='3D Trajectory')
    for ax in (ax1,ax2,ax3):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(labels[mission], fontsize=15)
    fig.tight_layout(rect=(0., 0., 0.82, 1.))
    # Offset labels in screen space so the rightmost ones stay inside the plot.
    projection = ax4.get_proj()
    for label, point, color, offset, alignment in trajectory_labels:
        x, y, _ = proj3d.proj_transform(*point, projection)
        ax4.annotate(label, (x, y), xytext=offset, textcoords='offset points',
                     ha=alignment, va='center', color=color)

    # Center the legend on the 3D panel, beyond its tick labels and annotations.
    fig.canvas.draw()
    panel = ax4.get_position()
    bounds = ax4.get_tightbbox().transformed(fig.transFigure.inverted())
    handles, legend_labels = ax4.get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc='center left',
               bbox_to_anchor=(bounds.x1 + 0.02, (panel.y0 + panel.y1) / 2),
               fontsize=8, borderaxespad=0.)
    fig.savefig(out_dir/f'{mission}_results.png', dpi=170)
    plt.close(fig)


def plot_maneuver_detail(times, data, out_dir):
    early = times <= 45.
    fig, (position_ax, velocity_ax) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for i, axis in enumerate(('x', 'y', 'z')):
        position_ax.plot(times[early], data[early, i], label=axis)
        velocity_ax.plot(times[early], data[early, i + 3], label=f'v{axis}')
    position_ax.set(ylabel='Position (m)', xlim=(0., 45.))
    velocity_ax.set(xlabel='Time (s)', ylabel='Velocity (m/s)')
    for ax in (position_ax, velocity_ax):
        ax.grid(alpha=0.3)
        ax.legend(loc='upper left')
    fig.suptitle('Multi-Maneuver Flight: First 45 Seconds')
    fig.tight_layout()
    fig.savefig(out_dir/'maneuver_detail.png', dpi=170)
    plt.close(fig)


def report(mission, times, data, touchdown_speed, touchdown_time):
    # Numerical acceptance bands for this simulation; the project gives no
    # tracking tolerances. The 0.01 m/s landing limit is used as written.
    checks = []

    def check(label, passed):
        checks.append(passed)
        print(f"  [{'PASS' if passed else 'FAIL'}] {label}")

    altitude_error = abs(data[:, 2] - 1.)
    speed = np.linalg.norm(data[:, 3:6], axis=1)
    duration = times[-1] - times[0]
    if mission == 'hover':
        position_error = np.linalg.norm(data[:, :3] - [0, 0, 1], axis=1).max()
        check(f'Hover duration {duration:.2f} s (minimum 120 s)', duration >= 120.)
        check(f'At (0, 0, 1) m: max position error {position_error:.5f} m'
              f' (limit 0.02 m); peak speed {speed.max():.5f} m/s (limit 0.01 m/s)',
              position_error <= 0.02 and speed.max() <= 0.01)
    elif mission == 'circle':
        radius = np.linalg.norm(data[:, :2], axis=1)
        horizontal_speed = np.linalg.norm(data[:, 3:5], axis=1)
        check(f'Circle duration {duration:.2f} s (minimum 60 s)', duration >= 60.)
        for name, values, goal, tolerance, unit in (
            ('Radius', radius, 2., 0.02, 'm'),
            ('Altitude', data[:, 2], 1., 0.02, 'm'),
            ('Horizontal speed', horizontal_speed, 0.5, 0.01, 'm/s'),
        ):
            error = abs(values - goal).max()
            check(f'{name}: mean {values.mean():.4f} {unit}; max error from {goal:g} {unit}'
                  f' = {error:.5f} {unit} (limit {tolerance:g} {unit})', error <= tolerance)
    else:
        climb = times <= 8.
        climb_height = data[climb, 2][-1]
        climb_drift = np.linalg.norm(data[climb, :2], axis=1).max()
        check(f'Vertical climb: {data[0, 2]:.5f} to {climb_height:.5f} m;'
              f' max horizontal drift {climb_drift:.5f} m (0.02 m tolerance)',
              abs(data[0, 2]) <= 0.02 and abs(climb_height - 1.) <= 0.02 and climb_drift <= 0.02)
        for axis, column, start, stop in [('x', 0, 8, 13), ('y', 1, 24, 29)]:
            first = np.argmin(abs(times - start))
            last = np.argmin(abs(times - stop))
            leg = slice(first, last + 1)
            leg_times = times[leg]
            duration = leg_times[-1] - leg_times[0]
            displacement = data[last, column] - data[first, column]
            horizontal_speed = np.linalg.norm(data[leg, 3:5], axis=1)
            average_speed = np.dot(np.diff(leg_times),
                                   (horizontal_speed[:-1] + horizontal_speed[1:]) / 2) / duration
            cross_track = abs(data[leg, 1 - column] - 5. * column).max()
            height_error = altitude_error[leg].max()
            check(f'{axis.upper()} leg ({start}-{stop} s): {displacement:.4f} m net in {duration:.2f} s;'
                  f' net rate {displacement / duration:.4f}, mean speed {average_speed:.4f} m/s'
                  ' (5 +/- 0.05 m, 1 +/- 0.02 m/s)',
                  abs(displacement - 5.) <= 0.05 and abs(average_speed - 1.) <= 0.02)
            check(f'  Straight and level: max cross-track / altitude error'
                  f' {cross_track:.5f} / {height_error:.5f} m (limit 0.02 m each)',
                  max(cross_track, height_error) <= 0.02)

            # Verify a settled hover in the final second before the next phase.
            hover_end = 18 if column == 0 else 35
            hover = (times >= hover_end - 1) & (times <= hover_end)
            waypoint = [5., 5. * column, 1.]
            hover_error = np.linalg.norm(data[hover, :3] - waypoint, axis=1).max()
            hover_speed = speed[hover].max()
            check(f'  Settled hover ({hover_end - 1}-{hover_end} s):'
                  f' max position error {hover_error:.5f} m (limit 0.02),'
                  f' max speed {hover_speed:.5f} m/s (limit 0.01)',
                  hover_error <= 0.02 and hover_speed <= 0.01)

            if column == 0:
                yaw = (times >= 18.) & (times <= 24.)
                yaw_turn = np.rad2deg(data[yaw, 8][-1] - data[yaw, 8][0])
                yaw_drift = np.linalg.norm(data[yaw, :3] - waypoint, axis=1).max()
                final_yaw = np.rad2deg(data[-1, 8])
                check(f'Left turn: {yaw_turn:.3f} deg at second leg start,'
                      f' final yaw {final_yaw:.3f} deg (90 +/- 3 deg);'
                      f' max position error during turn {yaw_drift:.5f} m (limit 0.02)',
                      abs(yaw_turn - 90.) <= 3. and abs(final_yaw - 90.) <= 3. and yaw_drift <= 0.02)

        descent = times >= 35.
        max_vertical_speed = abs(data[descent, 5]).max()
        landing_drift = np.linalg.norm(data[descent, :2] - [5, 5], axis=1).max()
        check(f'Vertical landing: max vertical speed {max_vertical_speed:.6f} m/s;'
              f' touchdown {touchdown_speed:.6f} m/s at {touchdown_time:.2f} s'
              ' (limit 0.01 m/s for both);'
              f' horizontal error {landing_drift:.5f} m (limit 0.02)',
              np.isfinite(touchdown_time) and max_vertical_speed <= 0.01
              and touchdown_speed <= 0.01 and landing_drift <= 0.02 and abs(data[-1, 2]) <= 1e-4)
        print('  Final x, y, z (m):', np.round(data[-1, :3], 5))
    print(f"  Flight performance: {'PASS' if all(checks) else 'FAIL'} (simulation tolerances)")

    speeds = data[:,12:16]
    torques = np.array([motor_torques(t,s,mission) for t,s in zip(times,data)])
    current_est = (np.sum(torques*speeds,axis=1)/EFFICIENCY+AVIONICS_W)/BATTERY_V
    rpm = 60 / (2 * np.pi)
    check(f'Peak rotor speed {speeds.max() * rpm:.1f} / {OMEGA_MAX * rpm:.1f} rpm;'
          f' peak motor torque {torques.max():.5f} / {U_MAX:.5f} Nm (model caps)',
          speeds.min() >= 0. and speeds.max() <= OMEGA_MAX
          and torques.min() >= 0. and torques.max() <= U_MAX)
    print(f'  Estimated peak battery current: {current_est.max():.2f} A')
    check(f'ER3 battery energy: {data[-1, 16]:.3f} / {USABLE_WH:.3f} Wh estimated usable'
          ' (per flight, 20% reserve)', 0. <= data[-1, 16] < USABLE_WH)
    return torques


def main():
    folder = Path(__file__).resolve().parent/'ae352_outputs'
    folder.mkdir(exist_ok=True)
    print('Model: 6-DOF with gravity, four rotor thrusts, and four motor torque inputs.')
    print('Yaw includes direct motor reaction torque per the team report.')
    mass_check = 'PASS' if 0.1 <= m <= 10. else 'FAIL'
    print(f'ER4 mass range: {m:.2f} kg (0.1-10 kg: {mass_check}); arm {L:.2f} m, props 11 in.')
    print(f'Example battery: {BATTERY_V:g} V, {BATTERY_AH:g} Ah nominal.')
    print('Motor limits and usable battery energy are model estimates, not verified hardware limits.')
    print('Hover speed:',round(np.sqrt(m*G/(4*kT))*60/(2*np.pi)),'rpm')
    energy_curves = []
    for mission, duration in [('hover',120), ('circle',60), ('maneuver',241)]:
        times, data, touchdown_speed, touchdown_time = simulate(mission,duration)
        print('\n',mission.upper())
        motor = report(mission, times, data, touchdown_speed, touchdown_time)
        plot_mission(mission,times,data,folder)
        if mission == 'maneuver':
            plot_maneuver_detail(times, data, folder)
        energy_curves.append((mission, times, data[:,16]))
        # Retain original integration outputs (including all four rotor speeds & energy).
        np.savez_compressed(folder/f'{mission}_data.npz', time=times, state=data, motor_torques=motor)
    # One extra plot to check ER3 (battery use across the three missions).
    plt.figure(figsize=(8,4.5))
    for mission, times, energy in energy_curves:
        plt.plot(times, energy, label=mission.capitalize())
    plt.xlabel('Time (s)')
    plt.ylabel('Energy consumed (Wh)')
    plt.title(f'Battery Energy (usable capacity: {USABLE_WH:.1f} Wh)')
    plt.grid(alpha=.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(folder/'energy_results.png', dpi=170)
    plt.close()
    print('\nFigures and simulation data saved in:',folder)


if __name__ == '__main__':
    main()
