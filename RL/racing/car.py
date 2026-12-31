"""The car: a single-track ("bicycle") model with tyre grip, downforce, drag and an engine power limit.

The same equations run in two places: in PyTorch, for thousands of cars learning at once (drive.py), and in CasADi,
to work out the fastest possible lap for comparison (best.py). Pass the matching maths module as M.

The car is placed on the track by how far along the centre line it is (s), how far to the left of it (n) and its
angle to it (mu). That's all the track the physics needs: the curvature at s.

    state    vx, vy  speed forward and sideways (m/s), in the car's frame
             r       yaw rate (rad/s)
             n, mu   offset to the left (m) and heading relative to the centre line (rad)
             delta   front wheel angle (rad)
    control  rate    how fast the front wheels turn (rad/s)
             pedal   -1 full brake, 0 coasting, 1 full throttle
"""
import math

# About a GT racing car: 1,300 kg with driver, 380 kW, slick tyres and a moderate amount of downforce.
MASS, YAW_INERTIA = 1300.0, 1800.0          # kg, kg m^2
FRONT, REAR = 1.25, 1.45                    # centre of mass to front and rear axle (m)
WIDTH = 2.0                                 # m: the whole car must stay between the white lines
POWER = 380e3                               # W at the rear wheels
GRIP = 1.5                                  # tyre friction coefficient
PEAK_B, PEAK_C = 10.0, 1.9                  # tyre curve: grip peaks at about 6 degrees of slip
DOWNFORCE, DRAG, AERO_FRONT = 3.0, 0.9, 0.45  # lift and drag areas (m^2), share of downforce on the front axle
ROLLING = 0.015                             # rolling resistance coefficient
MAX_STEER, MAX_RATE = 0.35, 1.0             # front wheel angle (rad) and how fast it can change (rad/s)
AIR, G = 1.225, 9.81
WHEELBASE = FRONT+REAR

def soft_pos(x, eps=1e-4): return 0.5*(x+(x*x+eps)**0.5)          # smooth max(x, 0)
def soft_min(a, b, eps): return 0.5*(a+b-((a-b)**2+eps)**0.5)       # smooth min(a, b)

def derivatives(vx, vy, r, n, mu, delta, rate, pedal, kappa, M, grip=GRIP):
    """Time derivatives of the state, and ds/dt, the speed along the centre line."""
    q = 0.5*AIR*vx*vx
    fz_f = MASS*G*REAR/WHEELBASE + q*DOWNFORCE*AERO_FRONT        # weight on each axle (N), with downforce
    fz_r = MASS*G*FRONT/WHEELBASE + q*DOWNFORCE*(1-AERO_FRONT)
    throttle, brake = soft_pos(pedal), soft_pos(-pedal)
    drive = soft_min(POWER/(5+soft_pos(vx-5)), 0.95*grip*fz_r, 1e4)  # engine power, or rear grip at low speed
    fx_f = -brake*0.95*grip*fz_f                                 # braking shared to suit the load on each axle
    fx_r = throttle*drive - brake*0.95*grip*fz_r
    a_f = delta - M.atan2(vy+FRONT*r, vx)                        # tyre slip angles
    a_r = -M.atan2(vy-REAR*r, vx)
    # Grip left for cornering after braking or accelerating (friction ellipse), shaped by the tyre curve
    fy_f = grip*fz_f*soft_pos(1-(fx_f/(grip*fz_f))**2)**0.5*M.sin(PEAK_C*M.atan(PEAK_B*a_f))
    fy_r = grip*fz_r*soft_pos(1-(fx_r/(grip*fz_r))**2)**0.5*M.sin(PEAK_C*M.atan(PEAK_B*a_r))
    resist = 0.5*AIR*DRAG*vx*vx + ROLLING*MASS*G
    cd, sd = M.cos(delta), M.sin(delta)
    dvx = (fx_r + fx_f*cd - fy_f*sd - resist)/MASS + vy*r
    dvy = (fy_r + fx_f*sd + fy_f*cd)/MASS - vx*r
    dr = (FRONT*(fy_f*cd + fx_f*sd) - REAR*fy_r)/YAW_INERTIA
    ds = (vx*M.cos(mu) - vy*M.sin(mu))/(1-n*kappa)
    dn = vx*M.sin(mu) + vy*M.cos(mu)
    dmu = r - kappa*ds
    return (dvx, dvy, dr, dn, dmu, rate), ds

def top_speed():
    """Flat-out speed on a straight (m/s): where drive force meets drag."""
    lo, hi = 10.0, 150.0
    for _ in range(60):
        v = (lo+hi)/2
        (dvx, *_), _ = derivatives(v, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, math)
        lo, hi = (v, hi) if dvx > 0 else (lo, v)
    return v

if __name__ == "__main__":
    print(f"top speed {top_speed()*3.6:.0f} km/h")
