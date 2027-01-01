# The maths behind the two drivers

Both drivers control the same simulated car, 25 times a second. This page covers the car's state and equations, what each
driver sees and does, how the LQR is built, and why we use both. For results, see the [README](README.md).

| | Self-taught (RL) | LQR |
|---|---|---|
| **Input** | 60 numbers: the car's motion, room to each side, and the next 300 m of road | 6 numbers: how far the car is from the plan at this point on the track |
| **Output** | steering angle and pedal | steering rate and pedal |
| **Form** | neural network, about 82,000 parameters | a 2×6 table of gains for every 3 m of road |
| **Aims for** | most distance covered, without going off | staying close to a planned lap |
| **Needs first** | hours of practice | the car's equations and a planned lap for each track |

## The state

The car is described relative to the centre line of the track. `s` is the distance along it, and κ(s) is its curvature
there (1/radius, positive to the left).

```math
x = [\,v_x,\; v_y,\; r,\; n,\; \mu,\; \delta\,]^\top \qquad u = [\,\dot\delta,\; p\,]^\top
```

| State | Meaning | Unit |
|---|---|---|
| v_x, v_y | speed forward and sideways, as seen from the car | m/s |
| r | how fast the car is turning (yaw rate) | rad/s |
| n | distance to the left of the centre line | m |
| μ | angle between the car and the centre line | rad |
| δ | front wheel angle, up to ±0.35 | rad |

| Control | Meaning | Limits |
|---|---|---|
| δ̇ | how fast the front wheels turn | ±1 rad/s |
| p | pedal: −1 is full brake, +1 full throttle | −1 to 1 |

`s` isn't in the state because it only says where on the track we are. The simulator keeps it separately.

## The car's equations

This is a "bicycle" model: each axle's two tyres are treated as one. The code is [`car.py`](car.py), and the numbers are a
GT car's: mass m = 1,300 kg, yaw inertia I = 1,800 kg m², and axles a = 1.25 m ahead of and b = 1.45 m behind the centre of mass.

**Motion.** F_x and F_y are tyre forces along and across each wheel, at the front (f) and rear (r):

```math
\dot v_x = \tfrac{1}{m}(F_{xr} + F_{xf}\cos\delta - F_{yf}\sin\delta - F_{\text{drag}}) + v_y r
```

```math
\dot v_y = \tfrac{1}{m}(F_{yr} + F_{xf}\sin\delta + F_{yf}\cos\delta) - v_x r
```

```math
\dot r = \tfrac{1}{I}\big(a\,(F_{yf}\cos\delta + F_{xf}\sin\delta) - b\,F_{yr}\big)
```

**Position on the track:**

```math
\dot s = \frac{v_x\cos\mu - v_y\sin\mu}{1 - n\kappa(s)} \qquad \dot n = v_x\sin\mu + v_y\cos\mu \qquad \dot\mu = r - \kappa(s)\,\dot s
```

**Tyres.** A tyre pushes sideways when it points slightly away from where it is going. That angle is the slip angle α:

```math
\alpha_f = \delta - \arctan\frac{v_y + a r}{v_x} \qquad \alpha_r = -\arctan\frac{v_y - b r}{v_x}
```

```math
F_y = \underbrace{\sqrt{(\mu_t F_z)^2 - F_x^2}}_{\text{grip left after braking or power}}\;\sin\big(1.9\arctan(10\,\alpha)\big)
```

The force peaks at about 6° of slip and then falls, which is why a car that slides too far is hard to catch. Here μ_t is the
tyre's friction coefficient (not the angle μ), and F_z is the weight on the axle.

**Weight on each axle.** F_z is the car's weight, plus downforce growing with v_x², plus a shift of weight: to the front under
braking and to the rear under power. Cornering moves weight from the inside tyres to the outside ones. The more load a tyre
carries, and the less evenly a pair shares it, the lower μ_t gets.

**Engine and drag.** The rear wheels get at most 380 kW. Engine and brakes can use up to 95% of the grip. Air drag grows with speed
squared, and the tyres add a small rolling drag.

The simulator steps these equations every 10 ms in training and every 5 ms in tests.

## LQR: follow a planned lap

### 1. Plan the lap

An optimiser ([`best.py`](best.py)) finds the state x\* and control u\* at every 3 m that minimise the lap time:

```math
\min \int \frac{ds}{\dot s} \quad\text{subject to the car's equations, the white lines and the control limits}
```

For the LQR, the plan leaves something in hand: it counts on 3% less grip, stays 0.6 m further from the white lines and keeps
slip under 4.3°. **Being fast comes from this plan, not from the LQR.**

### 2. Measure errors by distance, not time

The plan says what the car should be doing at each point on the track, so we ask how the state changes per metre:

```math
\frac{dx}{ds} = \frac{f(x, u, \kappa(s))}{\dot s} = g(x, u, s)
```

If the car is running late, it still compares itself with the plan for where it is now, and doesn't chase a moving target.

### 3. Linearise

The equations are curved, but close to the plan a straight-line approximation is good. With errors
e = x − x\* and v = u − u\*:

```math
\frac{de}{ds} \approx J_x(s)\,e + J_u(s)\,v \qquad J_x = \frac{\partial g}{\partial x}\Big|_{x^*,u^*} \quad J_u = \frac{\partial g}{\partial u}\Big|_{x^*,u^*}
```

PyTorch works these slopes out exactly from the code (automatic differentiation), at each of the roughly 2,000 points on the lap.
Then we turn them into 3 m steps, holding the control constant over each (h = 3 m):

```math
e_{i+1} = A_i\,e_i + B_i\,v_i \qquad
\begin{bmatrix} A_i & B_i \\ 0 & I \end{bmatrix} = \exp\left(h\begin{bmatrix} J_x & J_u \\ 0 & 0 \end{bmatrix}\right)
```

**A real example:** a corner at Suzuka, 66 m radius, at 131 km/h. The rows of both, and the
columns of A, are in the order v_x, v_y, r, n, μ, δ. The columns of B are steering rate and pedal:

```math
A = \begin{bmatrix}
1.003 & 0.028 & -0.194 & 0.004 & 0.018 & -0.795\\
-0.029 & 0.899 & -2.496 & 0 & -0.002 & -1.060\\
0 & 0 & 0.841 & 0 & 0 & 2.090\\
0.002 & 0.075 & 0.004 & 1.002 & 2.883 & 0.078\\
-0.001 & 0 & 0.072 & 0 & 0.998 & 0.085\\
0 & 0 & 0 & 0 & 0 & 1
\end{bmatrix}
\quad
B = \begin{bmatrix}
-0.029 & 1.158\\
-0.003 & 0.616\\
0.085 & -0.387\\
0.002 & 0.005\\
0.002 & -0.016\\
0.079 & 0
\end{bmatrix}
```

The car is braking into a left-hander here. You can read the physics off the matrices. In the n row, 2.883 under μ says that pointing 0.1 rad too far left puts the car
about 0.29 m further left after 3 m. In the r row, 2.090 under δ says that more steering makes the car turn faster.

### 4. Choose the correction

The LQR picks the corrections that make this total as small as possible:

```math
J = \sum_i \left(e_i^\top Q\, e_i + v_i^\top R\, v_i\right)
```

Q says how much each error matters, and R how much each correction costs. So it balances **staying on the plan** against
**not jerking the controls**. Lap time isn't in there.

| Error | Counts as much as 1 m/s too fast |
|---|---|
| sideways speed | 3.3 m/s |
| yaw rate | 0.067 rad/s |
| offset | 0.2 m |
| heading | 0.03 rad |
| front wheel angle | 0.05 rad |

Those are the diagonal of Q: one over each number, squared, times 0.1. R does the same with 0.5 rad/s of steering rate and 0.3 of
pedal, without the 0.1. These were tuned on the 21 practice tracks.

The answer comes from working backwards round the lap (the Riccati recursion), three times round so that the end joins the start:

```math
K_i = (R + B_i^\top S_{i+1} B_i)^{-1} B_i^\top S_{i+1} A_i \qquad S_i = Q + A_i^\top S_{i+1}(A_i - B_i K_i)
```

### 5. Drive

All of that happens before the car moves. On the track, each decision is one small multiplication:

```math
u = u^*(s) - K(s)\,\big(x - x^*(s)\big)
```

In the same Suzuka corner, K is:

| | v_x | v_y | r | n | μ | δ |
|---|---|---|---|---|---|---|
| steering rate | 0.030 | 0.151 | 0.891 | 0.297 | 9.123 | 7.358 |
| pedal | 0.102 | −0.090 | −0.886 | −0.178 | −6.922 | −2.444 |

So 1 m/s too fast takes 0.10 off the pedal, and 0.2 m too far left steers right at 0.06 rad/s. The −6.922 looks odd: pointing too
far left eases off the brake. That is right, because less braking puts less weight on the front tyres, so the car turns in less.

Two practical details: the errors are capped before multiplying, because the straight-line approximation fails far from the plan,
and u\* and K are read about 25 ms ahead, because each control is held for 40 ms. The error still uses the plan at the car's
current place.

## The self-taught driver

### Inputs

| Numbers | What |
|---|---|
| 5 | v_x, v_y, r, μ, δ |
| 1 | the last pedal position |
| 2 | room to the left and right white lines |
| 2 | the forward and sideways push a driver would feel |
| 30 | curvature of the road ahead, out to 300 m, closer together nearby |
| 20 | width of the road left and right of the centre line, at 10 of those points |

That makes 60. It is never given a racing line, a target speed, the lap time or the grip.

### Outputs

The network has two hidden layers of 256. It gives two numbers, cut off at −1 and 1: a front wheel angle, as a share of what's sensible at
that speed, and the pedal. The simulator turns the wheels towards that angle at up to 1 rad/s.

### What it optimises

Each decision (40 ms) earns:

```math
\text{reward} = 0.02 \times \text{metres gained} - \text{cost near a white line} - 0.002\,\dot\delta^2 - 1\ \text{if it goes off}
```

- **Near a white line:** the cost is 0.25 at the line and grows past it. It starts 40 cm before the line, or 15 cm in the last part of
  practice at one track. The first stage of learning (PPO, below) has no such cost.
- **Going off** or spinning ends the run. After the first stage, a car may cross the line by up to a metre before that.

Metres gained in a fixed time is speed, so this rewards going fast. Later rewards count slightly less: with the last
settings, one 20 seconds away counts about a third as much as one now.

### How it learns

It starts with trial and error (PPO). Then it uses the same fact as the LQR, that the car's equations have slopes, but differently:
PyTorch works backwards through 48 decisions (about 2 seconds) of driving and asks how each network weight changed the total
reward. A second network, used only in training, estimates what comes after those 2 seconds.

So both drivers use the slope of the physics. The LQR uses it once, around one planned lap, to get a table of gains. The
self-taught driver uses it millions of times, all over the track and at all sorts of speeds, to train a network.

## Why both?

**Why an LQR?** It's the standard tool for following a known path with a known model. It's quick to compute and easy to inspect, and
it gives a fair yardstick: without it, "3% off the fastest possible lap" would be hard to judge.

**Why RL?**
- **It finds its own line.** The LQR can't be quicker than its plan for long, and the plan has to leave a margin.
- **It doesn't rely on small errors.** The LQR's straight-line approximation fails once the car slides. The network has
  practised in those states.
- **One network can drive tracks it has never seen**, though about 8% off and not always staying on. The LQR needs a new plan for each.
- **It can take on goals that are hard to plan for**, like racing another car. That's what we're trying next.

**Where the LQR is better:** it's quicker when the track is 3% more slippery, it needs no practice, and you can see why it does what it does.

**What about MPC?** Model predictive control re-plans the next few seconds at every step. It would probably be a stronger classical
opponent than LQR, but it takes more computing at each decision. We haven't tried it.
