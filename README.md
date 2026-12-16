# Go1 Walking MPC

![The robot walking to a target](docs/media/walk.gif)

A simulated Unitree Go1 robot dog that walks to a target. C++ implementation of [Whole-Body Model-Predictive Control of Legged Robots with MuJoCo](https://arxiv.org/abs/2503.04613).

## Method

```mermaid
flowchart LR
  target([Target]) --> planner[Planner]
  planner -- plan --> controller[Controller]
  controller -- joint commands --> robot[Simulated robot]
  robot -- noisy sensors --> tracking[Position tracking]
  tracking -- position --> planner
  tracking --> controller
```

- The planner uses iLQR. It picks targets for 12 joints over the next 0.35 s, up to about 150 times a second on a laptop.
- Foot contact uses a custom Newton solver, and most derivatives are calculated directly through it.
- The controller turns the latest plan into joint commands 333 times a second, and corrects for drift from the plan.
- Position tracking uses a contact-aided invariant Kalman filter on motion sensors, joint angles and foot contacts.
- The planner, controller and simulator run at the same time on separate threads.

## Results

- Walks 4 m in about 9 seconds, at up to 0.5 m/s.
- Position estimate stays within 1.5 cm of the true position over the walk.
- Picks the same steps as the authors' code over 20 plans in a row.

## Build and run

Ubuntu with `clang`, `cmake`, `ninja-build` and [uv](https://docs.astral.sh/uv/).

```
make setup   # download the robot model and libraries
make view    # walk 4 m and open the viewer
make test    # run the tests
```

## Next phase

- Push recovery
- Carrying a payload
- Rough ground
- More accurate position tracking while trotting
