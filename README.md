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

- The planner plans the next 0.35 s of movement, about 150 times a second on a laptop.
- The controller turns the latest plan into joint commands, 333 times a second.
- Position tracking uses a contact-aided invariant Kalman filter on motion sensors, joint angles and foot contacts.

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
