#include "control.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>

#include <Eigen/Core>
#include <mujoco/mujoco.h>

#include "estimate.hpp"
#include "model.hpp"
#include "msg.hpp"
#include "policy.hpp"

namespace legged {

namespace {

constexpr float kServoKp = 100.F;

}  // namespace

LowCmd servo(const Ctrl& q, std::uint32_t tick) {
  LowCmd cmd{.tick = tick, .motor = {}};
  std::ranges::transform(q, cmd.motor.begin(), [](double target) {
    return MotorCmd{.q = static_cast<float>(target),
                    .dq = 0.F,
                    .tau = 0.F,
                    .kp = kServoKp,
                    .kd = 0.F};
  });
  return cmd;
}

std::unique_ptr<Control> control_make(const mjModel& planning) {
  auto control = std::make_unique<Control>();
  control->model = &planning;
  control->kin = data_make(planning);
  control->cfg = inekf_config(planning);
  control->fallback_q = view<kNu>(home_ctrl(planning).data());
  control->held = servo(control->fallback_q, 0);
  return control;
}

bool control_reset(Control& control, const TimedState& x0) {
  if (!inekf_init(control.filter, x0.x, control.cfg)) {
    return false;
  }
  control.estimate = x0;
  control.commands = 0;
  control.ready = true;
  return true;
}

void control_tick(Control& control, const Plan* plan, const LowState& sensed,
                  LowCmd& cmd, const TimedState* known) {
  if (!control.ready) {
    control.held = servo(control.fallback_q, sensed.tick);
    cmd = control.held;
    return;
  }

  // Samples control never read (realtime only): the filter covers their
  // ticks with the last IMU reading it saw, so it stays on the plant's clock.
  if (control.commands > 0 && sensed.tick > control.last_tick + 1) {
    const std::uint32_t missed = sensed.tick - control.last_tick - 1;
    control.propagated =
        inekf_propagate(control.filter, control.last_imu, missed * kPlantDt,
                        control.cfg, control.spin);
  }

  const JointReadings joints = joint_readings(sensed);
  const Legs legs = leg_kinematics(*control.model, *control.kin, joints.q);
  control.spin = foot_spin(legs, joints.dq);
  inekf_correct(control.filter, sensed, legs, control.cfg);
  control.estimate = {.time = sensed.tick * kPlantDt,
                      .x = inekf_output(control.filter, sensed)};

  if (control.commands % kFeedbackEvery == 0) {
    const TimedState& state = known != nullptr ? *known : control.estimate;
    Ctrl u;
    feedback(*control.model, plan, state.time, state.x, control.fallback_q, u);
    control.held = servo(u, sensed.tick);
  }
  cmd = control.held;
  cmd.tick = sensed.tick;
  control.propagated = inekf_propagate(control.filter, sensed.imu, kPlantDt,
                                       control.cfg, control.spin);
  control.last_imu = sensed.imu;
  control.last_tick = sensed.tick;
  ++control.commands;
}

}  // namespace legged
