#pragma once

#include <array>
#include <cstdint>
#include <type_traits>

#include "model.hpp"

namespace legged {

struct MotorCmd {
  float q;
  float dq;
  float tau;
  float kp;
  float kd;
};

struct LowCmd {
  std::uint32_t tick;
  std::array<MotorCmd, kNu> motor;
};

struct MotorState {
  float q;
  float dq;
  float tau_est;
};

// The trunk as motion capture would report it, here the simulator's own: its
// time in s, position and quaternion (w, x, y, z) in the world, then linear
// velocity in the world and angular velocity in the trunk frame.
struct Base {
  double time;
  std::array<double, 7> pose;
  std::array<double, 6> velocity;
};

struct LowState {
  std::uint32_t tick;
  Base base;
  std::array<MotorState, kNu> motor;
  std::array<float, kFeet> foot_force;
};

// The sample as a planner state: the captured trunk with the sensed motors.
inline TimedState sensed_state(const LowState& low) {
  TimedState out{.time = low.base.time, .x = State::Zero()};
  out.x.head<7>() = view<7>(low.base.pose.data());
  out.x.segment<6>(kNq) = view<6>(low.base.velocity.data());
  auto q = out.x.segment<kNu>(kQposJoint0);
  auto dq = out.x.tail<kNu>();
  for (Eigen::Index i = 0; const MotorState& motor : low.motor) {
    q[i] = static_cast<double>(motor.q);
    dq[i++] = static_cast<double>(motor.dq);
  }
  return out;
}

static_assert(std::is_trivially_copyable_v<LowCmd> &&
              std::is_trivially_copyable_v<LowState>);

}  // namespace legged