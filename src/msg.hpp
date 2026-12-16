#pragma once

#include <array>
#include <cstddef>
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

struct Imu {
  std::array<float, 4> quaternion;
  std::array<float, 3> gyroscope;
  std::array<float, 3> accelerometer;
};

struct LowState {
  std::uint32_t tick;
  Imu imu;
  std::array<MotorState, kNu> motor;
  std::array<float, 4> foot_force;
};

struct JointReadings {
  Ctrl q;
  Ctrl dq;
};

inline JointReadings joint_readings(const LowState& low) {
  JointReadings out;
  for (int i = 0; const MotorState& motor : low.motor) {
    out.q[i] = static_cast<double>(motor.q);
    out.dq[i++] = static_cast<double>(motor.dq);
  }
  return out;
}

static_assert(std::is_trivially_copyable_v<LowCmd> &&
              std::is_trivially_copyable_v<LowState>);

}  // namespace legged