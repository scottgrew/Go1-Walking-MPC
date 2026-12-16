#include "plant.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iterator>
#include <limits>
#include <random>

#include <Eigen/Core>
#include <mujoco/mujoco.h>

#include "model.hpp"
#include "msg.hpp"

namespace legged {

namespace {

void apply_push(const Push& push, mjData& d) {
  auto force = row<6>(d.xfrc_applied, std::size_t{kBodyTrunk});
  force.setZero();
  const Eigen::Vector3d world = view<3>(push.force_world.data());
  if (d.time >= push.t_start && d.time < push.t_start + push.duration &&
      std::isfinite(push.duration) && world.allFinite()) {
    force.head<3>() = world;
  }
}

// PD to torque within the motor limits; 0 on a command that is not finite.
void write_torques(const LowCmd& cmd, const mjModel& m, mjData& d) {
  const auto q = view<kNq>(d.qpos).tail<kNu>();
  const auto dq = view<kNv>(d.qvel).tail<kNu>();
  const auto range = view<kNu, 2>(m.actuator_ctrlrange);
  auto ctrl = view<kNu>(d.ctrl);
  for (Eigen::Index i = 0; i < ctrl.size(); ++i) {
    const auto& c = cmd.motor.at(static_cast<std::size_t>(i));
    const double tau =
        static_cast<double>(c.kp) * (static_cast<double>(c.q) - q[i]) +
        static_cast<double>(c.kd) * (static_cast<double>(c.dq) - dq[i]) +
        static_cast<double>(c.tau);
    ctrl[i] =
        std::isfinite(tau) ? std::clamp(tau, range(i, 0), range(i, 1)) : 0.0;
  }
}

}  // namespace

Plant plant_make(const std::filesystem::path& menagerie_dir,
                 const PlantConfig& cfg) {
  Plant plant;
  plant.model = load_plant_model(menagerie_dir, cfg);
  plant.data = data_make(*plant.model);
  mj_resetDataKeyframe(plant.model.get(), plant.data.get(), kKeyHome);
  mj_forward(plant.model.get(), plant.data.get());
  return plant;
}

void plant_set_noise(Plant& plant, const ImuNoise& imu, PlantNoiseInit init) {
  plant.noise.imu = imu;
  plant.noise.encoder_quantum = init.encoder_quantum;
  plant.noise.rng.emplace(init.seed);
  std::normal_distribution<double> unit(0.0, 1.0);
  for (std::size_t j = 0; j < 3; ++j) {
    plant.noise.gyro_bias.at(j) = imu.gyro_offset * unit(*plant.noise.rng);
    plant.noise.accel_bias.at(j) = imu.accel_offset * unit(*plant.noise.rng);
  }
}

void plant_read(Plant& plant, LowState& out) {
  SensorNoise& noise = plant.noise;
  const auto sd = mj_array(plant.data->sensordata, mj_count(kNsensordataPlant));
  std::normal_distribution<double> unit(0.0, 1.0);
  struct Error {
    double bias;
    double density;
  };
  const auto imu_read = [&](std::size_t adr, const Error& e) {
    const double error =
        noise.rng ? e.bias + e.density / std::sqrt(kPlantDt) * unit(*noise.rng)
                  : 0.0;
    return static_cast<float>(sd[adr] + error);
  };
  out.imu.quaternion.fill(std::numeric_limits<float>::quiet_NaN());
  for (std::size_t j = 0; j < 3; ++j) {
    out.imu.gyroscope.at(j) = imu_read(
        kAdrGyro + j,
        {.bias = noise.gyro_bias.at(j), .density = noise.imu.gyro_density});
    out.imu.accelerometer.at(j) = imu_read(
        kAdrAccel + j,
        {.bias = noise.accel_bias.at(j), .density = noise.imu.accel_density});
  }
  const bool quantized = noise.rng && noise.encoder_quantum > 0.0;
  for (std::size_t i = 0; i < kNu; ++i) {
    const double q = sd[kAdrJointPos + i];
    out.motor.at(i) = {.q = static_cast<float>(
                           quantized ? noise.encoder_quantum *
                                           std::round(q / noise.encoder_quantum)
                                     : q),
                       .dq = static_cast<float>(sd[kAdrJointVel + i]),
                       .tau_est = static_cast<float>(sd[kAdrTorque + i])};
  }
  std::ranges::transform(sd.subspan(kAdrTouch, out.foot_force.size()),
                         out.foot_force.begin(),
                         [](double f) { return static_cast<float>(f); });
  out.tick =
      static_cast<std::uint32_t>(std::lround(plant.data->time / kPlantDt));
}

void plant_step(Plant& plant, const LowCmd& cmd, LowState& out) {
  apply_push(plant.push, *plant.data);
  write_torques(cmd, *plant.model, *plant.data);
  mj_step(plant.model.get(), plant.data.get());
  plant_read(plant, out);
}

Truth plant_truth(const Plant& plant) {
  const mjData& d = *plant.data;
  Truth out{.time = d.time, .x = read_state(d), .contact = {}};
  std::ranges::transform(view<4>(std::next(d.sensordata, kAdrTouch)),
                         out.contact.begin(),
                         [](double force) { return force > 0.0; });
  return out;
}

}  // namespace legged
