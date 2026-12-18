#include "plant.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iterator>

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

void plant_read(const Plant& plant, LowState& out) {
  const mjData& d = *plant.data;
  const auto sd = mj_array(d.sensordata, mj_count(kNsensordataPlant));
  out.base.time = d.time;
  view<7>(out.base.pose.data()) = view<kNq>(d.qpos).head<7>();
  view<6>(out.base.velocity.data()) = view<kNv>(d.qvel).head<6>();
  for (std::size_t i = 0; i < kNu; ++i) {
    out.motor.at(i) = {.q = static_cast<float>(sd[kAdrJointPos + i]),
                       .dq = static_cast<float>(sd[kAdrJointVel + i]),
                       .tau_est = static_cast<float>(sd[kAdrTorque + i])};
  }
  std::ranges::transform(sd.subspan(kAdrTouch, out.foot_force.size()),
                         out.foot_force.begin(),
                         [](double f) { return static_cast<float>(f); });
  out.tick = static_cast<std::uint32_t>(std::lround(d.time / kPlantDt));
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
  std::ranges::transform(view<kFeet>(std::next(d.sensordata, kAdrTouch)),
                         out.contact.begin(),
                         [](double force) { return force > 0.0; });
  return out;
}

}  // namespace legged
