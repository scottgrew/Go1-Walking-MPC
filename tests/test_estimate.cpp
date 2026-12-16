// Estimator inputs: filter settings, contact flags, leg kinematics. The
// kinematics oracle is the plant model's own foot sites at the home pose,
// taken into the trunk frame.
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>

#include <catch2/catch_test_macros.hpp>
#include <mujoco/mujoco.h>

#include "estimate.hpp"
#include "model.hpp"
#include "msg.hpp"

namespace {

std::filesystem::path menagerie() {
  return LEGGED_MENAGERIE_DIR;
}
constexpr legged::PlantConfig kCfg{.payload_kg = 0.0,
                                   .payload_offset = {0.0, 0.0, 0.0}};
constexpr std::array<const char*, 4> kFootNames = {"FR", "FL", "RR", "RL"};

// The home angles at the precision the sensors send.
legged::Ctrl home_q(const mjModel& m) {
  return legged::view<legged::kNq>(legged::home_qpos(m).data())
      .tail<legged::kNu>()
      .cast<float>()
      .cast<double>();
}

}  // namespace

TEST_CASE("estimate: foot sites are FR, FL, RR, RL in the planning model",
          "[estimate]") {
  const legged::ModelPtr m = legged::load_planning_model(menagerie());
  for (std::size_t i = 0; i < legged::kFeet; ++i) {
    CHECK(mj_name2id(m.get(), mjOBJ_SITE, kFootNames.at(i)) ==
          legged::kFootSites.at(i));
  }
}

TEST_CASE("estimate: filter settings from the sensor figures and the model",
          "[estimate]") {
  const legged::ModelPtr m = legged::load_planning_model(menagerie());
  const legged::InekfConfig cfg = legged::inekf_config(*m);
  const double mass =
      legged::mj_array(m->body_subtreemass,
                       m->nbody)[static_cast<std::size_t>(legged::kBodyTrunk)];
  // Half the static load of one foot: 0.5 x 12.743 kg x 9.81 / 4 = 15.63 N.
  CHECK(std::abs(cfg.contact_force - 0.5 * mass * 9.81 / 4.0) < 1e-12);
  CHECK(std::abs(cfg.contact_force - 15.63) < 0.01);
  CHECK(cfg.gravity == legged::Vec3(0.0, 0.0, -9.81));
  CHECK(cfg.noise.gyro == legged::kGo1Imu.gyro_density);
  CHECK(cfg.noise.accel == legged::kGo1Imu.accel_density);
  CHECK(std::abs(cfg.noise.encoder -
                 legged::kEncoderQuantum / std::sqrt(12.0)) < 1e-18);
  CHECK(cfg.init.bg == legged::kGo1Imu.gyro_offset);
  CHECK(cfg.init.ba == legged::kGo1Imu.accel_offset);
  // Tuning: RossHartley/invariant-ekf NoiseParams defaults; initial sigmas.
  CHECK(cfg.noise.gyro_bias == 1e-5);
  CHECK(cfg.noise.accel_bias == 1e-4);
  // Measured on the trot: contact-point velocity noise, along and down.
  CHECK(cfg.noise.foot_slip == 1.136e-3);
  CHECK(cfg.noise.foot_sink == 9.705e-3);
  // Measured on the trot: foot-site height in contact against foot force.
  REQUIRE(cfg.ground.has_value());
  const legged::GroundContact ground = cfg.ground.value_or(
      legged::GroundContact{.height = 0.0, .compliance = 0.0, .sd = 0.0});
  CHECK(ground.height == 10.7807e-3);
  CHECK(ground.compliance == -41.555e-6);
  CHECK(ground.sd == 1.4774e-3);
  CHECK(cfg.init.phi == 0.01);
  CHECK(cfg.init.v == 0.1);
  CHECK(cfg.init.p == 0.01);
}

TEST_CASE("estimate: contact is strictly above the threshold", "[estimate]") {
  legged::InekfConfig cfg{};
  cfg.contact_force = static_cast<double>(15.63F);
  legged::InekfState s{};
  s.loaded_for.fill(1.0);
  legged::LowState low{};
  low.foot_force = {15.0F, 15.63F, 15.64F, 0.0F};
  legged::inekf_correct(s, low, legged::Legs{}, cfg);
  CHECK(s.contact == std::array<bool, 4>{false, false, true, false});
}

TEST_CASE("estimate: foot positions match the plant's sites at home",
          "[estimate]") {
  const legged::ModelPtr plan = legged::load_planning_model(menagerie());
  const legged::DataPtr scratch = legged::data_make(*plan);
  const legged::ModelPtr plant = legged::load_plant_model(menagerie(), kCfg);
  const legged::DataPtr d = legged::data_make(*plant);
  mj_resetDataKeyframe(plant.get(), d.get(), legged::kKeyHome);
  // The plant takes the same float angles leg_kinematics is given.
  const legged::Ctrl q = home_q(*plant);
  legged::view<legged::kNq>(d->qpos).tail<legged::kNu>() = q;
  mj_forward(plant.get(), d.get());
  const legged::Legs legs = legged::leg_kinematics(*plan, *scratch, q);

  constexpr auto kTrunk = static_cast<std::size_t>(legged::kBodyTrunk);
  const legged::Mat3 R = legged::row<3, 3>(d->xmat, kTrunk);
  const legged::Vec3 trunk = legged::row<3>(d->xpos, kTrunk);
  for (std::size_t i = 0; i < legged::kFeet; ++i) {
    const auto site = static_cast<std::size_t>(
        mj_name2id(plant.get(), mjOBJ_SITE, kFootNames.at(i)));
    const legged::Vec3 foot = legged::row<3>(d->site_xpos, site);
    CHECK(
        (legs.at(i).p - R.transpose() * (foot - trunk)).cwiseAbs().maxCoeff() <
        1e-9);
  }
}

TEST_CASE("estimate: leg Jacobians match central differences", "[estimate]") {
  const legged::ModelPtr plan = legged::load_planning_model(menagerie());
  const legged::DataPtr scratch = legged::data_make(*plan);
  const legged::Ctrl q0 = home_q(*plan);
  const legged::Legs legs = legged::leg_kinematics(*plan, *scratch, q0);
  constexpr double kStep = 1e-3;
  for (std::size_t i = 0; i < legged::kFeet; ++i) {
    for (int c = 0; c < 3; ++c) {
      const legged::Ctrl step =
          kStep * legged::Ctrl::Unit(3 * static_cast<int>(i) + c);
      const legged::Legs plus =
          legged::leg_kinematics(*plan, *scratch, q0 + step);
      const legged::Legs minus =
          legged::leg_kinematics(*plan, *scratch, q0 - step);
      const legged::Vec3 fd = (plus.at(i).p - minus.at(i).p) / (2 * kStep);
      CHECK((legs.at(i).J.col(c) - fd).cwiseAbs().maxCoeff() < 1e-6);
    }
  }
}

TEST_CASE("estimate: foot spin matches the simulator's foot angular velocity",
          "[estimate]") {
  const legged::ModelPtr m = legged::load_planning_model(menagerie());
  const legged::DataPtr d = legged::data_make(*m);
  const legged::DataPtr scratch = legged::data_make(*m);
  mj_resetDataKeyframe(m.get(), d.get(), legged::kKeyHome);
  const legged::Ctrl q = home_q(*m);
  const legged::Ctrl dq = legged::Ctrl::LinSpaced(0.25, 3.0);
  legged::view<legged::kNq>(d->qpos).tail<legged::kNu>() = q;
  legged::view<legged::kNv>(d->qvel).tail<legged::kNu>() = dq;
  mj_forward(m.get(), d.get());
  const legged::FootSpin spin =
      legged::foot_spin(legged::leg_kinematics(*m, *scratch, q), dq);
  for (std::size_t i = 0; i < legged::kFeet; ++i) {
    std::array<double, 6> velocity{};
    mj_objectVelocity(m.get(), d.get(), mjOBJ_SITE, legged::kFootSites.at(i),
                      velocity.data(), 0);
    CHECK(
        (spin.at(i) - legged::view<3>(velocity.data())).cwiseAbs().maxCoeff() <
        1e-9);
  }
}
