#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <limits>
#include <random>
#include <span>
#include <utility>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <mujoco/mujoco.h>

#include "model.hpp"
#include "msg.hpp"
#include "plant.hpp"

namespace {

constexpr PlantConfig kZeroPlantCfg{.payload_kg = 0.0,
                                    .payload_offset = {0.0, 0.0, 0.0}};

LowCmd home_cmd(const mjModel& m) {
  LowCmd cmd{};
  const auto home = home_qpos(m);
  for (std::size_t i = 0; i < kNu; ++i) {
    cmd.motor.at(i).q = static_cast<float>(home[kQposJoint0 + i]);
    cmd.motor.at(i).kp = 100.0F;
    cmd.motor.at(i).kd = 0.0F;
  }
  return cmd;
}

void reset_plant_home(const Plant& plant) {
  mj_resetDataKeyframe(plant.model.get(), plant.data.get(), kKeyHome);
  mj_forward(plant.model.get(), plant.data.get());
}

void set_height_z(const mjModel& m, mjData& d, double z) {
  mj_array(d.qpos, m.nq)[2] = z;
  mj_forward(&m, &d);
}

struct PdStats {
  bool saw_clamp{false};
  bool saw_unclamped{false};
};

struct PlanPlantDynamics {
  std::span<double> plan_qpos;
  std::span<double> plant_qpos;
  std::span<double> plan_qvel;
  std::span<double> plant_qvel;
};

struct JointTrialBuffers {
  std::span<double> joint_qpos;
  std::span<double> joint_qvel;
  std::span<double> plant_qpos;
  std::span<double> plant_qvel;
};

struct ActuatorForceViews {
  std::span<const double> plan;
  std::span<const double> plant;
};

struct JointRefViews {
  std::span<const double> q;
  std::span<const double> dq;
};

void seed_base_qpos_qvel(PlanPlantDynamics dyn) {
  for (std::size_t i = 0; i < kNq; ++i) {
    dyn.plan_qpos[i] = static_cast<double>(i) * 0.01;
    dyn.plant_qpos[i] = dyn.plan_qpos[i];
  }
  for (std::size_t j = 0; j < kNv; ++j) {
    dyn.plan_qvel[j] = 0.1 * static_cast<double>(j % 5);
    dyn.plant_qvel[j] = dyn.plan_qvel[j];
  }
}

std::pair<double, double> sample_joint_perturbation(
    std::mt19937& rng, std::uniform_real_distribution<float>& jq,
    std::uniform_real_distribution<float>& jdq, std::span<const double> home,
    std::size_t i) {
  return {home[kQposJoint0 + i] + static_cast<double>(jq(rng)),
          static_cast<double>(jdq(rng))};
}

void apply_joint_sample(JointTrialBuffers buf, std::size_t i, double hq,
                        double dq) {
  buf.joint_qpos[i] = hq;
  buf.plant_qpos[kQposJoint0 + i] = hq;
  buf.joint_qvel[i] = dq;
  buf.plant_qvel[kQvelJoint0 + i] = dq;
}

void randomize_joints(std::mt19937& rng,
                      std::uniform_real_distribution<float>& jq,
                      std::uniform_real_distribution<float>& jdq,
                      std::span<const double> home, JointTrialBuffers buf) {
  for (std::size_t i = 0; i < kNu; ++i) {
    const auto [hq, dq] = sample_joint_perturbation(rng, jq, jdq, home, i);
    apply_joint_sample(buf, i, hq, dq);
  }
}

LowCmd make_pd_cmd(std::mt19937& rng,
                   std::uniform_real_distribution<float>& qstar,
                   std::span<const double> home, std::span<double> plan_ctrl,
                   std::span<const double> plant_ctrlrange) {
  LowCmd cmd{};
  for (std::size_t i = 0; i < kNu; ++i) {
    const auto q_star = static_cast<float>(home[kQposJoint0 + i] +
                                           static_cast<double>(qstar(rng)));
    cmd.motor.at(i).q = q_star;
    cmd.motor.at(i).kp = 100.0F;
    cmd.motor.at(i).kd = 0.0F;
    plan_ctrl[i] = static_cast<double>(q_star);
    const auto cr = plant_ctrlrange.subspan(2 * i, 2U);
    REQUIRE(static_cast<double>(q_star) >= cr[0] - 1e-12);
    REQUIRE(static_cast<double>(q_star) <= cr[1] + 1e-12);
  }
  return cmd;
}

void tally_actuator_forces(ActuatorForceViews forces,
                           std::span<const double> plant_ctrlrange,
                           PdStats& stats) {
  for (std::size_t i = 0; i < kNu; ++i) {
    REQUIRE(forces.plant[i] == Catch::Approx(forces.plan[i]).margin(1e-12));
    const auto cr = plant_ctrlrange.subspan(2 * i, 2U);
    const auto lim = std::max(std::abs(cr[1]), std::abs(cr[0]));
    if (std::abs(forces.plant[i]) >= lim - 1e-12) {
      stats.saw_clamp = true;
    } else {
      stats.saw_unclamped = true;
    }
  }
}

PdStats run_pd_trials(const std::filesystem::path& menagerie) {
  const ModelPtr plan_m = load_planning_model(menagerie);
  PdStats stats{};
  const DataPtr plan_d = data_make(*plan_m);
  Plant plant = plant_make(menagerie, kZeroPlantCfg);
  const mjModel* plant_m = plant.model.get();
  const mjData* plant_d = plant.data.get();
  const auto home = home_qpos(*plan_m);
  const auto plan_qpos = mj_array(plan_d->qpos, plan_m->nq);
  const auto plan_qvel = mj_array(plan_d->qvel, plan_m->nv);
  const auto plant_qpos = mj_array(plant_d->qpos, plant_m->nq);
  const auto plant_qvel = mj_array(plant_d->qvel, plant_m->nv);
  const auto plan_ctrl = mj_array(plan_d->ctrl, plan_m->nu);
  const auto plan_force = mj_array(plan_d->actuator_force, plan_m->nu);
  const auto plant_force = mj_array(plant_d->actuator_force, plant_m->nu);
  const auto plant_ctrlrange =
      mj_array(plant_m->actuator_ctrlrange, 2 * plant_m->nu);
  const auto joint_qpos = plan_qpos.subspan(kQposJoint0, kNu);
  const auto joint_qvel = plan_qvel.subspan(kQvelJoint0, kNu);

  std::mt19937 rng(static_cast<unsigned>(
      std::chrono::steady_clock::now().time_since_epoch().count()));
  std::uniform_real_distribution<float> jq(-0.3F, 0.3F);
  std::uniform_real_distribution<float> qstar(-0.6F, 0.6F);
  std::uniform_real_distribution<float> jdq(-1.0F, 1.0F);

  for (int trial = 0; trial < 100; ++trial) {
    seed_base_qpos_qvel({.plan_qpos = plan_qpos,
                         .plant_qpos = plant_qpos,
                         .plan_qvel = plan_qvel,
                         .plant_qvel = plant_qvel});
    randomize_joints(rng, jq, jdq, home,
                     {.joint_qpos = joint_qpos,
                      .joint_qvel = joint_qvel,
                      .plant_qpos = plant_qpos,
                      .plant_qvel = plant_qvel});
    const LowCmd cmd =
        make_pd_cmd(rng, qstar, home, plan_ctrl, plant_ctrlrange);
    mj_forward(plan_m.get(), plan_d.get());
    LowState out{};
    plant_step(plant, cmd, out);
    tally_actuator_forces({.plan = plan_force, .plant = plant_force},
                          plant_ctrlrange, stats);
  }
  return stats;
}

void check_pd_ctrl_row(Plant& plant, LowState& out, float q, std::size_t motor,
                       double expect, double margin) {
  reset_plant_home(plant);
  LowCmd cmd = home_cmd(*plant.model);
  cmd.motor.at(motor).q = q;
  plant_step(plant, cmd, out);
  const auto ctrl = mj_array(plant.data->ctrl, plant.model->nu);
  REQUIRE(ctrl[motor] == Catch::Approx(expect).margin(margin));
}

void require_motor_readout(const LowState& out, JointRefViews refs) {
  for (std::size_t i = 0; i < kNu; ++i) {
    REQUIRE(out.motor.at(i).q ==
            Catch::Approx(static_cast<float>(refs.q[i])).margin(1e-6F));
    REQUIRE(out.motor.at(i).dq ==
            Catch::Approx(static_cast<float>(refs.dq[i])).margin(1e-6F));
  }
}

// The base is the simulator's own time, free-joint pose and velocity.
void require_base_readout(const LowState& out, const mjData& d) {
  REQUIRE(out.base.time == d.time);
  for (std::size_t i = 0; i < out.base.pose.size(); ++i) {
    REQUIRE(out.base.pose.at(i) == mj_array(d.qpos, 7)[i]);
  }
  for (std::size_t i = 0; i < out.base.velocity.size(); ++i) {
    REQUIRE(out.base.velocity.at(i) == mj_array(d.qvel, 6)[i]);
  }
}

void require_no_ground_contact(const Plant& plant, const LowState& out) {
  for (const float f : out.foot_force) {
    REQUIRE(f == 0.0F);
  }
  const Truth truth = plant_truth(plant);
  for (const bool c : truth.contact) {
    REQUIRE_FALSE(c);
  }
}

void check_readout_at_height(const std::filesystem::path& menagerie) {
  auto plant = plant_make(menagerie, kZeroPlantCfg);
  set_height_z(*plant.model, *plant.data, 5.0);
  const auto qpos = mj_array(plant.data->qpos, plant.model->nq);
  const auto qvel = mj_array(plant.data->qvel, plant.model->nv);
  std::array<double, kNu> ref_q{};
  std::array<double, kNu> ref_dq{};
  for (std::size_t i = 0; i < kNu; ++i) {
    ref_q.at(i) = qpos[kQposJoint0 + i];
    ref_dq.at(i) = qvel[kQvelJoint0 + i];
  }
  const LowCmd cmd = home_cmd(*plant.model);
  LowState out{};
  plant_step(plant, cmd, out);
  require_motor_readout(out, {.q = ref_q, .dq = ref_dq});
  require_no_ground_contact(plant, out);
  require_base_readout(out, *plant.data);
  qvel[3] = 0.1;
  plant_step(plant, cmd, out);
  require_base_readout(out, *plant.data);
  REQUIRE(out.base.velocity.at(3) != 0.0);
}

void check_standing_contact(const std::filesystem::path& menagerie,
                            LowState& out) {
  auto plant2 = plant_make(menagerie, kZeroPlantCfg);
  const LowCmd cmd = home_cmd(*plant2.model);
  for (int k = 0; k < 1000; ++k) {
    plant_step(plant2, cmd, out);
  }
  for (const float f : out.foot_force) {
    REQUIRE(f > 0.0F);
  }
  const Truth truth = plant_truth(plant2);
  for (const bool c : truth.contact) {
    REQUIRE(c);
  }
}

void check_push_xfrc_zero(Plant& plant, const LowCmd& cmd, LowState& out,
                          const Push& p) {
  plant.push = p;
  for (int k = 0; k < 5; ++k) {
    plant_step(plant, cmd, out);
    const auto xfrc =
        mj_array(plant.data->xfrc_applied, 6 * plant.model->nbody)
            .subspan(6U * static_cast<std::size_t>(kBodyTrunk), 6U);
    REQUIRE(xfrc[0] == 0.0);
  }
}

}  // namespace

TEST_CASE("plant PD matches planning actuator force", "[plant]") {
  const PdStats stats =
      run_pd_trials(std::filesystem::path(LEGGED_MENAGERIE_DIR));
  REQUIRE(stats.saw_clamp);
  REQUIRE(stats.saw_unclamped);
}

TEST_CASE("plant step PD table and tick", "[plant]") {
  const std::filesystem::path menagerie(LEGGED_MENAGERIE_DIR);
  auto plant = plant_make(menagerie, kZeroPlantCfg);
  LowState out{};
  check_pd_ctrl_row(plant, out, 0.3F, 0, 23.7, 1e-12);
  check_pd_ctrl_row(plant, out, -1.5F, 2, 30.0, 1e-9);
  check_pd_ctrl_row(plant, out, 0.4F, 1, -23.7, 1e-12);
  reset_plant_home(plant);
  LowCmd cmd = home_cmd(*plant.model);
  const auto ctrl = mj_array(plant.data->ctrl, plant.model->nu);
  const double ctrl3 = ctrl[3];
  cmd.motor.at(4).q = std::numeric_limits<float>::quiet_NaN();
  plant_step(plant, cmd, out);
  REQUIRE(ctrl[4] == 0.0);
  REQUIRE(ctrl[3] == ctrl3);
  reset_plant_home(plant);
  cmd = home_cmd(*plant.model);
  for (int k = 0; k < 5; ++k) {
    plant_step(plant, cmd, out);
  }
  REQUIRE(out.tick == 5);
}

TEST_CASE("plant readout sensors and contact", "[plant]") {
  const std::filesystem::path menagerie(LEGGED_MENAGERIE_DIR);
  check_readout_at_height(menagerie);
  LowState out{};
  check_standing_contact(menagerie, out);
}

TEST_CASE("plant push impulse", "[plant]") {
  const std::filesystem::path menagerie(LEGGED_MENAGERIE_DIR);
  auto plant = plant_make(menagerie, kZeroPlantCfg);
  set_height_z(*plant.model, *plant.data, 5.0);
  plant.push = Push{
      .t_start = 0.0005, .duration = 0.01, .force_world = {10.0, 0.0, 0.0}};
  const LowCmd cmd = home_cmd(*plant.model);
  LowState out{};
  for (int k = 0; k < 20; ++k) {
    plant_step(plant, cmd, out);
  }
  mj_subtreeVel(plant.model.get(), plant.data.get());
  const auto subtree_mass =
      mj_array(plant.model->body_subtreemass, plant.model->nbody);
  const double mass = subtree_mass[static_cast<std::size_t>(kBodyTrunk)];
  const auto subtree_linvel =
      mj_array(plant.data->subtree_linvel, 6 * plant.model->nbody);
  const double vx = subtree_linvel[3U * static_cast<std::size_t>(kBodyTrunk)];
  REQUIRE(vx * mass == Catch::Approx(0.1).margin(1e-9));

  check_push_xfrc_zero(
      plant, cmd, out,
      Push{.t_start = 0.0, .duration = 0.0, .force_world = {10.0, 0.0, 0.0}});
  check_push_xfrc_zero(
      plant, cmd, out,
      Push{.t_start = 0.0, .duration = -1.0, .force_world = {10.0, 0.0, 0.0}});
  plant.push = Push{
      .t_start = 0.0005, .duration = 0.01, .force_world = {10.0, 0.0, 0.0}};
  reset_plant_home(plant);
  set_height_z(*plant.model, *plant.data, 5.0);
  plant_step(plant, cmd, out);
  const auto xfrc = mj_array(plant.data->xfrc_applied, 6 * plant.model->nbody)
                        .subspan(6U * static_cast<std::size_t>(kBodyTrunk), 6U);
  REQUIRE(xfrc[0] == 0.0);
  for (int k = 0; k < 10; ++k) {
    plant_step(plant, cmd, out);
  }
  plant_step(plant, cmd, out);
  REQUIRE(xfrc[0] == 0.0);
}