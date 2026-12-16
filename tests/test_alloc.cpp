#include <array>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <new>

#include <catch2/catch_test_macros.hpp>
#include <mujoco/mujoco.h>

#include "estimate.hpp"
#include "ilqr.hpp"
#include "lanes.hpp"
#include "model.hpp"
#include "msg.hpp"
#include "plant.hpp"
#include "task.hpp"

using legged::home_qpos;
using legged::kNq;
using legged::kNu;
using legged::lanes_make;
using legged::load_planning_model;
using legged::plant_make;
using legged::plant_step;
using legged::solve;
using legged::solver_make;
using legged::task_residuals;

namespace {

struct Counts {
  std::atomic<std::size_t> cpp{0};
  std::atomic<std::size_t> mj{0};
};

Counts& counts() {
  static Counts c;
  return c;
}

// MuJoCo's own allocator returns 64-byte aligned blocks; keep that contract.
constexpr std::align_val_t kMjAlign{64};

std::size_t round_up(std::size_t n, std::align_val_t align) {
  const auto a = static_cast<std::size_t>(align);
  const std::size_t at_least_one = n == 0 ? 1 : n;
  return (at_least_one + a - 1) / a * a;
}

// NOLINTBEGIN(cppcoreguidelines-no-malloc,cppcoreguidelines-owning-memory)
void* counted_malloc(std::size_t n) {
  void* p = std::malloc(n == 0 ? 1 : n);
  if (p == nullptr) {
    throw std::bad_alloc();
  }
  return p;
}

void* counted_aligned(std::size_t n, std::align_val_t align) {
  void* p =
      std::aligned_alloc(static_cast<std::size_t>(align), round_up(n, align));
  if (p == nullptr) {
    throw std::bad_alloc();
  }
  return p;
}

void counted_free(void* p) noexcept {
  std::free(p);
}
// NOLINTEND(cppcoreguidelines-no-malloc,cppcoreguidelines-owning-memory)

void install_mj_hooks() {
  mju_user_malloc = [](std::size_t sz) -> void* {
    counts().mj.fetch_add(1, std::memory_order_relaxed);
    return counted_aligned(sz, kMjAlign);
  };
  mju_user_free = counted_free;
}

void reset_counts() {
  counts().cpp = 0;
  counts().mj = 0;
}

}  // namespace

// NOLINTBEGIN(readability-inconsistent-declaration-parameter-name)
// Global operator new must match libc++/libstdc++ signature names.
void* operator new(std::size_t n) {
  counts().cpp.fetch_add(1, std::memory_order_relaxed);
  return counted_malloc(n);
}
void* operator new[](std::size_t n) {
  counts().cpp.fetch_add(1, std::memory_order_relaxed);
  return counted_malloc(n);
}
void* operator new(std::size_t n, std::align_val_t al) {
  counts().cpp.fetch_add(1, std::memory_order_relaxed);
  return counted_aligned(n, al);
}
void* operator new[](std::size_t n, std::align_val_t al) {
  counts().cpp.fetch_add(1, std::memory_order_relaxed);
  return counted_aligned(n, al);
}
// NOLINTEND(readability-inconsistent-declaration-parameter-name)

void operator delete(void* p) noexcept {
  counted_free(p);
}
void operator delete[](void* p) noexcept {
  counted_free(p);
}
void operator delete(void* p, std::size_t /*size*/) noexcept {
  counted_free(p);
}
void operator delete[](void* p, std::size_t /*size*/) noexcept {
  counted_free(p);
}
void operator delete(void* p, std::align_val_t /*al*/) noexcept {
  counted_free(p);
}
void operator delete[](void* p, std::align_val_t /*al*/) noexcept {
  counted_free(p);
}
void operator delete(void* p, std::size_t /*size*/,
                     std::align_val_t /*al*/) noexcept {
  counted_free(p);
}
void operator delete[](void* p, std::size_t /*size*/,
                       std::align_val_t /*al*/) noexcept {
  counted_free(p);
}

TEST_CASE("solve allocates nothing after warmup", "[alloc]") {
  install_mj_hooks();

  const std::filesystem::path menagerie(LEGGED_MENAGERIE_DIR);
  const legged::ModelPtr model = load_planning_model(menagerie);
  REQUIRE(model != nullptr);
  auto solver = solver_make(*model);
  auto lanes = lanes_make(8);
  mjcb_sensor = task_residuals;
  legged::State x0 = legged::State::Zero();
  x0.head<kNq>() = legged::view<kNq>(home_qpos(*model).data());
  (void)solve(*solver, *lanes, x0, 0.0);

  reset_counts();
  for (int i = 0; i < 5; ++i) {
    (void)solve(*solver, *lanes, x0, 0.0);
  }
  CHECK(counts().cpp.load() == 0);
  CHECK(counts().mj.load() == 0);
}

TEST_CASE("plant_step allocates nothing after warmup", "[alloc][4p]") {
  install_mj_hooks();
  const std::filesystem::path menagerie(LEGGED_MENAGERIE_DIR);
  constexpr legged::PlantConfig cfg{.payload_kg = 0.0,
                                    .payload_offset = {0.0, 0.0, 0.0}};
  auto plant = plant_make(menagerie, cfg);
  legged::LowCmd cmd{};
  const auto home = home_qpos(*plant.model);
  for (std::size_t i = 0; i < kNu; ++i) {
    cmd.motor.at(i).q = static_cast<float>(home[legged::kQposJoint0 + i]);
    cmd.motor.at(i).kp = 100.0F;
  }
  legged::LowState out{};
  plant_step(plant, cmd, out);
  reset_counts();
  plant.push = legged::Push{
      .t_start = 0.001, .duration = 0.5, .force_world = {1.0, 0.0, 0.0}};
  for (int k = 0; k < 1000; ++k) {
    if (k == 500) {
      cmd.motor.at(2).q = std::numeric_limits<float>::quiet_NaN();
    }
    plant_step(plant, cmd, out);
  }
  CHECK(counts().cpp.load() == 0);
  CHECK(counts().mj.load() == 0);
}
namespace {

// A noisy plant standing under PD to home, and the estimator on its readout.
struct EstimatorRig {
  legged::Plant plant;
  legged::ModelPtr plan;
  legged::DataPtr scratch;
  legged::InekfConfig cfg;
  legged::LowCmd cmd;
  legged::InekfState state;
  legged::LowState low;
};

EstimatorRig make_rig(const std::filesystem::path& menagerie) {
  constexpr legged::PlantConfig cfg{.payload_kg = 0.0,
                                    .payload_offset = {0.0, 0.0, 0.0}};
  EstimatorRig rig{.plant = plant_make(menagerie, cfg),
                   .plan = load_planning_model(menagerie),
                   .scratch = nullptr,
                   .cfg = {},
                   .cmd = {},
                   .state = {},
                   .low = {}};
  legged::plant_set_noise(
      rig.plant, legged::kGo1Imu,
      {.encoder_quantum = legged::kEncoderQuantum, .seed = 3});
  rig.scratch = legged::data_make(*rig.plan);
  rig.cfg = legged::inekf_config(*rig.plan);
  const auto home = home_qpos(*rig.plant.model);
  for (std::size_t i = 0; i < kNu; ++i) {
    rig.cmd.motor.at(i).q = static_cast<float>(home[legged::kQposJoint0 + i]);
    rig.cmd.motor.at(i).kp = 100.0F;
  }
  legged::State x0 = legged::State::Zero();
  x0.head<kNq>() = legged::view<kNq>(home.data());
  REQUIRE(legged::inekf_init(rig.state, x0, rig.cfg));
  return rig;
}

void estimator_cycle(EstimatorRig& rig) {
  plant_step(rig.plant, rig.cmd, rig.low);
  const legged::Legs legs = legged::leg_kinematics(
      *rig.plan, *rig.scratch, legged::joint_readings(rig.low).q);
  CHECK(legged::inekf_correct(rig.state, rig.low, legs, rig.cfg));
  REQUIRE(legged::inekf_propagate(rig.state, rig.low.imu, legged::kPlantDt,
                                  rig.cfg));
}

}  // namespace

TEST_CASE("estimator cycle allocates nothing after warmup", "[alloc][4p]") {
  install_mj_hooks();
  EstimatorRig rig = make_rig(std::filesystem::path(LEGGED_MENAGERIE_DIR));
  estimator_cycle(rig);
  reset_counts();
  for (int k = 0; k < 1000; ++k) {
    estimator_cycle(rig);
  }
  CHECK(counts().cpp.load() == 0);
  CHECK(counts().mj.load() == 0);
}
