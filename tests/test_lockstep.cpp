#include <algorithm>
#include <cmath>
#include <filesystem>

#include <catch2/catch_test_macros.hpp>

#include "run.hpp"
#include "task.hpp"

namespace {

legged::RunConfig stand_cfg(int lanes) {
  legged::RunConfig cfg;
  cfg.steps = 2000;
  cfg.solve_every = 25;
  cfg.plan_delay = 0;
  cfg.lanes = lanes;
  cfg.task = {.gait_phase0 = 0.0,
              .gait_phase_rate = 0.0,
              .height_goal = 0.0,
              .heading_goal = 0.0,
              .gait = 0};
  return cfg;
}

void check_same(const legged::RunResult& a, const legged::RunResult& b) {
  CHECK(a.hash == b.hash);
  CHECK(a.final_height == b.final_height);
  CHECK(a.min_height == b.min_height);
  CHECK(a.max_height == b.max_height);
}

void check_stood(const legged::RunResult& result) {
  CHECK(result.solves == 80);
  CHECK(result.rollout_failures == 0);
  CHECK(result.min_height > 0.24);
  CHECK(result.max_height < 0.32);
}

}  // namespace

TEST_CASE("lockstep stand is deterministic across lanes", "[lockstep]") {
  const std::filesystem::path menagerie(LEGGED_MENAGERIE_DIR);
  const auto first = legged::lockstep_run(menagerie, stand_cfg(1));
  const auto second = legged::lockstep_run(menagerie, stand_cfg(1));
  const auto parallel = legged::lockstep_run(menagerie, stand_cfg(8));
  check_same(first, second);
  check_same(first, parallel);
  check_stood(first);
}

// Acceptance: the planner holds the stand for 10 s. The trunk target is the
// height residual's goal, 0.27 m above the mean foot site (task.cpp
// kHeightQuadruped), plus the loaded foot site height above the floor, 9.5 mm
// at 31 N a foot. Band +-1 cm, after the first second.
// Checked with every knot differenced and with derivative skip 5.
TEST_CASE("lockstep stand holds its height for 10 s", "[stand]") {
  constexpr double kTarget = 0.27 + 9.5e-3;
  constexpr double kBand = 0.01;
  const std::filesystem::path menagerie(LEGGED_MENAGERIE_DIR);
  for (const int skip : {1, 5}) {
    legged::RunConfig cfg = stand_cfg(8);
    cfg.steps = 10000;
    cfg.solve_every = 15;
    cfg.deriv_skip = skip;
    cfg.band_from = 1000;
    const auto result = legged::lockstep_run(menagerie, cfg);
    INFO("deriv_skip " << skip);
    CHECK(result.rollout_failures == 0);
    CHECK(result.min_height > kTarget - kBand);
    CHECK(result.max_height < kTarget + kBand);
  }
}

// Acceptance: a 20 s trot in place, one solve per 10 ms, as
// MJPC runs its own (trunk height 0.2888-0.2958 m after 2 s). Each foot swings
// twice a second.
TEST_CASE("lockstep trots in place for 20 s", "[trot]") {
  constexpr double kMjpcMin = 0.2888;
  constexpr double kMjpcMax = 0.2958;
  constexpr double kTol = 0.002;
  legged::RunConfig cfg = stand_cfg(8);
  cfg.steps = 20000;
  cfg.solve_every = 10;
  cfg.band_from = 2000;
  cfg.task = legged::kTrotInPlace;
  const auto result =
      legged::lockstep_run(std::filesystem::path(LEGGED_MENAGERIE_DIR), cfg);
  CHECK(result.rollout_failures == 0);
  CHECK(result.min_height > kMjpcMin - kTol);
  CHECK(result.max_height < kMjpcMax + kTol);
  CHECK(std::ranges::min(result.swings) >= 39);
  CHECK(std::ranges::max(result.swings) <= 41);
  CHECK(std::abs(result.truth.x[0]) < 0.05);
  CHECK(std::abs(result.truth.x[1]) < 0.05);
}

// Acceptance: 2 m forward to a target, then trot there. MJPC arrives in 3.7 s
// from the same pose.
TEST_CASE("lockstep walks 2 m to a target", "[trot]") {
  constexpr double kWalk = 2.0;
  legged::RunConfig cfg = stand_cfg(8);
  cfg.steps = 8000;
  cfg.solve_every = 10;
  cfg.band_from = 2000;
  cfg.task = legged::kTrotInPlace;
  cfg.task.goal = {kWalk, 0.0, 0.0};
  const auto result =
      legged::lockstep_run(std::filesystem::path(LEGGED_MENAGERIE_DIR), cfg);
  CHECK(result.rollout_failures == 0);
  CHECK(result.min_height > 0.28);
  CHECK(result.max_height < 0.30);
  CHECK(std::abs(result.truth.x[0] - kWalk) < 0.04);
  CHECK(std::abs(result.truth.x[1]) < 0.04);
}
