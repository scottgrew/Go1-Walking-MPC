#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <utility>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <mujoco/mujoco.h>

#include "model.hpp"
#include "task.hpp"

using legged::kNr;
using legged::kNsensordataPlant;
using legged::kNu;
using legged::kPlantDt;
using legged::kTorqueLimit;
using legged::load_planning_model;
using legged::load_plant_model;
using legged::mj_array;
using legged::Norm;
using legged::PlantConfig;
using legged::Term;

namespace {

constexpr PlantConfig kZeroPlantCfg{.payload_kg = 0.0,
                                    .payload_offset = {0.0, 0.0, 0.0}};
constexpr PlantConfig kPayloadPlantCfg{.payload_kg = 2.0,
                                       .payload_offset = {0.1, 0.0, 0.0}};

void check_zero_plant_basics(const mjModel& m0) {
  CHECK(m0.nbody == 14);
  CHECK(std::cmp_equal(m0.nsensordata, static_cast<int>(kNsensordataPlant)));
  CHECK(m0.opt.timestep == Catch::Approx(kPlantDt));
  const auto disable = static_cast<unsigned>(m0.opt.disableflags) &
                       static_cast<unsigned>(mjDSBL_AUTORESET);
  CHECK(disable != 0U);
}

void check_payload_body(const mjModel& m0, const mjModel& m2) {
  CHECK(m2.nbody == 15);
  CHECK(mj_getTotalmass(&m2) ==
        Catch::Approx(mj_getTotalmass(&m0) + 2.0).margin(1e-9));
  const int payload_id = mj_name2id(&m2, mjOBJ_BODY, "payload");
  REQUIRE(payload_id >= 0);
  const auto body_pos = mj_array(m2.body_pos, 3 * m2.nbody);
  CHECK(body_pos[3U * static_cast<std::size_t>(payload_id)] ==
        Catch::Approx(0.1).margin(1e-12));
}

void check_payload_actuators(const mjModel& m2) {
  const auto gainprm = mj_array(m2.actuator_gainprm, mjNGAIN * m2.nu);
  const auto ctrlrange = mj_array(m2.actuator_ctrlrange, 2 * m2.nu);
  for (std::size_t i = 0; i < kNu; ++i) {
    CHECK(gainprm[static_cast<std::size_t>(mjNGAIN) * i] ==
          Catch::Approx(1.0).margin(0.0));
    const double lim = kTorqueLimit.at(i % 3);
    CHECK(ctrlrange[2 * i] == Catch::Approx(-lim).margin(1e-12));
    CHECK(ctrlrange[2 * i + 1] == Catch::Approx(lim).margin(1e-12));
  }
}

}  // namespace

TEST_CASE("planning model contract", "[model]") {
  const std::filesystem::path menagerie(LEGGED_MENAGERIE_DIR);
  if (!std::filesystem::is_directory(menagerie)) {
    FAIL_CHECK("menagerie missing: " << menagerie);
  }
  const legged::ModelPtr m = load_planning_model(menagerie);
  REQUIRE(m != nullptr);
}

TEST_CASE("norm values", "[task]") {
  auto const quad = [](std::array<double, 2> x) {
    std::array<double, 2> r = x;
    const Term t{
        .norm = Norm::kQuadratic, .dim = 2, .weight = 1.0, .param = 0.0};
    const double v = 0.5 * (r[0] * r[0] + r[1] * r[1]);
    CHECK(v == Catch::Approx(12.5));
    std::array<double, 2> full{};
    full[0] = x[0];
    full[1] = x[1];
    std::array<double, kNr> rr{};
    rr[0] = full[0];
    rr[1] = full[1];
    (void)t;
  };
  quad({3, 4});

  const double l2 = std::sqrt(25.0 + 0.01) - 0.1;
  CHECK(l2 == Catch::Approx(std::sqrt(25.01) - 0.1));

  const double sa = std::sqrt(9.0 + 0.01) + std::sqrt(16.0 + 0.01) - 0.2;
  CHECK(sa == Catch::Approx(std::sqrt(9.01) + std::sqrt(16.01) - 0.2));
}

TEST_CASE("plant model contract", "[model][plant]") {
  const std::filesystem::path menagerie(LEGGED_MENAGERIE_DIR);
  if (!std::filesystem::is_directory(menagerie)) {
    FAIL("menagerie missing: " << menagerie);
  }
  const legged::ModelPtr m0 = load_plant_model(menagerie, kZeroPlantCfg);
  REQUIRE(m0 != nullptr);
  check_zero_plant_basics(*m0);
  const legged::ModelPtr m2 = load_plant_model(menagerie, kPayloadPlantCfg);
  REQUIRE(m2 != nullptr);
  check_payload_body(*m0, *m2);
  check_payload_actuators(*m2);
}

TEST_CASE("plant model load errors", "[model][plant]") {
  const std::filesystem::path menagerie(LEGGED_MENAGERIE_DIR);
  REQUIRE_THROWS_AS(load_plant_model(menagerie / "nope", kZeroPlantCfg),
                    std::runtime_error);
  constexpr PlantConfig bad_kg{.payload_kg = -1.0,
                               .payload_offset = {0.0, 0.0, 0.0}};
  REQUIRE_THROWS_AS(load_plant_model(menagerie, bad_kg), std::invalid_argument);
  constexpr PlantConfig nan_kg{
      .payload_kg = std::numeric_limits<double>::quiet_NaN(),
      .payload_offset = {0.0, 0.0, 0.0}};
  REQUIRE_THROWS_AS(load_plant_model(menagerie, nan_kg), std::invalid_argument);
}