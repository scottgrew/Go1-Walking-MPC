#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iterator>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "record.hpp"
#include "run.hpp"

namespace {

const std::filesystem::path kMenagerie(LEGGED_MENAGERIE_DIR);

}  // namespace

TEST_CASE("recording a run does not change it and keeps its last pose",
          "[record]") {
  Recording rec;
  RunConfig cfg;
  cfg.steps = 101;
  cfg.solve_every = 25;
  cfg.lanes = 8;
  const auto plain = lockstep_run(kMenagerie, cfg);
  cfg.record = &rec;
  const auto recorded = lockstep_run(kMenagerie, cfg);
  CHECK(recorded.hash == plain.hash);
  REQUIRE(rec.frames.size() == 10);
  // The run starts at tick 0; its first recorded tick is 10.
  const Frame& first = rec.frames.front();
  const Frame& last = rec.frames.back();
  CHECK(std::abs(first.t - 0.010) < 1e-9);
  CHECK(std::abs(last.t - 0.100) < 1e-9);
  CHECK(std::abs(last.qpos.at(2) - recorded.truth.x[2]) < 1e-3);
  CHECK(last.foot_force.at(0) > 10.0);
  CHECK(last.plan_t0 <= last.t);
  CHECK(last.t - last.plan_t0 < 0.03);
  CHECK(std::abs(last.plan_qpos.at(2) - last.qpos.at(2)) < 0.01);
}

TEST_CASE("realtime recording has truth on every frame", "[record]") {
  Recording rec;
  RunConfig cfg;
  cfg.steps = 200;
  cfg.lanes = 6;
  cfg.record = &rec;
  realtime_run(kMenagerie, cfg);
  REQUIRE(rec.frames.size() == 20);
  for (const Frame& frame : rec.frames) {
    CHECK(std::isfinite(frame.t));
    CHECK(std::isfinite(frame.qpos.at(2)));
  }
}

TEST_CASE("recording file is a NumPy structured array", "[record]") {
  Recording rec;
  record_start(rec, 0, 30, {1.0, 0.0, 0.0});
  const auto path =
      std::filesystem::temp_directory_path() / "legged_test_record.npy";
  record_write(rec, path);
  std::ifstream in(path, std::ios::binary);
  const std::string bytes{std::istreambuf_iterator<char>(in), {}};
  std::filesystem::remove(path);
  REQUIRE(bytes.size() > 10);
  CHECK(bytes.substr(1, 5) == "NUMPY");
  const std::size_t header = bytes.find('\n') + 1;
  CHECK(header % 64 == 0);
  CHECK(bytes.size() - header == 3 * sizeof(Frame));
  CHECK_THROWS(record_write(rec, "/nonexistent/run.npy"));
}
