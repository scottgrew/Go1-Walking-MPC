// Plant sensor noise. The oracle is a twin plant without noise: noise never
// feeds back into the commands, so the two plants share every state and the
// readout difference is the injected noise alone.
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <mujoco/mujoco.h>

#include "model.hpp"
#include "msg.hpp"
#include "plant.hpp"

namespace {

std::filesystem::path menagerie() {
  return LEGGED_MENAGERIE_DIR;
}
constexpr legged::PlantConfig kCfg{.payload_kg = 0.0,
                                   .payload_offset = {0.0, 0.0, 0.0}};
constexpr std::uint64_t kSeed = 7;
constexpr int kSteps = 5000;

legged::LowCmd home_cmd(const mjModel& m) {
  legged::LowCmd cmd{};
  const auto home = legged::home_qpos(m);
  for (std::size_t i = 0; i < legged::kNu; ++i) {
    cmd.motor.at(i).q = static_cast<float>(home[legged::kQposJoint0 + i]);
    cmd.motor.at(i).kp = 100.0F;
  }
  return cmd;
}

struct Moments {
  double mean;
  double sd;
};

Moments moments(const std::vector<double>& x) {
  double sum = 0.0;
  for (const double v : x) {
    sum += v;
  }
  const double mean = sum / static_cast<double>(x.size());
  double ss = 0.0;
  for (const double v : x) {
    ss += (v - mean) * (v - mean);
  }
  return {.mean = mean,
          .sd = std::sqrt(ss / static_cast<double>(x.size() - 1))};
}

// Readout differences (noisy minus twin) per IMU channel: gyro x, y, z, then
// accel x, y, z.
struct ImuDiffs {
  std::array<std::vector<double>, 6> channel;
};

// Joint angles sit on the encoder grid within half a step of the twin's
// angles; everything but the IMU and the angles is untouched.
void check_readout_twins(const legged::LowState& a, const legged::LowState& b) {
  // float storage: one float ulp at |q| < 2 rad is below 2.4e-7 rad.
  constexpr double kFloatUlp = 2.4e-7;
  for (std::size_t i = 0; i < legged::kNu; ++i) {
    const auto q = static_cast<double>(a.motor.at(i).q);
    const double steps = q / legged::kEncoderQuantum;
    CHECK(std::abs(q - std::round(steps) * legged::kEncoderQuantum) <=
          kFloatUlp);
    CHECK(std::abs(q - static_cast<double>(b.motor.at(i).q)) <=
          0.5 * legged::kEncoderQuantum + kFloatUlp);
    CHECK(a.motor.at(i).dq == b.motor.at(i).dq);
  }
  CHECK(a.foot_force == b.foot_force);
}

ImuDiffs run_twins(legged::Plant& noisy, legged::Plant& clean) {
  const legged::LowCmd cmd = home_cmd(*noisy.model);
  legged::LowState a{};
  legged::LowState b{};
  ImuDiffs diffs;
  for (int k = 0; k < kSteps; ++k) {
    legged::plant_step(noisy, cmd, a);
    legged::plant_step(clean, cmd, b);
    for (std::size_t j = 0; j < 3; ++j) {
      diffs.channel.at(j).push_back(static_cast<double>(a.imu.gyroscope.at(j)) -
                                    static_cast<double>(b.imu.gyroscope.at(j)));
      diffs.channel.at(3 + j).push_back(
          static_cast<double>(a.imu.accelerometer.at(j)) -
          static_cast<double>(b.imu.accelerometer.at(j)));
    }
    check_readout_twins(a, b);
  }
  return diffs;
}

}  // namespace

TEST_CASE("noise: off by default, so a fresh plant reads as before",
          "[plant][noise]") {
  legged::Plant plant = legged::plant_make(menagerie(), kCfg);
  CHECK_FALSE(plant.noise.rng.has_value());
  CHECK(plant.noise.gyro_bias == std::array<double, 3>{0.0, 0.0, 0.0});
  CHECK(plant.noise.accel_bias == std::array<double, 3>{0.0, 0.0, 0.0});
}

TEST_CASE(
    "noise: white noise and a constant bias on the IMU, a quantized "
    "encoder",
    "[plant][noise]") {
  legged::Plant noisy = legged::plant_make(menagerie(), kCfg);
  legged::Plant clean = legged::plant_make(menagerie(), kCfg);
  legged::plant_set_noise(
      noisy, legged::kGo1Imu,
      {.encoder_quantum = legged::kEncoderQuantum, .seed = kSeed});
  const ImuDiffs diffs = run_twins(noisy, clean);
  // Per-sample standard deviation of white noise of density s sampled every
  // dt: s / sqrt(dt).
  const double gyro_sd =
      legged::kGo1Imu.gyro_density / std::sqrt(legged::kPlantDt);
  const double accel_sd =
      legged::kGo1Imu.accel_density / std::sqrt(legged::kPlantDt);
  const auto n = static_cast<double>(kSteps);
  for (std::size_t j = 0; j < 3; ++j) {
    const Moments gyro = moments(diffs.channel.at(j));
    const Moments accel = moments(diffs.channel.at(3 + j));
    // 5 sigma: the mean's sd is sd / sqrt(n), the sample sd's about
    // sd / sqrt(2n) (1%), plus float storage of the readout.
    CHECK(std::abs(gyro.mean - noisy.noise.gyro_bias.at(j)) <
          5.0 * gyro_sd / std::sqrt(n) + 1e-6);
    CHECK(std::abs(accel.mean - noisy.noise.accel_bias.at(j)) <
          5.0 * accel_sd / std::sqrt(n) + 1e-5);
    CHECK(std::abs(gyro.sd / gyro_sd - 1.0) < 0.05);
    CHECK(std::abs(accel.sd / accel_sd - 1.0) < 0.05);
  }
}

TEST_CASE("noise: per-run biases spread as the datasheet offsets",
          "[plant][noise]") {
  legged::Plant plant = legged::plant_make(menagerie(), kCfg);
  constexpr int kRuns = 200;
  std::vector<double> gyro;
  std::vector<double> accel;
  for (std::uint64_t seed = 0; seed < kRuns; ++seed) {
    legged::plant_set_noise(
        plant, legged::kGo1Imu,
        {.encoder_quantum = legged::kEncoderQuantum, .seed = seed});
    for (std::size_t j = 0; j < 3; ++j) {
      gyro.push_back(plant.noise.gyro_bias.at(j));
      accel.push_back(plant.noise.accel_bias.at(j));
    }
  }
  // 600 draws each: the sample sd is within 25% of the offset (about 9 sigma
  // of its own spread, 2.9%), and the mean within 5 sigma of zero.
  const Moments g = moments(gyro);
  const Moments a = moments(accel);
  CHECK(std::abs(g.sd / legged::kGo1Imu.gyro_offset - 1.0) < 0.25);
  CHECK(std::abs(a.sd / legged::kGo1Imu.accel_offset - 1.0) < 0.25);
  CHECK(std::abs(g.mean) <
        5.0 * legged::kGo1Imu.gyro_offset / std::sqrt(600.0));
  CHECK(std::abs(a.mean) <
        5.0 * legged::kGo1Imu.accel_offset / std::sqrt(600.0));
}

TEST_CASE("noise: the same seed gives the same readout", "[plant][noise]") {
  std::array<legged::LowState, 2> last{};
  for (legged::LowState& out : last) {
    legged::Plant plant = legged::plant_make(menagerie(), kCfg);
    legged::plant_set_noise(
        plant, legged::kGo1Imu,
        {.encoder_quantum = legged::kEncoderQuantum, .seed = kSeed});
    const legged::LowCmd cmd = home_cmd(*plant.model);
    for (int k = 0; k < 100; ++k) {
      legged::plant_step(plant, cmd, out);
    }
  }
  CHECK(last[0].imu.gyroscope == last[1].imu.gyroscope);
  CHECK(last[0].imu.accelerometer == last[1].imu.accelerometer);
  for (std::size_t i = 0; i < legged::kNu; ++i) {
    CHECK(last[0].motor.at(i).q == last[1].motor.at(i).q);
  }
}
