#pragma once

#include <array>
#include <cassert>
#include <cstddef>
#include <filesystem>
#include <iterator>
#include <memory>
#include <numbers>
#include <span>
#include <type_traits>
#include <utility>  // IWYU pragma: keep

#include <Eigen/Core>

#include "mujoco_fwd.hpp"

namespace legged {

inline constexpr std::size_t kNq = 19;
inline constexpr std::size_t kNv = 18;
inline constexpr std::size_t kNu = 12;
inline constexpr std::size_t kNa = 0;
inline constexpr std::size_t kNs = kNq + kNv;
inline constexpr std::size_t kNx = 2 * kNv;
inline constexpr std::size_t kKnots = 35;
inline constexpr double kPlanDt = 0.01;
inline constexpr double kPlantDt = 0.001;
inline constexpr std::size_t kFeedbackEvery = 3;
inline constexpr std::size_t kLanes = 8;
// MJPC iLQG's line search: nine steps log-spaced from 1 to 1e-3, then 0.
inline constexpr std::size_t kLineSearch = 10;
inline constexpr std::array<double, kLineSearch> kAlpha = {
    1.0,
    0.42169650342858228,
    0.17782794100389229,
    0.074989420933245593,
    0.031622776601683798,
    0.013335214321633242,
    0.0056234132519034918,
    0.0023713737056616558,
    0.0010000000000000002,
    0.0};
inline constexpr double kFdEps = 1e-6;
// MJPC iLQG's control regularization (backward_pass.cc, settings.h).
inline constexpr double kRhoInit = 1.0;
inline constexpr double kRhoFactor = 2.0;
inline constexpr double kRhoMin = 1e-6;
inline constexpr double kRhoMax = 1e6;
inline constexpr std::size_t kRhoTries = 5;
// Sliding friction of the feet in the paper's go1.xml; menagerie has 0.8.
inline constexpr double kFootFriction = 1.2;
inline constexpr double kMaxPlanAge = 0.1;
inline constexpr double kImpratio = 100.0;

inline constexpr int kBodyTrunk = 1;
inline constexpr int kKeyHome = 0;

struct PlantConfig {
  double payload_kg;
  std::array<double, 3> payload_offset;
};

// Body IMU noise. The Go1 IMU part is not published; stand-in Bosch BMI088,
// datasheet BST-BMI088-DS001-13 rev 1.3: gyro noise density 0.014
// deg/s/sqrt(Hz), accel noise density 190 ug/sqrt(Hz) (Z, the larger axis),
// typical offsets 1 deg/s and 20 mg. The datasheet gives no bias instability:
// offsets are constant over a run.
struct ImuNoise {
  double gyro_density;   // rad/s/sqrt(Hz)
  double accel_density;  // m/s^2/sqrt(Hz)
  double gyro_offset;    // rad/s, standard deviation of the per-run bias
  double accel_offset;   // m/s^2, standard deviation of the per-run bias
};
inline constexpr double kStandardGravity = 9.80665;  // m/s^2 per g.
inline constexpr ImuNoise kGo1Imu{
    .gyro_density = 0.014 * std::numbers::pi / 180.0,
    .accel_density = 190e-6 * kStandardGravity,
    .gyro_offset = 1.0 * std::numbers::pi / 180.0,
    .accel_offset = 20e-3 * kStandardGravity};
// Joint angle step: Unitree GO-M8010-6 motor page, 15-bit rotor encoder and
// a 1:6.33 reduction.
inline constexpr double kEncoderQuantum =
    2.0 * std::numbers::pi / (32768.0 * 6.33);

// Foot sites FR, FL, RR, RL of the planning model (go1.xml, sphere radius
// 0.023 at the end of each calf); leg i owns dofs 6 + 3i .. 8 + 3i.
inline constexpr std::array<int, 4> kFootSites = {2, 3, 4, 5};

// Sensordata of the plant model, in the order model.cpp adds the sensors.
inline constexpr std::size_t kAdrGyro = 0;
inline constexpr std::size_t kAdrAccel = 3;
inline constexpr std::size_t kAdrFrameQuat = 6;
inline constexpr std::size_t kAdrJointPos = 10;
inline constexpr std::size_t kAdrJointVel = 22;
inline constexpr std::size_t kAdrTorque = 34;
inline constexpr std::size_t kAdrTouch = 46;
inline constexpr std::size_t kNsensordataPlant = 50;
inline constexpr std::size_t kQposJoint0 = 7;
inline constexpr std::size_t kQvelJoint0 = 6;
inline constexpr std::array<double, 3> kTorqueLimit = {23.7, 23.7, 35.55};
inline constexpr double kPayloadRadius = 0.02;

static_assert(kAlpha.back() == 0.0);

constexpr int mj_count(std::size_t n) {
  assert(std::in_range<int>(n));
  return static_cast<int>(n);
}

template <class T>
constexpr std::span<T> mj_array(T* data, int size) {
  return std::span<T>(data, static_cast<std::size_t>(size));
}

// MuJoCo's layout: matrices row-major.
template <int R, int C = 1>
using Mat = Eigen::Matrix<double, R, C,
                          C == 1 ? static_cast<int>(Eigen::ColMajor)
                                 : static_cast<int>(Eigen::RowMajor)>;

// R x C values at p as an Eigen matrix, without a copy.
template <int R, int C = 1, class T>
auto view(T* p) {
  using M = std::conditional_t<std::is_const_v<T>, const Mat<R, C>, Mat<R, C>>;
  return Eigen::Map<M>(p);
}

// The i-th of the R x C matrices stored one after another at p.
template <int R, int C = 1, class T>
auto row(T* p, std::size_t i) {
  return view<R, C>(std::next(p, static_cast<std::ptrdiff_t>(i) * R * C));
}

using State = Mat<kNs>;  // qpos, then qvel
struct TimedState {
  double time;
  State x;
};
using Tangent = Mat<kNx>;  // difference of two states
using Accel = Mat<kNv>;
using Ctrl = Mat<kNu>;
using GainMatrix = Mat<kNu, kNx>;
// One value per knot, the terminal one included.
template <class T>
using Knots = std::array<T, kKnots + 1>;

struct MjFree {
  void operator()(mjModel* m) const;
  void operator()(mjData* d) const;
};
using ModelPtr = std::unique_ptr<mjModel, MjFree>;
using DataPtr = std::unique_ptr<mjData, MjFree>;
DataPtr data_make(const mjModel& m);

std::span<const double, kNq> home_qpos(const mjModel& m);
std::span<const double, kNu> home_ctrl(const mjModel& m);
State read_state(const mjData& d);

// Throw std::runtime_error when the scene cannot load, or a size or index
// above is not the model's.
ModelPtr load_planning_model(const std::filesystem::path& menagerie_dir);
ModelPtr load_plant_model(const std::filesystem::path& menagerie_dir,
                          const PlantConfig& cfg);

}  // namespace legged
