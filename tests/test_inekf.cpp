// Contact-aided InEKF (Hartley et al., IJRR 2020). Every oracle is written
// here from the paper or from closed-form kinematics: the error dynamics A of
// Hartley (28) integrated by RK4, the SE_K(3) exponential and logarithm, an
// analytic circle, and scalar variance recursions.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <random>

#include <Eigen/Dense>
#include <catch2/catch_test_macros.hpp>
#include <mujoco/mujoco.h>

#include "estimate.hpp"
#include "model.hpp"
#include "msg.hpp"
#include "plant.hpp"
#include "run.hpp"

namespace {

using Mat3 = Eigen::Matrix3d;
using Vec3 = Eigen::Vector3d;
using MatP = Eigen::Matrix<double, 27, 27, Eigen::RowMajor>;
using Mat9 = Eigen::Matrix<double, 9, 9>;
using Vec9 = Eigen::Matrix<double, 9, 1>;

std::filesystem::path menagerie() {
  return LEGGED_MENAGERIE_DIR;
}
// Gravity as a float sample can carry it, so a resting accelerometer cancels
// it exactly.
const double kG = static_cast<double>(9.81F);
constexpr std::size_t kPhi = 0;
constexpr std::size_t kV = 3;
constexpr std::size_t kP = 6;
constexpr std::size_t kD = 9;
constexpr std::size_t kBg = 21;
constexpr std::size_t kBa = 24;
constexpr float kLoaded = 30.0F;  // N, a stance foot (29.2-33.3 N measured).

Mat3 skew(const Vec3& w) {
  Mat3 s;
  s << 0.0, -w.z(), w.y(), w.z(), 0.0, -w.x(), -w.y(), w.x(), 0.0;
  return s;
}

Mat3 exp_so3(const Vec3& phi) {
  const double t = phi.norm();
  if (t < 1e-12) {
    return Mat3::Identity() + skew(phi);
  }
  const Mat3 k = skew(phi / t);
  return Mat3::Identity() + std::sin(t) * k + (1.0 - std::cos(t)) * k * k;
}

Vec3 log_so3(const Mat3& r) {
  const double c = std::clamp((r.trace() - 1.0) / 2.0, -1.0, 1.0);
  const double t = std::acos(c);
  const Vec3 axis(r(2, 1) - r(1, 2), r(0, 2) - r(2, 0), r(1, 0) - r(0, 1));
  if (t < 1e-12) {
    return axis / 2.0;
  }
  return axis * t / (2.0 * std::sin(t));
}

// Left Jacobian of SO(3).
Mat3 jac_left(const Vec3& phi) {
  const double t = phi.norm();
  const Mat3 k = skew(phi);
  if (t < 1e-9) {
    return Mat3::Identity() + 0.5 * k;
  }
  return Mat3::Identity() + (1.0 - std::cos(t)) / (t * t) * k +
         (t - std::sin(t)) / (t * t * t) * k * k;
}

struct Sample {
  Vec3 gyro;
  Vec3 accel;
};

legged::Imu imu_of(const Sample& sample) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  legged::Imu imu{};
  imu.quaternion = {nan, nan, nan, nan};
  for (Eigen::Index j = 0; j < 3; ++j) {
    const auto k = static_cast<std::size_t>(j);
    imu.gyroscope.at(k) = static_cast<float>(sample.gyro(j));
    imu.accelerometer.at(k) = static_cast<float>(sample.accel(j));
  }
  return imu;
}

legged::InekfConfig config_of(const legged::InekfNoise& noise,
                              const legged::InekfInit& init) {
  return {.noise = noise,
          .init = init,
          .gravity = Vec3(0.0, 0.0, -kG),
          .contact_force = 15.63,
          .ground = std::nullopt};
}

constexpr legged::InekfNoise kNoNoise{.gyro = 0.0,
                                      .accel = 0.0,
                                      .gyro_bias = 0.0,
                                      .accel_bias = 0.0,
                                      .foot_slip = 0.0,
                                      .foot_sink = 0.0,
                                      .encoder = 0.0};
constexpr legged::InekfInit kNoInit{
    .phi = 0.0, .v = 0.0, .p = 0.0, .bg = 0.0, .ba = 0.0};
// Biases frozen (zero initial sigma, zero random walk).
constexpr legged::InekfNoise kT2Noise{.gyro = 0.01,
                                      .accel = 0.1,
                                      .gyro_bias = 0.0,
                                      .accel_bias = 0.0,
                                      .foot_slip = 0.1,
                                      .foot_sink = 0.1,
                                      .encoder = 1e-3};
constexpr legged::InekfInit kT2Init{
    .phi = 0.01, .v = 0.1, .p = 0.01, .bg = 0.0, .ba = 0.0};

legged::State base(const Vec3& p, const Eigen::Quaterniond& q, const Vec3& v) {
  legged::State x = legged::State::Zero();
  x.head<7>() << p, q.w(), q.vec();
  x.segment<3>(legged::kNq) = v;
  return x;
}

legged::State at_rest(const Eigen::Quaterniond& q) {
  return base(Vec3::Zero(), q, Vec3::Zero());
}

legged::InekfState started(const legged::InekfConfig& cfg) {
  legged::InekfState s{};
  REQUIRE(legged::inekf_init(s, at_rest(Eigen::Quaterniond::Identity()), cfg));
  return s;
}

// Home joint angles and their kinematics on the planning model.
struct Home {
  legged::ModelPtr plan;
  legged::DataPtr scratch;
  legged::LowState low;
  legged::Legs legs;
};

Home home(const float foot_force) {
  Home h{.plan = legged::load_planning_model(menagerie()),
         .scratch = nullptr,
         .low = {},
         .legs = {}};
  h.scratch = legged::data_make(*h.plan);
  const auto key = legged::home_qpos(*h.plan);
  for (std::size_t i = 0; i < legged::kNu; ++i) {
    h.low.motor.at(i).q = static_cast<float>(key[legged::kQposJoint0 + i]);
  }
  h.low.foot_force = {foot_force, foot_force, foot_force, foot_force};
  h.low.imu = imu_of({.gyro = Vec3::Zero(), .accel = Vec3(0.0, 0.0, kG)});
  h.legs = legged::leg_kinematics(*h.plan, *h.scratch,
                                  legged::joint_readings(h.low).q);
  return h;
}

// Level at p, with the feet where they are for a trunk at the origin.
void place_at(legged::InekfState& s, const legged::Legs& legs, const Vec3& p) {
  s.X << Mat3::Identity(), Vec3::Zero(), p, legs[0].p, legs[1].p, legs[2].p,
      legs[3].p;
}

// One control tick: the sample describes the start of the step, so the
// filter corrects there, then propagates across the step.
void tick(legged::InekfState& s, const Home& h, const legged::InekfConfig& cfg,
          const double dt) {
  CHECK(legged::inekf_correct(s, h.low, h.legs, cfg));
  REQUIRE(legged::inekf_propagate(s, h.low.imu, dt, cfg));
}

bool same(const legged::InekfState& a, const legged::InekfState& b) {
  return a.X == b.X && a.bg == b.bg && a.ba == b.ba && a.P == b.P &&
         a.contact == b.contact && a.loaded_for == b.loaded_for;
}

void check_symmetric_psd(const MatP& p) {
  const double scale = std::max(1.0, p.cwiseAbs().maxCoeff());
  CHECK((p - p.transpose()).cwiseAbs().maxCoeff() <= 1e-12 * scale);
  const Eigen::SelfAdjointEigenSolver<MatP> eig(p);
  CHECK(eig.eigenvalues().minCoeff() >= -1e-12 * scale);
}

// Circle at constant body rate w about z with constant body specific force
// (a, 0, g): world acceleration a (cos wt, sin wt, 0) from rest at the origin.
struct Circle {
  Mat3 R;
  Vec3 v;
  Vec3 p;
};

Circle circle_at(const double t) {
  constexpr double kW = 2.0;
  constexpr double kA = 1.5;
  return {
      .R = exp_so3(Vec3(0.0, 0.0, kW * t)),
      .v = kA / kW * Vec3(std::sin(kW * t), 1.0 - std::cos(kW * t), 0.0),
      .p = kA / kW *
           Vec3((1.0 - std::cos(kW * t)) / kW, t - std::sin(kW * t) / kW, 0.0)};
}

void check_circle(const double dt, const int steps) {
  legged::InekfState s = started(config_of(kNoNoise, kNoInit));
  const legged::Imu imu =
      imu_of({.gyro = Vec3(0.0, 0.0, 2.0), .accel = Vec3(1.5, 0.0, kG)});
  for (int k = 0; k < steps; ++k) {
    REQUIRE(legged::inekf_propagate(s, imu, dt, config_of(kNoNoise, kNoInit)));
  }
  const Circle c = circle_at(dt * steps);
  CHECK((s.R() - c.R).cwiseAbs().maxCoeff() < 1e-9);
  CHECK((s.v() - c.v).cwiseAbs().maxCoeff() < 1e-9);
  CHECK((s.p() - c.p).cwiseAbs().maxCoeff() < 1e-9);
}

// Hartley (28): continuous error dynamics of the right-invariant error with
// biases, along the estimated trajectory.
MatP error_dynamics(const Mat3& r, const Vec3& v, const Vec3& p,
                    const std::array<Vec3, 4>& d, const Vec3& g) {
  MatP a = MatP::Zero();
  a.block<3, 3>(kPhi, kBg) = -r;
  a.block<3, 3>(kV, kPhi) = skew(g);
  a.block<3, 3>(kV, kBg) = -skew(v) * r;
  a.block<3, 3>(kV, kBa) = -r;
  a.block<3, 3>(kP, kV) = Mat3::Identity();
  a.block<3, 3>(kP, kBg) = -skew(p) * r;
  for (std::size_t i = 0; i < 4; ++i) {
    a.block<3, 3>(static_cast<Eigen::Index>(kD + 3 * i), kBg) =
        -skew(d.at(i)) * r;
  }
  return a;
}

struct Flow {
  Mat3 R;
  Vec3 v;
  Vec3 p;
  MatP phi;
};

struct Inputs {
  Vec3 wb;
  Vec3 ab;
  Vec3 g;
  std::array<Vec3, 4> d;
};

Flow flow_rate(const Flow& f, const Inputs& in) {
  return {.R = f.R * skew(in.wb),
          .v = f.R * in.ab + in.g,
          .p = f.v,
          .phi = error_dynamics(f.R, f.v, f.p, in.d, in.g) * f.phi};
}

Flow flow_step(const Flow& f, const Flow& k, const double h) {
  return {.R = f.R + h * k.R,
          .v = f.v + h * k.v,
          .p = f.p + h * k.p,
          .phi = f.phi + h * k.phi};
}

Flow rk4(Flow f, const Inputs& in, const double dt, const int substeps) {
  const double h = dt / substeps;
  for (int k = 0; k < substeps; ++k) {
    const Flow k1 = flow_rate(f, in);
    const Flow k2 = flow_rate(flow_step(f, k1, h / 2.0), in);
    const Flow k3 = flow_rate(flow_step(f, k2, h / 2.0), in);
    const Flow k4 = flow_rate(flow_step(f, k3, h), in);
    f = {.R = f.R + h / 6.0 * (k1.R + 2.0 * k2.R + 2.0 * k3.R + k4.R),
         .v = f.v + h / 6.0 * (k1.v + 2.0 * k2.v + 2.0 * k3.v + k4.v),
         .p = f.p + h / 6.0 * (k1.p + 2.0 * k2.p + 2.0 * k3.p + k4.p),
         .phi =
             f.phi + h / 6.0 * (k1.phi + 2.0 * k2.phi + 2.0 * k3.phi + k4.phi)};
  }
  return f;
}

// exp of the (phi, v, p) part of a right-invariant error, applied on the left.
struct Pose {
  Mat3 R;
  Vec3 v;
  Vec3 p;
};

Pose perturb(const Vec9& xi, const Pose& x) {
  const Mat3 e = exp_so3(xi.segment<3>(0));
  const Mat3 j = jac_left(xi.segment<3>(0));
  return {.R = e * x.R,
          .v = e * x.v + j * xi.segment<3>(3),
          .p = e * x.p + j * xi.segment<3>(6)};
}

// log(X_est X_true^-1) on the (phi, v, p) block, Hartley (23).
Vec9 error_of(const Pose& est, const Pose& truth) {
  const Mat3 re = est.R * truth.R.transpose();
  const Vec3 phi = log_so3(re);
  const Mat3 jinv = jac_left(phi).inverse();
  Vec9 xi;
  xi << phi, jinv * (est.v - re * truth.v), jinv * (est.p - re * truth.p);
  return xi;
}

Pose truth_pose(const legged::Truth& t) {
  const Eigen::Quaterniond q(t.x[3], t.x[4], t.x[5], t.x[6]);
  return {.R = q.normalized().toRotationMatrix(),
          .v = t.x.segment<3>(legged::kNq),
          .p = t.x.head<3>()};
}

// Initial error drawn from the filter's own P0, applied to the settled truth.
legged::TimedState start_of(const std::uint64_t seed,
                            const legged::InekfConfig& cfg,
                            const legged::Truth& truth) {
  std::mt19937_64 rng(seed + 1000);
  std::normal_distribution<double> unit(0.0, 1.0);
  const std::array<double, 3> sigmas = {cfg.init.phi, cfg.init.v, cfg.init.p};
  Vec9 xi0;
  for (Eigen::Index k = 0; k < 9; ++k) {
    xi0(k) = sigmas.at(static_cast<std::size_t>(k / 3)) * unit(rng);
  }
  const Pose start = perturb(xi0, truth_pose(truth));
  return {.time = truth.time,
          .x = base(start.p, Eigen::Quaterniond(start.R), start.v)};
}

struct HeightRun {
  double error_z;
  double var_z;
};

// The noiseless plant standing under the home PD command; after 1 s the
// filter starts at the settled truth with p.z raised by offset_z, then 2 s of
// correct-then-propagate ticks on the plant's readout.
HeightRun stand_height_run(const legged::InekfConfig& cfg,
                           const double offset_z) {
  constexpr legged::PlantConfig kPlant{.payload_kg = 0.0,
                                       .payload_offset = {0.0, 0.0, 0.0}};
  constexpr int kSettleTicks = 1000;
  constexpr int kRunTicks = 2000;
  constexpr float kPdKp = 100.0F;
  legged::Plant plant = legged::plant_make(menagerie(), kPlant);
  const legged::ModelPtr planning = legged::load_planning_model(menagerie());
  const legged::DataPtr scratch = legged::data_make(*planning);
  const auto home_qpos = legged::home_qpos(*plant.model);
  legged::LowCmd cmd{};
  for (std::size_t i = 0; i < legged::kNu; ++i) {
    cmd.motor.at(i).q = static_cast<float>(home_qpos[legged::kQposJoint0 + i]);
    cmd.motor.at(i).kp = kPdKp;
  }
  legged::LowState low{};
  for (int k = 0; k < kSettleTicks; ++k) {
    legged::plant_step(plant, cmd, low);
  }
  legged::State start = legged::plant_truth(plant).x;
  start[2] += offset_z;
  legged::InekfState s{};
  REQUIRE(legged::inekf_init(s, start, cfg));
  for (int k = 0; k < kRunTicks; ++k) {
    const legged::Legs legs = legged::leg_kinematics(
        *planning, *scratch, legged::joint_readings(low).q);
    legged::inekf_correct(s, low, legs, cfg);
    REQUIRE(legged::inekf_propagate(s, low.imu, legged::kPlantDt, cfg));
    legged::plant_step(plant, cmd, low);
  }
  const HeightRun result{.error_z = s.p().z() - legged::plant_truth(plant).x[2],
                         .var_z = s.P(kP + 2, kP + 2)};
  return result;
}

}  // namespace

TEST_CASE("inekf: ground contact makes height observable", "[inekf]") {
  const legged::ModelPtr planning = legged::load_planning_model(menagerie());
  legged::InekfConfig cfg = legged::inekf_config(*planning);
  constexpr double kOffset = 0.01;
  const HeightRun with_ground = stand_height_run(cfg, kOffset);
  CHECK(std::abs(with_ground.error_z) < 1e-3);
  CHECK(with_ground.var_z < 1e-6);
  cfg.ground.reset();
  const HeightRun without_ground = stand_height_run(cfg, kOffset);
  CHECK(std::abs(without_ground.error_z) > 5e-3);
}

TEST_CASE("inekf: noiseless standing data leaves the state at rest",
          "[inekf]") {
  const Home h = home(kLoaded);
  legged::InekfConfig cfg = legged::inekf_config(*h.plan);
  cfg.gravity = Vec3(0.0, 0.0, -kG);
  cfg.ground.reset();  // The synthetic base sits at the origin, not on a floor.
  legged::InekfState s = started(cfg);
  for (int k = 0; k < 1000; ++k) {
    tick(s, h, cfg, 1e-3);
  }
  CHECK((s.R() - Mat3::Identity()).cwiseAbs().maxCoeff() < 1e-12);
  CHECK(s.v().cwiseAbs().maxCoeff() < 1e-12);
  CHECK(s.p().cwiseAbs().maxCoeff() < 1e-12);
  CHECK(s.contact == std::array<bool, 4>{true, true, true, true});
  for (std::size_t i = 0; i < legged::kFeet; ++i) {
    CHECK((s.X.col(static_cast<int>(5 + i)) - h.legs.at(i).p)
              .cwiseAbs()
              .maxCoeff() < 1e-12);
  }
  check_symmetric_psd(s.P);
}

TEST_CASE(
    "inekf: without contact the yaw and vertical variances follow "
    "their recursions",
    "[inekf]") {
  const Home h = home(0.0F);
  const legged::InekfConfig cfg = config_of(kT2Noise, kT2Init);
  legged::InekfState s = started(cfg);
  constexpr double kDt = 1e-3;
  constexpr int kSteps = 1000;
  // (v_z, p_z): P' = F P F^T + F diag(Sa^2, 0) F^T dt, F = [[1, 0], [dt, 1]].
  Eigen::Matrix2d pz = Eigen::Vector2d(0.1 * 0.1, 0.01 * 0.01).asDiagonal();
  Eigen::Matrix2d f;
  f << 1.0, 0.0, kDt, 1.0;
  const Eigen::Matrix2d q = Eigen::Vector2d(0.1 * 0.1, 0.0).asDiagonal();
  for (int k = 0; k < kSteps; ++k) {
    tick(s, h, cfg, kDt);
    pz = f * pz * f.transpose() + f * q * f.transpose() * kDt;
  }
  const MatP p = s.P;
  const double yaw = 0.01 * 0.01 + kSteps * kDt * 0.01 * 0.01;
  CHECK(std::abs(p(kPhi + 2, kPhi + 2) - yaw) <= 1e-10 * yaw);
  CHECK(std::abs(p(kV + 2, kV + 2) - pz(0, 0)) <= 1e-10 * pz(0, 0));
  CHECK(std::abs(p(kV + 2, kP + 2) - pz(0, 1)) <= 1e-10 * pz(0, 1));
  CHECK(std::abs(p(kP + 2, kP + 2) - pz(1, 1)) <= 1e-10 * pz(1, 1));
  CHECK(s.contact == std::array<bool, 4>{false, false, false, false});
  CHECK(p.block<12, 27>(kD, 0).cwiseAbs().maxCoeff() == 0.0);
  check_symmetric_psd(p);
}

TEST_CASE("inekf: contacts shrink the velocity variance", "[inekf]") {
  const legged::InekfConfig cfg = config_of(kT2Noise, kT2Init);
  std::array<Vec3, 2> var{};
  for (std::size_t run = 0; run < 2; ++run) {
    const Home h = home(run == 0 ? 0.0F : kLoaded);
    legged::InekfState s = started(cfg);
    for (int k = 0; k < 1000; ++k) {
      tick(s, h, cfg, 1e-3);
    }
    var.at(run) = s.P.diagonal().segment<3>(kV);
  }
  for (Eigen::Index j = 0; j < 3; ++j) {
    CHECK(var[1](j) < var[0](j));
  }
}

TEST_CASE("inekf: a constant-rate circle is integrated exactly", "[inekf]") {
  check_circle(1e-3, 1000);  // |w dt| 0.002: series branch.
  check_circle(0.245, 4);    // |w dt| 0.49: series branch at its edge.
  check_circle(0.255, 4);    // |w dt| 0.51: closed-form branch.
}

TEST_CASE("inekf: the covariance step equals RK4 of Hartley (28)", "[inekf]") {
  const legged::InekfConfig cfg = config_of(kNoNoise, kNoInit);
  legged::InekfState s{};
  const Mat3 r0 = exp_so3(Vec3(0.2, -0.1, 0.3));
  s.X << r0, Vec3(0.5, -0.2, 0.1), Vec3(0.1, 0.2, 0.3), Vec3(0.3, -0.2, 0.0),
      Vec3(0.3, 0.2, 0.0), Vec3(-0.1, -0.2, 0.0), Vec3(-0.1, 0.2, 0.05);
  s.bg = Vec3(0.01, -0.02, 0.03);
  s.ba = Vec3(0.1, 0.2, -0.1);
  s.contact = {true, true, true, true};
  s.P = MatP::Identity();
  // |wb dt| = 0.044 and |ab| = 13.4: inside the first-term Psi bound.
  const Vec3 gyro(20.0, -30.0, 25.0);
  const Vec3 accel(5.0, -3.0, 12.0);
  constexpr double kDt = 1e-3;
  Inputs in{
      .wb = gyro - s.bg, .ab = accel - s.ba, .g = Vec3(0.0, 0.0, -kG), .d = {}};
  for (std::size_t i = 0; i < 4; ++i) {
    in.d.at(i) = s.X.col(static_cast<int>(5 + i));
  }
  const Flow exact =
      rk4({.R = r0, .v = s.v(), .p = s.p(), .phi = MatP::Identity()}, in, kDt,
          1000);
  REQUIRE(legged::inekf_propagate(s, imu_of({.gyro = gyro, .accel = accel}),
                                  kDt, cfg));
  CHECK((s.R() - exact.R).cwiseAbs().maxCoeff() < 1e-9);
  CHECK((s.v() - exact.v).cwiseAbs().maxCoeff() < 1e-9);
  CHECK((s.p() - exact.p).cwiseAbs().maxCoeff() < 1e-9);
  const MatP expected = exact.phi * exact.phi.transpose();
  const double worst = (s.P - expected).cwiseAbs().maxCoeff();
  INFO("max |P - Phi Phi^T| = " << worst);
  CHECK(worst < 1e-6);
}

TEST_CASE("inekf: a contact update moves the position toward the feet",
          "[inekf]") {
  const Home h = home(kLoaded);
  const legged::InekfConfig cfg = config_of(kT2Noise, kT2Init);
  legged::InekfState s{};
  // Truth is the origin; the feet are at truth.
  place_at(s, h.legs, Vec3(0.1, 0.0, 0.0));
  s.contact = {true, true, true, true};
  MatP p = MatP::Zero();
  p.diagonal().segment<3>(kPhi).setConstant(1e-4);
  p.diagonal().segment<6>(kV).setConstant(1e-2);
  p.diagonal().segment<12>(kD).setConstant(1e-4);
  s.P = p;
  CHECK(legged::inekf_correct(s, h.low, h.legs, cfg));
  CHECK(s.p().x() > 0.0);
  CHECK(s.p().x() < 0.1);
}

TEST_CASE("inekf: q and -q give the same state; output has w >= 0", "[inekf]") {
  const legged::InekfConfig cfg = config_of(kT2Noise, kT2Init);
  const Eigen::Quaterniond q(
      Eigen::AngleAxisd(0.6, Vec3(1, 2, 3).normalized()));
  const Eigen::Quaterniond neg(-q.w(), -q.x(), -q.y(), -q.z());
  legged::InekfState a{};
  legged::InekfState b{};
  REQUIRE(legged::inekf_init(a, at_rest(q), cfg));
  REQUIRE(legged::inekf_init(b, at_rest(neg), cfg));
  CHECK((a.R() - b.R()).cwiseAbs().maxCoeff() < 1e-15);
  CHECK((a.R() - q.toRotationMatrix()).cwiseAbs().maxCoeff() < 1e-15);
  const Vec3 expected_p0(cfg.init.phi * cfg.init.phi, cfg.init.v * cfg.init.v,
                         cfg.init.p * cfg.init.p);
  CHECK(a.P(kPhi, kPhi) == expected_p0(0));
  CHECK(a.P(kV, kV) == expected_p0(1));
  CHECK(a.P(kP, kP) == expected_p0(2));
  CHECK(a.contact == std::array<bool, 4>{false, false, false, false});
}

TEST_CASE(
    "inekf: output is the unit quaternion with w >= 0 and the "
    "bias-corrected rate",
    "[inekf]") {
  const legged::InekfConfig cfg = config_of(kT2Noise, kT2Init);
  const Eigen::Quaterniond q(
      Eigen::AngleAxisd(0.6, Vec3(1, 2, 3).normalized()));
  const Eigen::Quaterniond neg(-q.w(), -q.x(), -q.y(), -q.z());
  legged::InekfState a{};
  REQUIRE(legged::inekf_init(a, at_rest(neg), cfg));
  a.bg = Vec3(0.01, -0.02, 0.03);
  a.X.col(3) = Vec3(0.4, 0.5, 0.6);
  a.X.col(4) = Vec3(1.0, 2.0, 3.0);
  legged::LowState low{};
  low.imu = imu_of({.gyro = Vec3(1.0, 2.0, 3.0), .accel = Vec3::Zero()});
  const legged::State out = legged::inekf_output(a, low);
  const Eigen::Quaterniond got(out[3], out[4], out[5], out[6]);
  CHECK(got.w() >= 0.0);
  CHECK(std::abs(got.norm() - 1.0) < 1e-12);
  CHECK(std::abs(got.dot(q) - 1.0) < 1e-12);  // q has w = cos 0.3 > 0.
  CHECK(out[0] == 1.0);
  CHECK(out[2] == 3.0);
  const Eigen::Matrix<double, 6, 1> rate = out.segment<6>(legged::kNq);
  CHECK(rate[1] == 0.5);
  CHECK((rate.tail<3>() - Vec3(0.99, 2.02, 2.97)).cwiseAbs().maxCoeff() <
        1e-12);
}

TEST_CASE("inekf: a bad initial quaternion is refused", "[inekf]") {
  const legged::InekfConfig cfg = config_of(kT2Noise, kT2Init);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  legged::InekfState s{};
  const legged::InekfState blank = s;
  legged::State bad = at_rest(Eigen::Quaterniond::Identity());
  bad[3] = nan;
  CHECK_FALSE(legged::inekf_init(s, bad, cfg));
  bad[3] = 1e-13;
  CHECK_FALSE(legged::inekf_init(s, bad, cfg));
  CHECK(same(s, blank));
}

TEST_CASE(
    "inekf: a bad step or sample is refused and leaves the state "
    "untouched",
    "[inekf]") {
  const legged::InekfConfig cfg = config_of(kT2Noise, kT2Init);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  legged::InekfState s = started(cfg);
  const legged::InekfState before = s;
  const legged::Imu rest =
      imu_of({.gyro = Vec3::Zero(), .accel = Vec3(0.0, 0.0, kG)});
  for (const double dt : {nan, 0.0, -1e-3}) {
    CHECK_FALSE(legged::inekf_propagate(s, rest, dt, cfg));
  }
  legged::Imu broken = rest;
  broken.accelerometer[1] = std::numeric_limits<float>::quiet_NaN();
  CHECK_FALSE(legged::inekf_propagate(s, broken, 1e-3, cfg));
  broken = rest;
  broken.gyroscope[2] = std::numeric_limits<float>::infinity();
  CHECK_FALSE(legged::inekf_propagate(s, broken, 1e-3, cfg));
  // |w dt| = 1.2 rad: outside the tested range of the series and closed form.
  CHECK_FALSE(legged::inekf_propagate(
      s, imu_of({.gyro = Vec3(0.0, 0.0, 2.0), .accel = Vec3(0.0, 0.0, kG)}),
      0.6, cfg));
  CHECK(same(s, before));
}

TEST_CASE("inekf: a foot that lands joins after the settle time", "[inekf]") {
  Home h = home(kLoaded);
  legged::InekfConfig cfg = config_of(kT2Noise, kT2Init);
  cfg.contact_settle = 0.0095;
  legged::InekfState s = started(cfg);
  tick(s, h, cfg, 1e-3);
  CHECK(s.contact == std::array<bool, 4>{true, true, true, true});
  h.low.foot_force.at(1) = 0.0F;
  tick(s, h, cfg, 1e-3);
  CHECK(s.contact == std::array<bool, 4>{true, false, true, true});
  h.low.foot_force.at(1) = kLoaded;
  for (int i = 0; i < 9; ++i) {
    tick(s, h, cfg, 1e-3);
    CHECK_FALSE(s.contact.at(1));
  }
  tick(s, h, cfg, 1e-3);
  CHECK(s.contact == std::array<bool, 4>{true, true, true, true});
}

TEST_CASE("inekf: a leg with a bad angle leaves contact; the others update",
          "[inekf]") {
  const Home h = home(kLoaded);
  const legged::InekfConfig cfg = config_of(kT2Noise, kT2Init);
  legged::InekfState s = started(cfg);
  tick(s, h, cfg, 1e-3);  // Rising edges: all four feet join.
  REQUIRE(s.contact == std::array<bool, 4>{true, true, true, true});
  legged::LowState low = h.low;
  low.motor.at(4).q = std::numeric_limits<float>::quiet_NaN();  // FL thigh.
  CHECK(legged::inekf_correct(s, low, h.legs, cfg));
  CHECK(s.contact == std::array<bool, 4>{true, false, true, true});
  const MatP p = s.P;
  CHECK(p.block<3, 27>(kD + 3, 0).cwiseAbs().maxCoeff() == 0.0);
  CHECK(p.block<27, 3>(0, kD + 3).cwiseAbs().maxCoeff() == 0.0);
  CHECK(p.block<3, 3>(kD, kD).cwiseAbs().maxCoeff() > 0.0);
}

TEST_CASE("inekf: an update with no innovation covariance is skipped",
          "[inekf]") {
  const Home h = home(kLoaded);
  const legged::InekfConfig cfg = config_of(kNoNoise, kNoInit);
  legged::InekfState s = started(cfg);
  s.contact = {true, true, true, true};
  place_at(s, h.legs, Vec3(0.1, 0.0, 0.0));
  const legged::InekfState before = s;
  CHECK_FALSE(legged::inekf_correct(s, h.low, h.legs, cfg));
  CHECK(same(s, before));
}

TEST_CASE("inekf: standing on the noisy plant is consistent",
          "[inekf][consistency]") {
  const legged::ModelPtr planning = legged::load_planning_model(menagerie());
  REQUIRE(planning != nullptr);
  const legged::InekfConfig cfg = legged::inekf_config(*planning);
  constexpr std::uint64_t kRuns = 20;
  double sum = 0.0;
  for (std::uint64_t seed = 1; seed <= kRuns; ++seed) {
    const legged::RunConfig run{
        .steps = 4000,
        .solve_every = 25,
        .plan_delay = 0,
        .lanes = 8,
        .source = legged::StateSource::kEstimate,
        .task = {.gait_phase0 = 0.0,
                 .gait_phase_rate = 0.0,
                 .height_goal = 0.0,
                 .heading_goal = 0.0,
                 .gait = 0},
        .noise_seed = seed,
        .start = [seed, &cfg](const legged::Truth& truth) {
          return start_of(seed, cfg, truth);
        }};
    const legged::RunResult result = legged::lockstep_run(menagerie(), run);
    const Vec9 xi = error_of({.R = result.filter.R(),
                              .v = result.filter.v(),
                              .p = result.filter.p()},
                             truth_pose(result.truth));
    const Mat9 p9 = result.filter.P.block<9, 9>(0, 0);
    const double nees = xi.dot(p9.ldlt().solve(xi));
    INFO("seed " << seed << " NEES " << nees);
    CHECK(std::isfinite(nees));
    CHECK(result.truth.x[2] > 0.24);
    sum += nees;
  }
  // Sum of 20 NEES of 9 dimensions ~ chi2(180): mean 180, sd 18.974; 95%
  // two-sided normal approximation 180 +- 1.96 x 18.974.
  INFO("NEES sum " << sum);
  CHECK(sum > 142.81);
  CHECK(sum < 217.19);
}
