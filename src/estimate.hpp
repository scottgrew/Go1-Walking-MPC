#pragma once

// Contact-aided right-invariant EKF: Hartley, Ghaffari, Eustice and Grizzle,
// "Contact-aided invariant extended Kalman filtering for robot state
// estimation", IJRR 39(4) 2020, arXiv 1904.09251. "Hartley (n)" is equation n.

#include <array>
#include <cstddef>
#include <optional>

#include <Eigen/Core>

#include "model.hpp"
#include "msg.hpp"
#include "mujoco_fwd.hpp"

namespace legged {

inline constexpr std::size_t kFeet = 4;
// Error order [phi, v, p, d_FR, d_FL, d_RR, d_RL, b_g, b_a].
inline constexpr std::size_t kInekfDim = 27;
inline constexpr std::size_t kPhi = 0;
inline constexpr std::size_t kV = 3;
inline constexpr std::size_t kP = 6;
inline constexpr std::size_t kD = 9;
inline constexpr std::size_t kBg = 21;
inline constexpr std::size_t kBa = 24;

using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;

// X in SE_{2+4}(3), its columns R, v, p and the four foot positions, all in
// world; the biases sit outside the group (Hartley, the "imperfect" InEKF).
// A foot out of contact has its column of X and its part of P at zero.
struct InekfState {
  Eigen::Matrix<double, 3, 5 + kFeet> X;
  Vec3 bg;
  Vec3 ba;
  Mat<kInekfDim, kInekfDim> P;
  std::array<bool, kFeet> contact{};
  Mat<kFeet> loaded_for;  // seconds since each foot was last seen unloaded

  Mat3 R() const { return X.leftCols<3>(); }
  Vec3 v() const { return X.col(3); }
  Vec3 p() const { return X.col(4); }
};

// Continuous-time noise densities (per sqrt(Hz)) except encoder, the standard
// deviation of one joint-angle reading in rad.
struct InekfNoise {
  double gyro;        // rad/s/sqrt(Hz)
  double accel;       // m/s^2/sqrt(Hz)
  double gyro_bias;   // rad/s^2/sqrt(Hz), bias random walk
  double accel_bias;  // m/s^3/sqrt(Hz), bias random walk
  double foot_slip;   // m/s/sqrt(Hz), contact point random walk, x and y
  double foot_sink;   // m/s/sqrt(Hz), the same, z
  double encoder;     // rad
};

// Initial standard deviations of the error state.
struct InekfInit {
  double phi;  // rad
  double v;    // m/s
  double p;    // m
  double bg;   // rad/s
  double ba;   // m/s^2
};

// The mean world z of the foot sites in contact is height + compliance x their
// mean foot force, on flat ground at z = 0. height in m, compliance in m/N
// (the change of the mean contact height per newton of mean foot force), sd,
// the standard deviation of that height, in m.
struct GroundContact {
  double height;
  double compliance;
  double sd;
};

struct InekfConfig {
  InekfNoise noise{};
  InekfInit init{};
  Vec3 gravity;            // m/s^2, world
  double contact_force{};  // N; a foot is loaded above it
  // s; a foot joins the filter once it has been loaded this long.
  double contact_settle{};
  // m; a held foot's centre rolls at w x (arm up), w the foot's angular
  // velocity. 0 holds it fixed.
  double roll_arm{};
  // Empty means no ground measurement (filter tests in a frame not tied to
  // the floor).
  std::optional<GroundContact> ground;
};

// A foot seen from the trunk, in the trunk frame.
struct Leg {
  Vec3 p;
  Mat3 J;     // dp / dq of the leg's own joint angles
  Mat3 axes;  // its joint axes: axes dq is the foot's angular velocity
};
using Legs = std::array<Leg, kFeet>;

// Filter settings from the sensor figures in model.hpp, the model's gravity
// and trunk mass, and the stated tuning values.
InekfConfig inekf_config(const mjModel& m);

// On the planning model; scratch is an mjData of that model.
Legs leg_kinematics(const mjModel& m, mjData& scratch, const Ctrl& q);

// Starts at the base of x0. Feet loaded at the first correction join at once:
// the robot starts at rest. False, and s untouched, on a quaternion that is not
// finite or has norm below 1e-12.
bool inekf_init(InekfState& s, const State& x0, const InekfConfig& cfg);

// Each foot's angular velocity relative to the trunk, in the trunk frame,
// rad/s.
using FootSpin = std::array<Vec3, kFeet>;
FootSpin foot_spin(const Legs& legs, const Ctrl& dq);

// One zero-order-hold step of dt seconds on the IMU sample and foot spin taken
// at the start of the step. Held feet roll by cfg.roll_arm. False, and s
// untouched, on a bad dt or sample.
bool inekf_propagate(InekfState& s, const Imu& imu, double dt,
                     const InekfConfig& cfg, const FootSpin& spin = {});

// Contact edges and, per foot in contact, FR, FL, RR, RL, one 3x3 update and,
// if cfg.ground is set, one scalar ground-height update. False iff some update
// was skipped; the others are applied.
bool inekf_correct(InekfState& s, const LowState& low, const Legs& legs,
                   const InekfConfig& cfg);

// The filter's base with the sample's motor angles and rates.
State inekf_output(const InekfState& s, const LowState& low);

}  // namespace legged
