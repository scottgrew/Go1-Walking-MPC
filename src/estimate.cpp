#include "estimate.hpp"

#include <cmath>
#include <cstddef>
#include <iterator>

#include <Eigen/Core>
#include <mujoco/mujoco.h>

#include "model.hpp"

namespace legged {

namespace {

// RossHartley/invariant-ekf NoiseParams.cpp defaults; tuning.
constexpr double kGyroBiasTune = 1e-5;
constexpr double kAccelBiasTune = 1e-4;
// Both contact models are measured on the trot in place, whose loads (17-143 N)
// contain the stand's (27-35 N): 3 noise seeds, 7.5 s each, over the ticks the
// filter holds a foot.
// White-equivalent density of the foot site's velocity, m/s/sqrt(Hz): along
// the ground (x, the larger axis) and vertical, where the tip springs.
constexpr double kFootSlip = 1.136e-3;
constexpr double kFootSink = 9.705e-3;
// Mean height of the contact foot sites against their mean foot force, least
// squares: z = 10.7807 mm - 41.555 um/N x F, residual sd 0.3369 mm; kept as its
// white equivalent.
constexpr GroundContact kGround{
    .height = 10.7807e-3, .compliance = -41.555e-6, .sd = 1.4774e-3};
// A foot slides while its soft tip loads: 4.3 of the 4.6 mm it moves in a
// stance come in the first 30 ms after touchdown (trot in place).
constexpr double kContactSettle = 0.030;
// From the foot centre to MuJoCo's contact point, halfway between the lowest
// point of the 23 mm sphere and the floor: (23 + h) / 2 with the centre
// h = 9.5 mm up at 31 N. Foot velocity on a 4 m walk fits 15.8 mm.
constexpr double kFootRollArm = 16.25e-3;
// Initial standard deviations, tuning: rad, m/s, m.
constexpr double kInitPhiTune = 0.01;
constexpr double kInitVTune = 0.1;
constexpr double kInitPTune = 0.01;

}  // namespace

InekfConfig inekf_config(const mjModel& m) {
  const Vec3 g = view<3>(std::data(m.opt.gravity));
  const double trunk_mass =
      mj_array(m.body_subtreemass, m.nbody)[std::size_t{kBodyTrunk}];
  return {.noise = {.gyro = kGo1Imu.gyro_density,
                    .accel = kGo1Imu.accel_density,
                    .gyro_bias = kGyroBiasTune,
                    .accel_bias = kAccelBiasTune,
                    .foot_slip = kFootSlip,
                    .foot_sink = kFootSink,
                    .encoder = kEncoderQuantum / std::sqrt(12.0)},
          .init = {.phi = kInitPhiTune,
                   .v = kInitVTune,
                   .p = kInitPTune,
                   .bg = kGo1Imu.gyro_offset,
                   .ba = kGo1Imu.accel_offset},
          .gravity = g,
          .contact_force = 0.5 * trunk_mass * g.norm() / 4.0,
          .contact_settle = kContactSettle,
          .roll_arm = kFootRollArm,
          .ground = kGround};
}

Legs leg_kinematics(const mjModel& m, mjData& scratch, const Ctrl& q) {
  // With the base at the identity, world and trunk frames are the same.
  view<kNq>(scratch.qpos) << 0, 0, 0, 1, 0, 0, 0, q;
  mj_kinematics(&m, &scratch);
  mj_comPos(&m, &scratch);
  Legs legs;
  for (std::size_t i = 0; i < kFeet; ++i) {
    const int site = kFootSites.at(i);
    Mat<3, kNv> move;
    Mat<3, kNv> spin;
    mj_jacSite(&m, &scratch, move.data(), spin.data(), site);
    const auto dof = static_cast<Eigen::Index>(kQvelJoint0 + 3 * i);
    legs.at(i) = {
        .p = row<3>(scratch.site_xpos, static_cast<std::size_t>(site)),
        .J = move.middleCols<3>(dof),
        .axes = spin.middleCols<3>(dof)};
  }
  return legs;
}

FootSpin foot_spin(const Legs& legs, const Ctrl& dq) {
  FootSpin spin;
  for (std::size_t i = 0; i < kFeet; ++i) {
    spin.at(i) = legs.at(i).axes * row<3>(dq.data(), i);
  }
  return spin;
}

}  // namespace legged
