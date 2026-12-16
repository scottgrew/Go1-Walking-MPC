#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <numbers>

#include "model.hpp"
#include "mujoco_fwd.hpp"

namespace legged {

enum class Norm : std::uint8_t { kQuadratic, kL2, kSmoothAbs };

struct Term {
  Norm norm;
  std::size_t dim;
  double weight;
  double param;
};

// task_flat.xml. The gait sets the Upright, Height and Balance weights.
inline constexpr std::array<Term, 9> kTerms = {{
    {.norm = Norm::kSmoothAbs, .dim = 3, .weight = 0.1, .param = 0.05},
    {.norm = Norm::kSmoothAbs, .dim = 1, .weight = 1.0, .param = 0.04},
    {.norm = Norm::kL2, .dim = 3, .weight = 0.2, .param = 0.1},
    {.norm = Norm::kSmoothAbs, .dim = 4, .weight = 2.0, .param = 0.03},
    {.norm = Norm::kL2, .dim = 2, .weight = 0.2, .param = 0.1},
    {.norm = Norm::kQuadratic, .dim = 12, .weight = 0.08, .param = 0.0},
    {.norm = Norm::kQuadratic, .dim = 12, .weight = 0.02, .param = 0.0},
    {.norm = Norm::kQuadratic, .dim = 2, .weight = 0.0, .param = 0.0},
    {.norm = Norm::kQuadratic, .dim = 3, .weight = 0.0, .param = 0.0},
}};

inline constexpr std::size_t kNr = 42;
using Residual = Mat<kNr>;
using ResidualHessian = Mat<kNr, kNr>;

inline constexpr int kSiteHead = 0;
// The gait's foot order, and each foot's geom in the planning model.
struct GaitFoot {
  const char* name;
  int geom;
};
inline constexpr std::array<GaitFoot, 4> kGaitFeet = {
    {{"FL", 24}, {"RL", 42}, {"FR", 16}, {"RR", 33}}};
// Sensordata of the planning model: the residual, then the trunk subtree's.
inline constexpr std::size_t kAdrResidual = 0;
inline constexpr std::size_t kAdrSubtreeCom = kNr;
inline constexpr std::size_t kAdrSubtreeLinvel = kNr + 3;
inline constexpr std::size_t kAdrSubtreeAngmom = kNr + 6;
inline constexpr std::size_t kNsensordataPlan = kNr + 9;

struct TaskParams {
  double gait_phase0;
  double gait_phase_rate;
  double height_goal;
  double heading_goal;
  int gait;
  std::array<double, 3> goal{};  // head target, world
};

// MJPC's trot: cadence 2 Hz, height goal 0.27 m. The head follows the goal, so
// this also walks.
inline constexpr TaskParams kTrotInPlace{
    .gait_phase0 = 0.0,
    .gait_phase_rate = 4.0 * std::numbers::pi,
    .height_goal = 0.27,
    .heading_goal = 0.0,
    .gait = 2};

// All but the goal, which is a mocap body.
inline constexpr std::size_t kNuser = 5;

void task_residuals(const mjModel* m, mjData* d, int stage);
void task_write(const TaskParams& p, mjData const& d);
// kTerms with the gait's weights, as MJPC sets them on selecting a gait.
std::array<Term, kTerms.size()> gait_terms(int gait);
double cost_value(const Residual& r, int gait);
void cost_derivs(const Residual& r, int gait, Residual& g, ResidualHessian& H);

}  // namespace legged