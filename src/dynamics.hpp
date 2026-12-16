#pragma once

#include "model.hpp"
#include "mujoco_fwd.hpp"
#include "task.hpp"

namespace legged {

// Derivative of one knot, (next state, residual) by (state, control).
using KnotJacobian = Mat<kNx + kNr, kNx + kNu>;

// Forward dynamics at d's state, control and time: MuJoCo's equations and
// contact problem, solved from d.qacc_warmstart. Also writes the task residual
// to d.sensordata.
void forward(const mjModel& m, mjData& d);

// Forward differences of one step from d's state and control; at the terminal
// knot only the residual by the state. Centred differences fail once a foot is
// in contact.
void linearize(const mjModel& m, mjData& d, bool terminal, KnotJacobian& out);

}  // namespace legged
