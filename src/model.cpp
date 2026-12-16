#include "model.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <iterator>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>

#include <mujoco/mujoco.h>

#include "task.hpp"

namespace legged {

static_assert(std::accumulate(kTerms.begin(), kTerms.end(), std::size_t{0},
                              [](std::size_t n, const Term& term) {
                                return n + term.dim;
                              }) == kNr);

namespace {

constexpr std::array<const char*, kFootSites.size()> kFeetNames = {"FR", "FL",
                                                                   "RR", "RL"};

struct SpecFree {
  void operator()(mjSpec* spec) const { mj_deleteSpec(spec); }
};
using SpecPtr = std::unique_ptr<mjSpec, SpecFree>;

template <class Got, class Want>
void expect(const std::string& name, Got got, Want want) {
  if (!(std::abs(static_cast<double>(got) - static_cast<double>(want)) <=
        1e-12)) {
    throw std::runtime_error(name + " expected " + std::to_string(want) +
                             ", got " + std::to_string(got));
  }
}

void expect_id(const mjModel& m, mjtObj type, const char* name, int want) {
  expect(name, mj_name2id(&m, type, name), want);
}

// Calls f on every element of a type; f may delete its element.
template <class F>
void each_element(mjSpec& spec, mjtObj type, F f) {
  for (mjsElement* el = mjs_firstElement(&spec, type); el != nullptr;) {
    mjsElement* next = mjs_nextElement(&spec, el);
    f(el);
    el = next;
  }
}

// The Go1 scene with the settings the plant and the planner share.
SpecPtr parse_scene(const std::filesystem::path& menagerie, double timestep) {
  std::array<char, 1000> err{};
  SpecPtr spec(mj_parseXML((menagerie / "unitree_go1" / "scene.xml").c_str(),
                           nullptr, err.data(), mj_count(err.size())));
  if (!spec) {
    throw std::runtime_error(std::string("mj_parseXML: ") + err.data());
  }
  spec->option.timestep = timestep;
  spec->option.impratio = kImpratio;
  spec->option.disableflags |= static_cast<int>(mjDSBL_AUTORESET);
  // Drawing flags for collision boxes: 412 KB cleared in every step.
  spec->visual.global.bvactive = 0;
  for (const char* foot : kFeetNames) {
    mjs_asGeom(mjs_findElement(spec.get(), mjOBJ_GEOM, foot))->friction[0] =
        kFootFriction;
  }
  return spec;
}

mjsSensor* add_sensor(mjSpec& spec, mjtSensor type, mjtObj objtype,
                      const char* objname) {
  mjsSensor* sensor = mjs_addSensor(&spec);
  sensor->type = type;
  sensor->objtype = objtype;
  mjs_setString(sensor->objname, objname);
  return sensor;
}

ModelPtr compile(mjSpec& spec, std::size_t sensordata) {
  ModelPtr m(mj_compile(&spec, nullptr));
  if (!m) {
    throw std::runtime_error(std::string("mj_compile: ") + mjs_getError(&spec));
  }
  expect("nq", m->nq, kNq);
  expect("nv", m->nv, kNv);
  expect("nu", m->nu, kNu);
  expect("na", m->na, kNa);
  expect("nsensordata", m->nsensordata, sensordata);
  expect_id(*m, mjOBJ_BODY, "trunk", kBodyTrunk);
  expect_id(*m, mjOBJ_KEY, "home", kKeyHome);
  return m;
}

// Torque motors with the position servos' force limits.
void motor_from_servo(mjsElement* el) {
  mjsActuator* act = mjs_asActuator(el);
  mjs_setToMotor(act);
  act->ctrllimited = mjLIMITED_TRUE;
  std::ranges::copy(act->forcerange, std::begin(act->ctrlrange));
  act->forcelimited = mjLIMITED_FALSE;
}

void add_payload(mjSpec& spec, const PlantConfig& cfg) {
  mjsBody* payload = mjs_addBody(mjs_findBody(&spec, "trunk"), nullptr);
  mjs_setName(payload->element, "payload");
  std::ranges::copy(cfg.payload_offset, std::begin(payload->pos));
  mjsGeom* geom = mjs_addGeom(payload, nullptr);
  geom->type = mjGEOM_SPHERE;
  geom->size[0] = kPayloadRadius;
  geom->density = 0.0;
  geom->mass = cfg.payload_kg;
  geom->contype = 0;
  geom->conaffinity = 0;
}

}  // namespace

void MjFree::operator()(mjModel* m) const {
  mj_deleteModel(m);
}

void MjFree::operator()(mjData* d) const {
  mj_deleteData(d);
}

DataPtr data_make(const mjModel& m) {
  DataPtr data(mj_makeData(&m));
  if (!data) {
    throw std::runtime_error("mj_makeData failed");
  }
  return data;
}

std::span<const double, kNq> home_qpos(const mjModel& m) {
  static_assert(kKeyHome == 0);
  return std::span<const double, kNq>(m.key_qpos, kNq);
}

std::span<const double, kNu> home_ctrl(const mjModel& m) {
  return std::span<const double, kNu>(m.key_ctrl, kNu);
}

State read_state(const mjData& d) {
  State x;
  x << view<kNq>(d.qpos), view<kNv>(d.qvel);
  return x;
}

ModelPtr load_planning_model(const std::filesystem::path& menagerie_dir) {
  const SpecPtr spec = parse_scene(menagerie_dir, kPlanDt);
  spec->nuserdata = mj_count(kNuser);
  // Meshes are only drawn, but every step moves them.
  each_element(*spec, mjOBJ_GEOM, [&spec](mjsElement* el) {
    if (mjs_asGeom(el)->type == mjGEOM_MESH) {
      mjs_delete(spec.get(), el);
    }
  });
  mjsBody* goal = mjs_addBody(mjs_findBody(spec.get(), "world"), nullptr);
  mjs_setName(goal->element, "goal");
  goal->mocap = 1;

  mjsSensor* residual = mjs_addSensor(spec.get());
  residual->type = mjSENS_USER;
  residual->needstage = mjSTAGE_ACC;
  residual->dim = mj_count(kNr);
  for (const mjtSensor type :
       {mjSENS_SUBTREECOM, mjSENS_SUBTREELINVEL, mjSENS_SUBTREEANGMOM}) {
    add_sensor(*spec, type, mjOBJ_BODY, "trunk");
  }
  ModelPtr m = compile(*spec, kNsensordataPlan);
  expect_id(*m, mjOBJ_SITE, "head", kSiteHead);
  for (std::size_t i = 0; i < kFeetNames.size(); ++i) {
    expect_id(*m, mjOBJ_SITE, kFeetNames.at(i), kFootSites.at(i));
    expect_id(*m, mjOBJ_GEOM, kGaitFeet.at(i).name, kGaitFeet.at(i).geom);
  }
  return m;
}

ModelPtr load_plant_model(const std::filesystem::path& menagerie_dir,
                          const PlantConfig& cfg) {
  if (!(cfg.payload_kg >= 0.0) || !std::isfinite(cfg.payload_kg) ||
      !view<3>(cfg.payload_offset.data()).allFinite()) {
    throw std::invalid_argument("payload must be finite and not negative");
  }
  const SpecPtr spec = parse_scene(menagerie_dir, kPlantDt);
  each_element(*spec, mjOBJ_ACTUATOR, motor_from_servo);
  for (const mjtSensor type :
       {mjSENS_GYRO, mjSENS_ACCELEROMETER, mjSENS_FRAMEQUAT}) {
    add_sensor(*spec, type, mjOBJ_SITE, "imu");
  }
  for (const mjtSensor type : {mjSENS_JOINTPOS, mjSENS_JOINTVEL}) {
    each_element(*spec, mjOBJ_ACTUATOR, [&](mjsElement* el) {
      add_sensor(*spec, type, mjOBJ_JOINT,
                 mjs_getString(mjs_asActuator(el)->target));
    });
  }
  each_element(*spec, mjOBJ_ACTUATOR, [&](mjsElement* el) {
    add_sensor(*spec, mjSENS_ACTUATORFRC, mjOBJ_ACTUATOR,
               mjs_getString(mjs_getName(el)));
  });
  for (const char* foot : kFeetNames) {
    add_sensor(*spec, mjSENS_TOUCH, mjOBJ_SITE, foot);
  }
  if (cfg.payload_kg > 0.0) {
    add_payload(*spec, cfg);
  }
  ModelPtr m = compile(*spec, kNsensordataPlant);
  for (std::size_t i = 0; i < kNu; ++i) {
    const auto joint =
        static_cast<std::size_t>(mj_array(m->actuator_trnid, 2 * m->nu)[2 * i]);
    const auto range = mj_array(m->actuator_ctrlrange, 2 * m->nu);
    expect("qpos address", mj_array(m->jnt_qposadr, m->njnt)[joint],
           kQposJoint0 + i);
    expect("lower torque limit", range[2 * i], -kTorqueLimit.at(i % 3));
    expect("upper torque limit", range[2 * i + 1], kTorqueLimit.at(i % 3));
  }
  return m;
}

}  // namespace legged
