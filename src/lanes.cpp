#include "lanes.hpp"

#include <cstddef>
#include <functional>
#include <memory>
#include <stdexcept>
#include <utility>

#include "model.hpp"

namespace legged {

Lanes::Lanes(int n) : gate_(n) {
  for (int lane = 1; lane < n; ++lane) {
    workers_.emplace_back([this, lane] {
      for (gate_.arrive_and_wait(); job_; gate_.arrive_and_wait()) {
        drain(lane);
        gate_.arrive_and_wait();
      }
    });
  }
}

Lanes::~Lanes() {
  job_ = nullptr;
  gate_.arrive_and_wait();
}

void Lanes::drain(int lane) {
  for (int task = next_++; task < tasks_; task = next_++) {
    job_(static_cast<std::size_t>(task), static_cast<std::size_t>(lane));
  }
}

void Lanes::run(int tasks, const Job& job) {
  job_ = std::cref(job);
  tasks_ = tasks;
  next_ = 0;
  gate_.arrive_and_wait();
  drain(0);
  gate_.arrive_and_wait();
}

std::unique_ptr<Lanes> lanes_make(int n) {
  if (n < 1 || std::cmp_greater(n, kLanes)) {
    throw std::invalid_argument("lanes_make: n must be in [1, kLanes]");
  }
  return std::make_unique<Lanes>(n);
}

}  // namespace legged
