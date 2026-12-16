#pragma once

#include <atomic>
#include <barrier>
#include <cstddef>
#include <functional>
#include <memory>
#include <thread>
#include <vector>

namespace legged {

// Worker threads that share out numbered tasks. The caller is lane 0.
class Lanes {
 public:
  using Job = std::function<void(std::size_t task, std::size_t lane)>;

  explicit Lanes(int n);
  Lanes(const Lanes&) = delete;
  Lanes& operator=(const Lanes&) = delete;
  Lanes(Lanes&&) = delete;
  Lanes& operator=(Lanes&&) = delete;
  ~Lanes();

  // Returns once every task has run. Allocates nothing.
  void run(int tasks, const Job& job);

 private:
  void drain(int lane);

  std::barrier<> gate_;  // passed at the start and the end of each run
  Job job_;              // empty: the workers leave
  int tasks_ = 0;
  std::atomic<int> next_{0};
  std::vector<std::jthread> workers_;
};

// Throws std::invalid_argument unless 1 <= n <= kLanes.
std::unique_ptr<Lanes> lanes_make(int n);

}  // namespace legged
