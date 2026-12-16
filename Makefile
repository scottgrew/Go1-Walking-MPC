# Matches binaryDir in CMakePresets.json.
BUILD ?= build/release
MENAGERIE := third_party/mujoco_menagerie
MENAGERIE_COMMIT := 370c43965323c0944b433b202aac5058b5f907a9

RECORDING ?= data/walk.npy

.PHONY: help setup build test view clean

help:
	@echo "make setup  fetch the robot model and libraries, configure the build"
	@echo "make build  compile the controller, the estimator and the tests"
	@echo "make test   build, then run the tests"
	@echo "make view   record a 4 m realtime walk and open it in Rerun"
	@echo "make clean  remove compiled objects, keep fetched libraries"

$(MENAGERIE)/unitree_go1:
	git clone --quiet --filter=blob:none --no-checkout \
	  https://github.com/google-deepmind/mujoco_menagerie.git $(MENAGERIE)
	git -C $(MENAGERIE) sparse-checkout set unitree_go1
	git -C $(MENAGERIE) checkout --quiet $(MENAGERIE_COMMIT)

setup: $(MENAGERIE)/unitree_go1
	cmake --preset release -B $(BUILD)

$(BUILD)/CMakeCache.txt:
	$(MAKE) setup

build: $(BUILD)/CMakeCache.txt
	cmake --build $(BUILD)

# One at a time: the solver tests use every core themselves.
test: build
	ctest --test-dir $(BUILD) --output-on-failure

viz/.venv:
	cd viz && uv sync

view: build viz/.venv
	$(BUILD)/legged --task walk --goal-x 4 --realtime --steps 12000 --lanes 6 \
	  --noise-seed 1 --record $(RECORDING)
	viz/.venv/bin/python viz/view.py $(RECORDING)

clean:
	cmake --build $(BUILD) --target clean
