## General

- Reread this file at the start of each session and whenever the user asks. Flag anything that has been missed.
- All programs should be cross-platform for Windows (usually Git Bash), MacOS, and Linux.

## Project Layout

- Root directory: CMakeLists.txt and project documentation only (`interfaces.txt`, `Notes.txt`, `TRAINING.txt`, `Specs.txt`).
- `cpp_engine/`: C++ game engine, feature extractor, and pybind11 bindings (Disservin chess-library).
  - `cpp_engine/include/engine/`: public C++ headers.
  - `cpp_engine/src/`: implementation files.
  - `cpp_engine/tests/`: standalone C++ test programs.
- `python/`: all Python code.
  - `python/core/`: shared utilities — `utils.py` (device, paths), `config_tui.py` (Textual TUI).
  - `python/engine/`: Python wrapper package for the compiled `chess_engine` module.
  - `python/training/`: model definition, training loop, replay buffer, ONNX export.
  - `python/selfplay/`: self-play workers and rollout logic.
  - `python/ui/`: game viewer and training dashboard.
  - `python/players/`: player ABC + concrete agents (`RandomPlayer`, `AlphaBetaPlayer`, `StockfishPlayer`).
- `python/scripts/`: user-runnable programs (`run_training.py`, `run_selfplay.py`, `benchmark_engine.py`, `run_match.py`).
- `models/checkpoints/`: PyTorch model checkpoints.
- `models/exported/`: ONNX models.
- `models/trt_engines/`: TensorRT engines (Windows/NVIDIA only).
- `deployment/`: platform-specific inference code (ONNX Runtime, TensorRT, CoreML).
- `cmake/`: shared CMake find-modules.
- `logs/`: all training logs (CSV with timestamp and metrics).
- `config/`: TUI config JSON files (one per script, auto-created).
- Duplicate code across modules should be abstracted into its own module (e.g., `python/core/`).
- The project runs in a conda environment named AI.

## Documentation and Interfaces

- `interfaces.txt`: standard function/class signatures for anything imported across modules. Keeps implementations in sync and makes updates easy.
- `Notes.txt`: running log of modifications, bug fixes, and experiments.
- `TRAINING.txt`: always reflects the current TUI options for each training program.

## Configuration TUI

- All programs must have a configuration TUI. Uses Textual (`python/core/config_tui.py`). Navigation: arrow keys to move, Enter to edit a value, r to run, q to quit.
- Config is saved between runs as JSON and reloaded as defaults next time.
- Config files live in `config/`.
- File path fields (type `opt_path`) must be validated before the run starts: any non-empty path that does not exist on disk should display an inline error and keep the TUI open for correction.
- Device field accepts `cpu` or `gpu` (blank = auto). `gpu` maps to MPS on Apple Silicon or CUDA on Windows/Linux. Legacy values `mps`, `cuda`, `auto` are still accepted.

## Training Programs

- All training programs maintain a CSV log in `logs/` with a timestamp and all metrics needed to track learning progress.
- Training HUDs must display elapsed wall-clock time for each iteration/cycle/epoch.
- Use parallel processes where possible to speed up data collection.
- Never leave zombie processes running.
- Two networks: **midgame** (≥9 total pieces) and **endgame** (<9 total pieces).
- Endgame network trains first (Stockfish imitation), then is frozen while midgame trains.
- Both eventually switch to self-play.

## Auxiliary Programs

- Move-by-move game trace.
- Visual step-through of a trace.
- Learning curve plotter.

## Build

- Always build inside the conda `AI` environment so pybind11 links against the correct Python 3.11:
  ```
  conda run -n AI cmake -B build -DPYTHON_EXECUTABLE=$(conda run -n AI python -c "import sys;print(sys.executable)")
  conda run -n AI cmake --build build
  ```
- On first configure, also run: `ln -sf build/compile_commands.json compile_commands.json`
- Fetches Disservin chess-library and pybind11 v2.12.0 via FetchContent; compiles `chess_engine.cpython-311-darwin.so` into `python/engine/`.
- Requires CMake ≥ 3.18 and a C++20 compiler.

## Version Control

- Commit at meaningful milestones so any change can be rolled back.
- Keep Notes.txt current: every non-trivial change, bug fix, or experiment gets an entry before committing.

## Code Quality

- All programs must pass a smoke test.
