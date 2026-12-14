# Visual Computing - Assignment 1/2/3

A collection of OpenGL and OpenCV applications developed for the Visual Computing course. These applications demonstrate camera calibration, feature tracking, pose estimation, and real-time computer vision processing with 3D rendering.

## Applications

### `calibration`

Performs camera calibration using a set of chessboard calibration images. This application:
- Loads calibration images from `assets/images/calibration/`
- Detects chessboard patterns and camera poses
- Displays each calibration scenario sequentially
- Outputs calibration parameters for use in other applications

**Keybindings:**
| Key | Action |
| --- | --- |
| `C` | Start camera calibration process |
| `Enter` (console) | Advance to the next calibration scenario |
| `Esc` | Exit application |

### `feature_tracking`

Tracks a target image in real-time webcam feed using multiple feature detection algorithms and estimates its 3D pose for augmented reality rendering. This application demonstrates:
- Multiple feature detection and matching algorithms (SIFT, ORB, SURF, AKAZE)
- Real-time pose estimation from matched features
- 3D model rendering at estimated pose (pistol model overlay)
- Two visualization modes: feature matching and pose visualization
- Dynamic camera view based on detected target pose

**Features:**
- Automatically loads calibration data from `assets/images/calibration/`
- Uses target image from `assets/images/feature_matching/fid_id_0.png`
- Renders 3D pistol model at the estimated pose in real-time
- Switchable between multiple feature detection algorithms
- Side-by-side visualization of matching results and pose estimation

**Keybindings:**
| Key | Action |
| --- | --- |
| `M` | Switch to feature-matching view |
| `N` | Switch to pose-estimation/3D rendering view |
| `0` | Use SIFT feature detector |
| `1` | Use ORB feature detector |
| `2` | Use SURF feature detector |
| `3` | Use AKAZE feature detector |
| `Esc` | Exit application |

### `triangle_render`

A simple assignment demonstrating real-time webcam feed processing with image filters and camera controls. This application:
- Displays live webcam feed with optional image filters
- Implements camera movement in 3D space
- Applies various computer vision filters to the video stream
- Demonstrates shader-based image processing

**Keybindings:**
| Key | Action |
| --- | --- |
| `W` | Move camera forward |
| `S` | Move camera backward |
| `A` | Move camera left |
| `D` | Move camera right |
| `0` | Disable image filter (original) |
| `1` | Apply grayscale filter |
| `2` | Apply blur filter |
| `3` | Apply Sobel edge detection |
| `4` | Apply sharpen filter |
| `Esc` | Exit application |

## Dependencies

This project uses CMake to discover and link system-installed OpenCV, GLFW, GLM, and OpenGL libraries. GLAD (OpenGL loader) is automatically downloaded and built by CMake.

**System Requirements:**
- CMake 3.16 or newer
- C++20-compatible compiler (GCC 10+, Clang 11+, or MSVC 2019+)
- OpenGL 3.3 compatible graphics driver
- Webcam or video device (for runtime execution)

### Linux (Debian/Ubuntu)

```bash
sudo apt update
sudo apt install build-essential cmake git libglfw3-dev libglm-dev libopencv-dev
```

### Arch Linux

```bash
sudo pacman -S --needed base-devel cmake git glfw-x11 glm opencv
```

### macOS

```bash
brew install cmake glfw3 glm opencv
```

**Build Dependencies:**
- **OpenCV**: Computer vision library (calibration, feature detection, pose estimation)
- **GLFW3**: Window management and input handling
- **GLM**: Mathematics library for graphics transformations
- **GLAD**: OpenGL extension loader (auto-downloaded via CMake FetchContent)
- **OpenGL**: Graphics API (3.3+)

## Build Instructions

### Setup

Clone the repository and navigate to the project root:

```bash
git clone https://github.com/JVerva/visual_computing_assignment_1.git
cd visual_computing_assignment_1
```

### Configure and Build

Configure the project with CMake (requires internet access on first run to download GLAD):

```bash
cmake -S . -B build
cmake --build build --parallel
```

### Build Artifacts

The compiled executables are created in the `build/` directory:

```
build/calibration        # Camera calibration utility
build/feature_tracking   # Real-time feature tracking with pose estimation
build/triangle_render    # Webcam filter and camera control demo
build/engine            # Main 3D engine application
```

## Project Structure

**Assets Directory** (`assets/`)
- `images/calibration/`: Chessboard images used for camera calibration
- `images/feature_matching/`: Target image for feature tracking demonstrations
- `images/debug/`: Debug visualizations and intermediate results
- `videos/`: Sample video sequences for testing
- `models/`: 3D models in OBJ format
  - `motion-tracker-alien-isolation/`: 3D model files
  - `pistol/`: 3D pistol model

**Source Code** (`src/`)
- `calibration.cpp`: Camera calibration application
- `feature_tracking.cpp`: Feature detection and pose estimation
- `triangle_render.cpp`: Webcam filter and camera control demo
- `main.cpp`: Engine application entry point
- Shader files in `frag/` and `vert/` directories

**Headers** (`include/`)
- Core libraries: `camera.hpp`, `renderer.hpp`, `shader.hpp`
- Computer vision: `computer_vision.hpp`, `feature_tracker.hpp`
- Utilities: `utils.hpp`, `window.hpp`, `texture_manager.hpp`
- Asset loading: `OBJ_Loader.h`
