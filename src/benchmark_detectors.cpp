#include "camera.hpp"
#include "computer_vision.hpp"
#include "feature_tracker.hpp"
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <opencv2/imgcodecs.hpp>
#include <string>
#include <vector>

const std::string TARGET_IMAGE_PATH =
    std::string(PROJECT_DIR) + "/assets/images/feature_matching/fid_id_0_small.png";
const std::string CALIBRATION_DIR_PATH =
    std::string(PROJECT_DIR) + "/assets/images/calibration";
const std::string MEASUREMENT_DIR_PATH =
    std::string(PROJECT_DIR) + "/assets/measurements/benchmarks";
const std::filesystem::path INPUT_VIDEOS =
    std::filesystem::path(PROJECT_DIR) / "assets/videos";

int main() {
  if (!write_feature_tracker_globals(MEASUREMENT_DIR_PATH)) {
    return -1;
  }

  std::shared_ptr<Camera> camera = std::make_shared<Camera>();

  std::vector<cv::Mat> calibration_images;
  if (!load_directory_images(CALIBRATION_DIR_PATH, calibration_images)) {
    return -1;
  }
  cv::Size pattern_size(10, 7);
  if (!camera->calibrate(calibration_images, pattern_size)) {
    fprintf(stderr, "Failed calibration!\n");
    return -1;
  }

  cv::Mat target_image = cv::imread(TARGET_IMAGE_PATH);
  if (target_image.empty()) {
    fprintf(stderr, "Failed to load target image: %s\n",
            TARGET_IMAGE_PATH.c_str());
    return -1;
  }

  FeatureTracker sift_feature_tracker = SIFTFeatureTracker(target_image);
  FeatureTracker orb_feature_tracker = ORBFeatureTracker(target_image);
  FeatureTracker surf_feature_tracker = SURFFeatureTracker(target_image);
  FeatureTracker akaze_feature_tracker = AKAZEFeatureTracker(target_image);
  const std::vector<FeatureTracker *> trackers = {
      &sift_feature_tracker, &orb_feature_tracker, &surf_feature_tracker,
      &akaze_feature_tracker};

  for (FeatureTracker *tracker : trackers) {
    tracker->set_camera_calibration(camera->calibration_info.intrinsic,
                                    camera->calibration_info.dist_coefs);
  }
  if (!write_feature_tracker_detectors(
          MEASUREMENT_DIR_PATH,
          {&sift_feature_tracker, &orb_feature_tracker, &surf_feature_tracker,
           &akaze_feature_tracker})) {
    return -1;
  }

  std::error_code error;
  if (!std::filesystem::is_directory(INPUT_VIDEOS, error) || error) {
    fprintf(stderr, "Video input directory does not exist: %s\n",
            INPUT_VIDEOS.string().c_str());
    return -1;
  }

  const std::vector<std::string> video_extensions = {
      ".avi", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".wmv"};
  std::vector<std::filesystem::path> video_paths;
  std::filesystem::directory_iterator iterator(INPUT_VIDEOS, error);
  const std::filesystem::directory_iterator end;
  if (error) {
    fprintf(stderr, "Failed to list video input directory: %s\n",
            error.message().c_str());
    return -1;
  }

  while (iterator != end) {
    const auto path = iterator->path();
    if (iterator->is_regular_file(error) && !error) {
      std::string extension = path.extension().string();
      std::transform(extension.begin(), extension.end(), extension.begin(),
                     [](unsigned char ch) {
                       return static_cast<char>(std::tolower(ch));
                     });
      if (std::find(video_extensions.begin(), video_extensions.end(),
                    extension) != video_extensions.end()) {
        video_paths.push_back(path);
      }
    }
    if (error) {
      fprintf(stderr, "Failed to inspect video input directory: %s\n",
              error.message().c_str());
      return -1;
    }
    iterator.increment(error);
    if (error) {
      fprintf(stderr, "Failed to list video input directory: %s\n",
              error.message().c_str());
      return -1;
    }
  }
  std::sort(video_paths.begin(), video_paths.end());
  if (video_paths.empty()) {
    fprintf(stderr, "No video files found in: %s\n",
            INPUT_VIDEOS.string().c_str());
    return -1;
  }

  bool benchmark_failed = false;
  for (const std::filesystem::path &video_path : video_paths) {
    CapturePipeline capture_pipeline;
    if (!capture_pipeline.setup(video_path.string())) {
      fprintf(stderr, "Failed to open video: %s\n", video_path.string().c_str());
      benchmark_failed = true;
      continue;
    }

    std::ofstream runtime_csv;
    const std::string csv_filename =
        "feature_tracker_runtime_" + video_path.stem().string() + ".csv";
    if (!open_feature_tracker_runtime(runtime_csv, MEASUREMENT_DIR_PATH,
                                      csv_filename)) {
      benchmark_failed = true;
      continue;
    }

    uint frame = 0;
    bool video_write_failed = false;
    while (capture_pipeline.update_frame()) {
      for (FeatureTracker *tracker : trackers) {
        tracker->set_input_image(capture_pipeline.frame);
        tracker->visualy_track(true);
        write_feature_tracker_runtime(runtime_csv, frame, *tracker);
        if (!runtime_csv.good()) {
          fprintf(stderr, "Failed writing runtime metrics to %s\n",
                  csv_filename.c_str());
          benchmark_failed = true;
          video_write_failed = true;
          break;
        }
      }
      if (video_write_failed) {
        break;
      }
      ++frame;
    }

    if (frame == 0 && !video_write_failed) {
      fprintf(stderr, "No frames read from video: %s\n",
              video_path.string().c_str());
      benchmark_failed = true;
    } else if (frame > 0) {
      printf("Benchmarked %s: %u frames, %zu detectors\n",
             video_path.filename().string().c_str(), frame, trackers.size());
    }
  }

  return benchmark_failed ? -1 : 0;
}
