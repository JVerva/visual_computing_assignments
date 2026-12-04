#pragma once

#include "computer_vision.hpp"
#include "utils.hpp"
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <opencv2/core.hpp>
#include <opencv2/core/base.hpp>
#include <opencv2/core/cvstd_wrapper.hpp>
#include <opencv2/core/mat.hpp>
#include <opencv2/core/operations.hpp>
#include <opencv2/core/types.hpp>
#include <opencv2/features.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/geometry/3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/xfeatures2d.hpp>
#include <opencv2/xfeatures2d/nonfree.hpp>
#include <string>
#include <tuple>
#include <vector>

// match params
// how many matches we take and evaluate, needs to be 2 for D.Lowie testing
static const unsigned int K = 2;
static const unsigned int MIN_MATCHES = 8;
static const float MATCH_RATIO = 0.8;
// pose estimation params
static const unsigned int MIN_INLIERS = 12;
// homography RANSAC params
static const unsigned int H_REPROJ_THRESH = 5;
static const unsigned int H_MAX_ITERATIONS = 100;
static const float H_CONFIDENCE = 0.995;
// pnp RANSAC params
static const unsigned int PNP_REPROJ_THRESH = 8;
static const unsigned int PNP_MAX_ITERATIONS = 100;
static const float PNP_CONFIDENCE = 0.99;

static const cv::Scalar DEBUG_COLOR = cv::Scalar(0, 255, 0);
static const unsigned int DEBUG_THCKNESS = 5;

class FeatureTracker {
protected:
  cv::Mat target_image;
  cv::Mat input_image;
  cv::Mat match_image;

  cv::Ptr<cv::Feature2D> detector;
  cv::Ptr<cv::BFMatcher> matcher;
  std::vector<std::vector<cv::DMatch>> matches;
  std::vector<cv::DMatch> good_matches;

  std::vector<cv::KeyPoint> target_key_points, input_key_points;
  std::vector<cv::Point2f> target_good_points, input_good_points;
  std::vector<cv::Point2f> target_inlier_points, input_inlier_points;
  cv::Mat target_descriptors, input_descriptors;

  cv::Mat homography;
  std::vector<cv::Point2f> edges;
  std::vector<cv::Point2f> projected_edges;

  cv::Size2f target_physical_size;

  std::vector<cv::Point3f> object_points;
  cv::Mat rvec;
  cv::Mat tvec;
  std::vector<int> pose_inliers;

  cv::Mat intrinsic;
  std::vector<double> distortion_coeffs;

  bool find_good_matches() {
    if (input_image.empty() or target_image.empty()) {
      return false;
    }

    auto detection_start = std::chrono::steady_clock::now();
    detector->detectAndCompute(input_image, cv::noArray(), input_key_points,
                               input_descriptors);

    auto matching_start = std::chrono::steady_clock::now();
    matcher->knnMatch(target_descriptors, input_descriptors, matches, K);
    // find good matches via D.Lowie
    for (auto match : matches) {
      if (match.size() != K) {
        fprintf(stderr, "Match has incorrect size: %lu (should be 2)\n",
                match.size());
        continue;
      }
      if (match[0].distance < MATCH_RATIO * match[1].distance) {
        good_matches.push_back(match[0]);
        target_good_points.push_back(target_key_points[match[0].queryIdx].pt);
        input_good_points.push_back(input_key_points[match[0].trainIdx].pt);
      }
    }

    return true;
  }

  void clear_feature_data() {
    good_matches.clear();
    matches.clear();
    target_good_points.clear();
    input_good_points.clear();
    input_inlier_points.clear();
    target_inlier_points.clear();
    object_points.clear();
    pose_inliers.clear();
    homography.release();
    rvec.release();
    tvec.release();
  }

  bool find_homography() {
    auto start = std::chrono::steady_clock::now();
    bool ret = good_matches.size() > MIN_MATCHES;
    cv::Mat inlier_mask;
    if (ret) {
      homography = cv::findHomography(target_good_points, input_good_points,
                                      cv::RANSAC, H_REPROJ_THRESH, inlier_mask,
                                      H_MAX_ITERATIONS, H_CONFIDENCE);
      for (size_t k = 0; k < inlier_mask.rows; ++k) {
        if (!inlier_mask.at<uchar>(k, 0))
          continue;
        input_inlier_points.push_back(input_good_points[k]);
        target_inlier_points.push_back(target_good_points[k]);
      }
      if (target_inlier_points.empty()) {
        homography.release();
      }
    } else {
      homography.release();
    }
    return ret;
  }

  bool draw_feature_bounding_box() {
    if (input_image.empty() or target_image.empty()) {
      return false;
    }

    cv::drawMatches(target_image, target_key_points, input_image,
                    input_key_points, good_matches, match_image);
    if (!homography.empty()) {
      project(edges, projected_edges);
      std::vector<cv::Point2i> pixel_edges;
      std::vector<cv::Point2i> pixel_points;
      for (int i = 0; i < edges.size(); i++) {
        cv::Point2i pixel_point;
        pixel_edges.push_back(cv::Point2i(edges[i]));
        pixel_point.x = int(projected_edges[i].x + target_image.size().width);
        pixel_point.y = int(projected_edges[i].y);
        pixel_points.push_back(pixel_point);
      }
      cv::polylines(match_image, pixel_points, true, DEBUG_COLOR,
                    DEBUG_THCKNESS);
      cv::polylines(match_image, pixel_edges, true, DEBUG_COLOR,
                    DEBUG_THCKNESS);
    }
    return true;
  }

  void project(const std::vector<cv::Point2f> &in_points,
               std::vector<cv::Point2f> &out_points) {
    cv::perspectiveTransform(in_points, out_points, homography);
  }

  bool estimate_pose() {
    auto start = std::chrono::steady_clock::now();
    if (input_inlier_points.size() < MIN_INLIERS or
        target_inlier_points.size() < MIN_INLIERS or
        distortion_coeffs.empty() or intrinsic.empty()) {
      return false;
    }
    // create object points, assuming z=0 at image plane
    for (const auto &point : target_inlier_points) {
      object_points.push_back(cv::Point3f(
          point.x * target_physical_size.width / target_image.cols,
          point.y * target_physical_size.height / target_image.rows, 0.0));
    }
    cv::solvePnPRansac(object_points, input_inlier_points, intrinsic,
                       distortion_coeffs, rvec, tvec, false, PNP_MAX_ITERATIONS,
                       PNP_REPROJ_THRESH, PNP_CONFIDENCE, pose_inliers);
    bool found =
        !rvec.empty() && !tvec.empty() && pose_inliers.size() >= MIN_INLIERS;
    if (found) {
      std::vector<cv::Point3f> pose_object_points;
      std::vector<cv::Point2f> pose_observed_points;
      pose_object_points.reserve(pose_inliers.size());
      pose_observed_points.reserve(pose_inliers.size());
      for (int inlier_index : pose_inliers) {
        pose_object_points.push_back(object_points[inlier_index]);
        pose_observed_points.push_back(input_inlier_points[inlier_index]);
      }
    }
    return found;
  }

public:
  std::map<std::string, std::string> detector_info;

  const std::map<std::string, std::string> &get_detector_info() const {
    return detector_info;
  }

  void visualy_track(bool debug = false) {
    clear_feature_data();
    find_good_matches();
    find_homography();
    if (debug) {
      draw_feature_bounding_box();
    }
    estimate_pose();
  }

  void set_target(const cv::Mat &image, float physical_width_m,
                  float physical_height_m) {
    set_target_image(image);
    set_target_physical_size(physical_width_m, physical_height_m);
  }

  void set_target_image(const cv::Mat &image) {
    cv::cvtColor(image, target_image, cv::COLOR_BGR2GRAY);
    detector->detectAndCompute(target_image, cv::noArray(), target_key_points,
                               target_descriptors);
    edges = {cv::Point2f(0, 0), cv::Point2f(0, target_image.size().height),
             cv::Point2f(target_image.size().width, target_image.size().height),
             cv::Point2f(target_image.size().width, 0)};
  }

  void set_camera_calibration(const cv::Mat &intrinsic_,
                              const std::vector<double> &distortion_coeffs_) {
    intrinsic = intrinsic_;
    distortion_coeffs = distortion_coeffs_;
  }

  void set_target_physical_size(float width_m, float height_m) {
    target_physical_size = cv::Size2f(width_m, height_m);
  }

  void set_input_image(const cv::Mat &input_image_) {
    cv::cvtColor(input_image_, input_image, cv::COLOR_BGR2GRAY);
  }

  cv::Mat get_match_image() { return match_image; }
  std::tuple<cv::Mat, cv::Mat> get_estimated_pose() const {
    return std::tuple<cv::Mat, cv::Mat>(rvec, tvec);
  }
  size_t get_query_feature_count() const { return input_key_points.size(); }
  size_t get_target_feature_count() const { return target_key_points.size(); }
  size_t get_match_count() const { return matches.size(); }
  size_t get_good_match_count() const { return good_matches.size(); }
  size_t get_homography_inlier_count() const {
    return target_inlier_points.size();
  }
  std::tuple<cv::Mat, cv::Mat> get_estimated_pose() {
    return std::tuple<cv::Mat, cv::Mat>(rvec, tvec);
  }
  size_t get_pose_inlier_count() const { return pose_inliers.size(); }
  bool has_homography() const { return !homography.empty(); }
  bool has_estimated_pose() const {
    return !rvec.empty() && !tvec.empty() && pose_inliers.size() >= MIN_INLIERS;
  }
};

class SIFTFeatureTracker : public FeatureTracker {
public:
  SIFTFeatureTracker(const cv::Mat &target_image, uint features = 0,
                     float physical_width_m = 1, float physical_height_m = 1) {
    detector = cv::SIFT::create(features);
    cv::Ptr<cv::SIFT> sift = detector.dynamicCast<cv::SIFT>();
    const int matcher_norm = cv::NORM_L2;
    matcher = cv::BFMatcher::create(matcher_norm);
    detector_info["matcher_type"] = "BFMatcher";
    detector_info["matcher_norm"] = matcher_norm_name(matcher_norm);
    set_target(target_image, physical_width_m, physical_height_m);
  }
};

class SURFFeatureTracker : public FeatureTracker {
public:
  SURFFeatureTracker(const cv::Mat &target_image, uint hessian_thresh = 400,
                     float physical_width_m = 1, float physical_height_m = 1) {
    detector = cv::xfeatures2d::SURF::create(hessian_thresh, 8);
    cv::Ptr<cv::xfeatures2d::SURF> surf =
        detector.dynamicCast<cv::xfeatures2d::SURF>();
    const int matcher_norm = cv::NORM_L2;
    matcher = cv::BFMatcher::create(matcher_norm);
    detector_info["matcher_type"] = "BFMatcher";
    detector_info["matcher_norm"] = matcher_norm_name(matcher_norm);
    set_target(target_image, physical_width_m, physical_height_m);
  }
};

class ORBFeatureTracker : public FeatureTracker {
public:
  ORBFeatureTracker(const cv::Mat &target_image, uint features = 500,
                    float physical_width_m = 1, float physical_height_m = 1) {
    detector = cv::ORB::create(features, 1.2, 8, 31, 0, 4);
    cv::Ptr<cv::ORB> orb = detector.dynamicCast<cv::ORB>();
    const int matcher_norm = cv::NORM_HAMMING;
    matcher = cv::BFMatcher::create(matcher_norm);
    detector_info["matcher_type"] = "BFMatcher";
    detector_info["matcher_norm"] = matcher_norm_name(matcher_norm);
    set_target(target_image, physical_width_m, physical_height_m);
  }
};

class AKAZEFeatureTracker : public FeatureTracker {
public:
  AKAZEFeatureTracker(const cv::Mat &target_image, float physical_width_m = 1,
                      float physical_height_m = 1) {
    detector = cv::xfeatures2d::AKAZE::create(
        cv::xfeatures2d::AKAZE::DESCRIPTOR_MLDB, 0, 3, 0.001, 8, 3);
    cv::Ptr<cv::xfeatures2d::AKAZE> akaze =
        detector.dynamicCast<cv::xfeatures2d::AKAZE>();
    const int matcher_norm = cv::NORM_HAMMING;
    matcher = cv::BFMatcher::create(matcher_norm);
    detector_info["matcher_type"] = "BFMatcher";
    detector_info["matcher_norm"] = matcher_norm_name(matcher_norm);
    set_target(target_image, physical_width_m, physical_height_m);
  }
};
