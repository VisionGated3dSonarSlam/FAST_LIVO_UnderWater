// This is an advanced implementation of the algorithm described in the
// following paper:
//   J. Zhang and S. Singh. LOAM: Lidar Odometry and Mapping in Real-time.
//     Robotics: Science and Systems Conference (RSS). Berkeley, CA, July 2014.

// Modifier: FAST-LIO contributors

// Copyright 2013, Ji Zhang, Carnegie Mellon University
// Further contributions copyright (c) 2016, Southwest Research Institute
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimer.
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
// 3. Neither the name of the copyright holder nor the names of its
//    contributors may be used to endorse or promote products derived from this
//    software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.
#include <omp.h>
#include <mutex>
#include <math.h>
#include <cmath>
#include <thread>
#include <csignal>
#include <chrono>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <unistd.h>
#include <so3_math.h>
#include <ament_index_cpp/get_package_share_directory.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp/executors/multi_threaded_executor.hpp>
#include <rclcpp/executors/single_threaded_executor.hpp>
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include "IMU_Processing.hpp"
#include "accelerometer_bias_observer.hpp"
#include "laser_mapping_node.hpp"
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <std_msgs/msg/color_rgba.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <tf2_ros/transform_broadcaster.h>
#include <tf2_ros/static_transform_broadcaster.h>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <geometry_msgs/msg/vector3.hpp>
#include "auxiliary_sensor_fusion.hpp"
#include "visual_fusion.hpp"   // thesis/sup-visual
#include "replay_reorder_gate.hpp"   // thesis/sup-visual deterministic replay
#include "loop_closure/config_profile.hpp"
#include "loop_closure/loop_closure_manager.hpp"
#include "loop_closure/state_transport.hpp"
#include "corrected_map_visualization.hpp"
#include "lidar_scan_quality.hpp"
#include "odometry_covariance.hpp"
#include "odometry_output.hpp"
#include "mapping_input_buffers.hpp"
#include "imu_observation_calendar.hpp"
#include "sonar_availability.hpp"
#include "sonar_recovery.hpp"
#include "sonar_registration.hpp"
#include <set>
#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include "sonar_correlated_rows.hpp"
#include "preprocess.h"
#include "sensor_parameter_utils.hpp"
#include "map_file_utils.hpp"
#include <ikd-Tree/ikd_Tree.h>

#define INIT_TIME           (0.1)
#define LASER_POINT_COV_DEFAULT (0.001)
double LASER_POINT_COV_XY = LASER_POINT_COV_DEFAULT;
double LASER_POINT_COV_Z = LASER_POINT_COV_DEFAULT;

/*** Time Log Variables ***/
int add_point_size = 0;
/**************************/

float DET_RANGE = 300.0f;
const float MOV_THRESHOLD = 1.5f;


string map_file_path, lid_topic, imu_topic;

double gyroscope_covariance = 0.1, accelerometer_covariance = 0.1;
double gyroscope_bias_covariance = 0.0001, accelerometer_bias_covariance = 0.0001;
double init_gyroscope_bias_covariance = 0.0001, init_accelerometer_bias_covariance = 0.001;
vector<double> initial_gyroscope_bias;
double init_grav_cov = 0.00001;
double init_b_dvl_cov = 1e-8, init_b_pressure_cov = 1e4;
double imu_orientation_cov = 3.0461742e-6;  // (0.1 deg)^2
bool imu_orientation_ref_ready = false;
Eigen::Quaterniond imu_orientation_ref = Eigen::Quaterniond::Identity();
bool accel_attitude_ref_ready = false;
double accel_attitude_cov = 1.2184697e-3;  // (2 deg)^2
bool accel_attitude_use_raw_gravity = false;
V3D accel_attitude_reference_up = V3D::UnitZ();
double accel_attitude_norm_gate = 2.0;
double filter_size_surf_min = 0, filter_size_map_min = 0;
double cube_len = 0, total_distance = 0, lidar_end_time = 0, first_lidar_time = 0.0;
double sonar_time_offset = 0.0;  // thesis: added to sonar header stamps
// thesis/sup-visual: camera through sonar dropouts (visual.dropout_vio_*), ported from thesis/vio-dropout.
// Default OFF = unchanged: in a sonar gap the IMU-only packets carry only IMU/aux updates. ON: once the gap
// is dropout_vio_after s old, each IMU-only packet also runs the camera update, with depth from the last
// accepted scans kept in the world frame and re-expressed in the current sonar frame.
bool dropout_vio_enable = false;
double dropout_vio_after = 1.0;          // s without a scan before the camera runs in IMU-only packets
int dropout_vio_keep_scans = 3;          // accepted scans kept (world frame) as camera depth
double dropout_vio_max_depth_age = 30.0; // s; older kept scans are not used
double dropout_vio_period = -1.0;        // s between camera updates in a gap; <= 0 = 1 / sonar.frequency (same cadence as with sonar)
double dropout_last_camera_time = -1e18;
std::deque<std::pair<double, PointCloudXYZI::Ptr>> dropout_depth_world;
std::size_t dropout_packets = 0, dropout_visual_applied = 0;
double lidar_timeout = 0.25, sonar_frequency_hz = 4.0,
       imu_rate_hz = 100.0;
constexpr double odometry_publish_rate_hz = 100.0;
double initial_gravity_estimate = G_m_s2;
int    effct_feat_num = 0;
int    iterCount = 0, feats_down_size = 0, NUM_MAX_ITERATIONS = 0, laserCloudValidNum = 0;
int    lidar_update_max_effective_features = 0;
int sonar_geometry_rank = 0;
double sonar_typical_range = 1.0;
constexpr int minimum_scan_points = 1, minimum_effective_features = 1;
uwfl2::LidarScanQualityPolicy lidar_scan_quality{1, 1};
bool   point_selected_surf[100000] = {0};
bool   flg_first_scan = true, flg_exit = false, flg_EKF_inited;
bool auxiliary_fusion_enabled = false;
bool whiten_sonar = false;
bool sonar_adaptive_registration = false;
constexpr std::size_t sonar_map_point_budget = 200000;
uwfl2::SonarMapUncertainty sonar_map_uncertainty(sonar_map_point_budget);
std::unique_ptr<uwfl2::SonarRegistrationView> sonar_registration_view;
std::vector<uwfl2::SonarReferencePoint> sonar_scan_points;
std::vector<uwfl2::SonarCell> sonar_update_cells;
std::set<uwfl2::SonarCell> sonar_accepted_cells;
PointVector sonar_integration_world;
double sonar_registration_leaf = 0;
Eigen::Matrix<double, state_ikfom::DOF, state_ikfom::DOF> sonar_registration_prior;
std::uint64_t sonar_registration_generation = 0;
std::size_t sonar_plane_rows = 0, sonar_point_rows = 0, sonar_unresolved_plane_normals = 0;
double sonar_mean_squared_whitened_residual = 0.0;
double sonar_view_build_seconds = 0;

vector<vector<int>>  pointSearchInd_surf; 
vector<BoxPointType> cub_needrm;
vector<PointVector>  Nearest_Points; 
vector<double>       extrinT(3, 0.0);
vector<double>       extrinR(3, 0.0);

PointCloudXYZI::Ptr feats_undistort(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_down_body(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_down_world(new PointCloudXYZI());
PointCloudXYZI::Ptr normvec(new PointCloudXYZI(100000, 1));
PointCloudXYZI::Ptr laserCloudOri(new PointCloudXYZI(100000, 1));
PointCloudXYZI::Ptr corr_normvect(new PointCloudXYZI(100000, 1));

pcl::VoxelGrid<PointType> downSizeFilterSurf;

std::shared_ptr<KD_TREE<PointType>> ikdtree =
    std::make_shared<KD_TREE<PointType>>();

V3F XAxisPoint_body(LIDAR_SP_LEN, 0.0, 0.0);
V3F XAxisPoint_world(LIDAR_SP_LEN, 0.0, 0.0);
V3D euler_cur;
V3D position_last(Zero3d);
V3D Lidar_T_wrt_IMU(Zero3d);
M3D Lidar_R_wrt_IMU(Eye3d);

/*** EKF inputs and output ***/
MeasureGroup Measures;
using MainEkf = esekfom::esekf<state_ikfom, process_noise_ikfom::DOF, input_ikfom>;
MainEkf kf;
state_ikfom state_point;
vect3 pos_lid;

geometry_msgs::msg::Quaternion geoQuat;

shared_ptr<Preprocess> p_pre(new Preprocess());
shared_ptr<ImuProcess> p_imu(new ImuProcess());

void SigHandle(int sig)
{
    (void)sig;
    flg_exit = true;
    rclcpp::shutdown();
}

void pointBodyToWorld(PointType const * const pi, PointType * const po)
{
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
}

template<typename T>
void pointBodyToWorld(const Matrix<T, 3, 1> &pi, Matrix<T, 3, 1> &po)
{
    V3D p_body(pi[0], pi[1], pi[2]);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po[0] = p_global(0);
    po[1] = p_global(1);
    po[2] = p_global(2);
}

void RGBpointBodyToWorld(PointType const * const pi, PointType * const po)
{
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
}

void points_cache_collect()
{
    PointVector points_history;
    ikdtree->acquire_removed_points(points_history);
}

BoxPointType LocalMap_Points;
bool Localmap_Initialized = false;
void lasermap_fov_segment()
{
    cub_needrm.clear();
    pointBodyToWorld(XAxisPoint_body, XAxisPoint_world);
    V3D pos_LiD = pos_lid;
    if (!Localmap_Initialized){
        for (int i = 0; i < 3; i++){
            LocalMap_Points.vertex_min[i] = pos_LiD(i) - cube_len / 2.0;
            LocalMap_Points.vertex_max[i] = pos_LiD(i) + cube_len / 2.0;
        }
        Localmap_Initialized = true;
        return;
    }
    float dist_to_map_edge[3][2];
    bool need_move = false;
    for (int i = 0; i < 3; i++){
        dist_to_map_edge[i][0] = fabs(pos_LiD(i) - LocalMap_Points.vertex_min[i]);
        dist_to_map_edge[i][1] = fabs(pos_LiD(i) - LocalMap_Points.vertex_max[i]);
        if (dist_to_map_edge[i][0] <= MOV_THRESHOLD * DET_RANGE || dist_to_map_edge[i][1] <= MOV_THRESHOLD * DET_RANGE) need_move = true;
    }
    if (!need_move) return;
    BoxPointType New_LocalMap_Points, tmp_boxpoints;
    New_LocalMap_Points = LocalMap_Points;
    float mov_dist = max((cube_len - 2.0 * MOV_THRESHOLD * DET_RANGE) * 0.5 * 0.9, double(DET_RANGE * (MOV_THRESHOLD -1)));
    for (int i = 0; i < 3; i++){
        tmp_boxpoints = LocalMap_Points;
        if (dist_to_map_edge[i][0] <= MOV_THRESHOLD * DET_RANGE){
            New_LocalMap_Points.vertex_max[i] -= mov_dist;
            New_LocalMap_Points.vertex_min[i] -= mov_dist;
            tmp_boxpoints.vertex_min[i] = LocalMap_Points.vertex_max[i] - mov_dist;
            cub_needrm.push_back(tmp_boxpoints);
        } else if (dist_to_map_edge[i][1] <= MOV_THRESHOLD * DET_RANGE){
            New_LocalMap_Points.vertex_max[i] += mov_dist;
            New_LocalMap_Points.vertex_min[i] += mov_dist;
            tmp_boxpoints.vertex_max[i] = LocalMap_Points.vertex_min[i] + mov_dist;
            cub_needrm.push_back(tmp_boxpoints);
        }
    }
    LocalMap_Points = New_LocalMap_Points;

    points_cache_collect();
    if(cub_needrm.size() > 0) ikdtree->Delete_Point_Boxes(cub_needrm);
}

double expected_imu_period()
{
    return 1.0 / (imu_rate_hz > 1.0 ? imu_rate_hz : 1.0);
}

double expected_imu_timeout()
{
    return 2.5 * expected_imu_period();
}

double imu_only_packet_duration()
{
    const double requested_period = 1.0 / odometry_publish_rate_hz;
    // Target the requested cadence and finish on the nearest real IMU sample.
    return std::max(expected_imu_period(),
                    std::min(lidar_timeout, requested_period));
}

int process_increments = 0;
std::size_t map_incremental()
{
    if (sonar_adaptive_registration)
        return static_cast<std::size_t>(ikdtree->Add_Points(sonar_integration_world, true));
    PointVector PointToAdd;
    PointVector PointNoNeedDownsample;
    PointToAdd.reserve(feats_down_size);
    PointNoNeedDownsample.reserve(feats_down_size);
    for (int i = 0; i < feats_down_size; i++)
    {
        if (sonar_adaptive_registration && !point_selected_surf[i]) continue;
        /* transform to the local map frame */
        pointBodyToWorld(&(feats_down_body->points[i]), &(feats_down_world->points[i]));
        /* decide if need add to map */
        if (!Nearest_Points[i].empty() && flg_EKF_inited)
        {
            const PointVector &points_near = Nearest_Points[i];
            bool need_add = true;
            BoxPointType Box_of_Point;
            PointType downsample_result, mid_point; 
            mid_point.x = floor(feats_down_world->points[i].x/filter_size_map_min)*filter_size_map_min + 0.5 * filter_size_map_min;
            mid_point.y = floor(feats_down_world->points[i].y/filter_size_map_min)*filter_size_map_min + 0.5 * filter_size_map_min;
            mid_point.z = floor(feats_down_world->points[i].z/filter_size_map_min)*filter_size_map_min + 0.5 * filter_size_map_min;
            float dist  = calc_dist(feats_down_world->points[i],mid_point);
            if (fabs(points_near[0].x - mid_point.x) > 0.5 * filter_size_map_min && fabs(points_near[0].y - mid_point.y) > 0.5 * filter_size_map_min && fabs(points_near[0].z - mid_point.z) > 0.5 * filter_size_map_min){
                PointNoNeedDownsample.push_back(feats_down_world->points[i]);
                continue;
            }
            for (int readd_i = 0; readd_i < NUM_MATCH_POINTS; readd_i ++)
            {
                if (points_near.size() < NUM_MATCH_POINTS) break;
                if (calc_dist(points_near[readd_i], mid_point) < dist)
                {
                    need_add = false;
                    break;
                }
            }
            if (need_add) PointToAdd.push_back(feats_down_world->points[i]);
        }
        else
        {
            PointToAdd.push_back(feats_down_world->points[i]);
        }
    }

    add_point_size = ikdtree->Add_Points(PointToAdd, true);
    ikdtree->Add_Points(PointNoNeedDownsample, false);
    add_point_size = PointToAdd.size() + PointNoNeedDownsample.size();
    return static_cast<std::size_t>(add_point_size);
}

bool rebuild_sonar_registration_view()
{
    const auto started = std::chrono::steady_clock::now();
    PointVector active_points;
    if (!ikdtree->Snapshot_Points(active_points, sonar_map_point_budget)) return false;
    std::vector<Eigen::Vector3d> positions;
    positions.reserve(active_points.size());
    for (const auto &point : active_points) positions.emplace_back(point.x, point.y, point.z);
    const auto references = sonar_map_uncertainty.Select(positions);
    if (!references) return false;
    const bool valid = sonar_registration_view->Replace(++sonar_registration_generation, *references);
    sonar_view_build_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return valid;
}

bool record_sonar_scan_uncertainty()
{
    if (sonar_update_cells.size() != sonar_scan_points.size()) return false;
    sonar_accepted_cells.clear();
    sonar_integration_world.clear();
    for (std::size_t i = 0; i < sonar_update_cells.size(); ++i)
        if (point_selected_surf[i]) sonar_accepted_cells.insert(sonar_update_cells[i]);
    std::vector<uwfl2::SonarReferencePoint> sources;
    sources.reserve(sonar_scan_points.size());
    const M3D rotation = state_point.rot.toRotationMatrix() * state_point.offset_R_L_I.toRotationMatrix();
    for (std::size_t i = 0; i < sonar_scan_points.size(); ++i)
    {
        if (!point_selected_surf[i]) continue;
        const auto &source = sonar_scan_points[i];
        const V3D body = state_point.offset_R_L_I * source.position + state_point.offset_T_L_I;
        const V3D world = state_point.rot * body + state_point.pos;
        PointType point{};
        point.x = world.x(); point.y = world.y(); point.z = world.z();
        sonar_integration_world.push_back(point);
        sources.push_back({V3D(point.x, point.y, point.z), rotation * source.covariance * rotation.transpose()});
    }
    return !sources.empty() && sonar_map_uncertainty.Record(sources);
}

PointCloudXYZI::Ptr pcl_wait_pub(new PointCloudXYZI());
std::mutex mapping_output_mutex;

std::string save_to_pcd(const PointCloudXYZI &map)
{
    const auto path = uwfl2::reserve_map_path(map_file_path);
    try
    {
        pcl::PCDWriter pcd_writer;
        if (pcd_writer.writeBinary(path.string(), map) != 0)
            throw std::runtime_error("PCD writer failed: " + path.string());
    }
    catch (...)
    {
        std::error_code error;
        std::filesystem::remove(path, error);
        throw;
    }
    return path.string();
}

void update_state_outputs()
{
    state_point = kf.get_x();
    euler_cur = SO3ToEuler(state_point.rot);
    pos_lid = state_point.pos + state_point.rot * state_point.offset_T_L_I;
    geoQuat.x = state_point.rot.coeffs()[0];
    geoQuat.y = state_point.rot.coeffs()[1];
    geoQuat.z = state_point.rot.coeffs()[2];
    geoQuat.w = state_point.rot.coeffs()[3];
}

bool apply_imu_orientation_update(const sensor_msgs::msg::Imu::ConstSharedPtr &imu_msg,
                                  MainEkf &filter, bool gravity_leveled)
{
    if (!imu_msg || imu_msg->orientation_covariance[0] < 0.0)
    {
        return false;
    }

    const auto &q_msg = imu_msg->orientation;
    Eigen::Quaterniond q_meas(q_msg.w, q_msg.x, q_msg.y, q_msg.z);
    if (!std::isfinite(q_meas.w()) || !std::isfinite(q_meas.x()) ||
        !std::isfinite(q_meas.y()) || !std::isfinite(q_meas.z()) ||
        q_meas.norm() < 1e-6)
    {
        return false;
    }
    q_meas.normalize();
    if (!imu_orientation_ref_ready)
    {
        imu_orientation_ref = q_meas;
        if (gravity_leveled)
        {
            const Eigen::Quaterniond local_from_body(filter.get_x().rot.toRotationMatrix());
            imu_orientation_ref = q_meas * local_from_body.conjugate();
        }
        imu_orientation_ref_ready = true;
        return false;
    }

    Eigen::Quaterniond q_relative = imu_orientation_ref.conjugate() * q_meas;
    q_relative.normalize();
    state_ikfom state = filter.get_x();
    const M3D R_err =
        state.rot.toRotationMatrix().transpose() * q_relative.toRotationMatrix();
    const V3D residual = Log(R_err);

    MainEkf::cov P = filter.get_P();
    Eigen::Matrix<double, 3, state_ikfom::DOF> H =
        Eigen::Matrix<double, 3, state_ikfom::DOF>::Zero();
    H.block<3, 3>(0, 3).setIdentity();
    const M3D R = M3D::Identity() * std::max(1e-12, imu_orientation_cov);
    const M3D S = H * P * H.transpose() + R;
    Eigen::LDLT<M3D> ldlt(S);
    if (ldlt.info() != Eigen::Success)
    {
        return false;
    }
    const Eigen::Matrix<double, state_ikfom::DOF, 3> K =
        P * H.transpose() * ldlt.solve(M3D::Identity());
    const Eigen::Matrix<double, state_ikfom::DOF, 1> dx = K * residual;
    if (!dx.allFinite())
    {
        return false;
    }
    const auto prior_state = state;
    state.boxplus(dx);

    const MainEkf::cov I = MainEkf::cov::Identity();
    const MainEkf::cov KH = K * H;
    MainEkf::cov P_new =
        ((I - KH) * P * (I - KH).transpose() + K * R * K.transpose()).eval();
    P_new = ((P_new + P_new.transpose()) * 0.5).eval();
    P_new = AuxiliarySensorFusion::transport_covariance_after_boxplus(
        P_new, prior_state, state, dx);
    filter.change_x(state);
    filter.change_P(P_new);
    return true;
}


bool apply_accel_attitude_update(
    const std::deque<sensor_msgs::msg::Imu::ConstSharedPtr> &imu_msgs,
    MainEkf &filter, bool level_reference, double acceleration_scale,
    const V3D &independent_accel_bias)
{
    if (imu_msgs.empty()) return false;
    state_ikfom state = filter.get_x();
    // The update is at the newest sample. Rotate older specific-force
    // vectors into that body frame before averaging.
    const auto force = [](const auto &sample) {
        const auto &a = sample->linear_acceleration;
        return V3D(a.x, a.y, a.z);
    };
    const auto gyro = [](const auto &sample) {
        const auto &w = sample->angular_velocity;
        return V3D(w.x, w.y, w.z);
    };
    auto newer = imu_msgs.rbegin();
    M3D latest_from_sample = M3D::Identity();
    V3D acc_meas = force(*newer);
    M3D bias_axes = M3D::Identity();
    std::size_t count = 1;
    for (auto older = std::next(newer); older != imu_msgs.rend(); ++older, ++newer)
    {
        const double dt = get_time_sec((*newer)->header.stamp) -
                          get_time_sec((*older)->header.stamp);
        if (dt <= 0.0 || dt > 0.1) break;
        const V3D omega = 0.5 * (gyro(*newer) + gyro(*older)) - state.bg;
        latest_from_sample *= Exp(omega, -dt);
        acc_meas += latest_from_sample * force(*older);
        bias_axes += latest_from_sample;
        ++count;
    }
    acc_meas /= static_cast<double>(count);
    if (accel_attitude_use_raw_gravity)
        acc_meas -= (bias_axes / static_cast<double>(count)) * independent_accel_bias;
    else
        acc_meas = acceleration_scale * acc_meas -
            (bias_axes / static_cast<double>(count)) * state.ba;
    const double acc_norm = acc_meas.norm();
    if (!std::isfinite(acc_norm) || acc_norm < 1e-6 ||
        std::abs(acc_norm - initial_gravity_estimate) > accel_attitude_norm_gate)
    {
        return false;
    }
    const bool initialize_from_filter_gravity = !accel_attitude_ref_ready;
    accel_attitude_ref_ready = true;
    V3D grav_local(state.grav[0], state.grav[1], state.grav[2]);
    if (grav_local.norm() < 1e-6)
    {
        grav_local = V3D(0.0, 0.0, -initial_gravity_estimate);
    }
    if (initialize_from_filter_gravity)
        accel_attitude_reference_up = -grav_local.normalized();
    V3D up = -grav_local.normalized();
    if (level_reference)
        up = V3D::UnitZ();
    else if (accel_attitude_use_raw_gravity)
        up = accel_attitude_reference_up;
    const V3D predicted = state.rot.toRotationMatrix().transpose() * up;
    // IMU initialization has already estimated gravity from the stationary
    // startup window. Condition the attitude covariance on that same prior
    // once, without allowing the first post-init (possibly moving) sample to
    // rotate the state. Later calls use the current measured acceleration.
    const V3D measured = initialize_from_filter_gravity
        ? predicted
        : acc_meas / acc_norm;
    if (!measured.allFinite() || !predicted.allFinite())
    {
        return false;
    }

    V3D residual = -Log(Eigen::Quaterniond::FromTwoVectors(predicted, measured).toRotationMatrix());
    residual -= predicted * residual.dot(predicted);
    if (!residual.allFinite())
    {
        return false;
    }

    MainEkf::cov P = filter.get_P();
    Eigen::Matrix<double, 3, state_ikfom::DOF> H =
        Eigen::Matrix<double, 3, state_ikfom::DOF>::Zero();
    // A normalized accelerometer constrains only tilt.  Using an identity
    // attitude block would also condition the unobserved rotation about
    // gravity as if its residual were zero, making heading spuriously
    // overconfident.  The tangent-plane projector keeps that yaw gauge free.
    const M3D tilt_projector = M3D::Identity() - predicted * predicted.transpose();
    H.block<3, 3>(0, 3) = tilt_projector;
    const M3D R = M3D::Identity() * std::max(1e-8, accel_attitude_cov);
    const M3D S = H * P * H.transpose() + R;
    Eigen::LDLT<M3D> ldlt(S);
    if (ldlt.info() != Eigen::Success)
    {
        return false;
    }
    Eigen::Matrix<double, state_ikfom::DOF, 3> K =
        P * H.transpose() * ldlt.solve(M3D::Identity());
    if (accel_attitude_use_raw_gravity)
    {
        const M3D tilt_gain = tilt_projector * K.block<3, 3>(3, 0);
        K.setZero();
        K.block<3, 3>(3, 0) = tilt_gain;
    }
    const Eigen::Matrix<double, state_ikfom::DOF, 1> dx = K * residual;
    if (!dx.allFinite())
    {
        return false;
    }
    const auto prior_state = state;
    state.boxplus(dx);

    const MainEkf::cov I = MainEkf::cov::Identity();
    const MainEkf::cov KH = K * H;
    MainEkf::cov P_new =
        ((I - KH) * P * (I - KH).transpose() + K * R * K.transpose()).eval();
    P_new = ((P_new + P_new.transpose()) * 0.5).eval();
    P_new = AuxiliarySensorFusion::transport_covariance_after_boxplus(
        P_new, prior_state, state, dx);
    filter.change_x(state);
    filter.change_P(P_new);
    return true;
}

Eigen::Matrix<double, state_ikfom::DIM, 1>
mapping_process_model(state_ikfom &state, const input_ikfom &input)
{
    auto derivative = get_f(state, input);
    if (p_imu->HasFixedGravityDirection())
    {
        const V3D gravity(state.grav[0], state.grav[1], state.grav[2]);
        derivative.segment<3>(12) -= gravity + state.grav.length * V3D::UnitZ();
    }
    return derivative;
}

Eigen::Matrix<double, state_ikfom::DIM, state_ikfom::DOF>
mapping_process_jacobian(state_ikfom &state, const input_ikfom &input)
{
    auto jacobian = df_dx(state, input);
    // In a leveled map the physical gravity direction is fixed by its axes.
    // Leave the S2 block in the shared state layout with positive covariance
    // for IKFoM's inverse, but decouple it from the physical state.
    if (p_imu->HasFixedGravityDirection())
        jacobian.block<3, 2>(12, 21).setZero();
    return jacobian;
}

void h_share_model(state_ikfom &s, esekfom::dyn_share_datastruct<double> &ekfom_data)
{
    laserCloudOri->clear(); 
    corr_normvect->clear(); 
    if (sonar_adaptive_registration)
    {
        corr_normvect->resize(feats_down_size);
        std::vector<uwfl2::SonarCorrelatedRow> rows;
        sonar_plane_rows = sonar_point_rows = sonar_unresolved_plane_normals = 0;
        const M3D rotation = s.rot.toRotationMatrix();
        const M3D sonar_rotation = rotation * s.offset_R_L_I.toRotationMatrix();
        uwfl2::SonarCorrespondenceConfig config{2.0, 0.1, 3.0, 12, 1.0};
        config.registration_covariance = V3D(LASER_POINT_COV_XY, LASER_POINT_COV_XY, LASER_POINT_COV_Z).asDiagonal();
        std::vector<std::optional<uwfl2::SonarCorrelatedRow>> matches(feats_down_size);
        std::vector<unsigned char> plane_match(feats_down_size, 0);
        std::vector<unsigned char> unresolved_normal(feats_down_size, 0);
        #ifdef MP_EN
            omp_set_num_threads(MP_PROC_NUM);
            #pragma omp parallel for
        #endif
        for (int i = 0; i < feats_down_size; ++i)
        {
            point_selected_surf[i] = false;
            const auto &source = sonar_scan_points[i];
            const V3D body = s.offset_R_L_I * source.position + s.offset_T_L_I;
            Eigen::Matrix<double, 3, state_ikfom::DOF> derivative = Eigen::Matrix<double, 3, state_ikfom::DOF>::Zero();
            derivative.leftCols<3>() = M3D::Identity();
            M3D skew; skew << SKEW_SYM_MATRX(body);
            derivative.middleCols<3>(3) = -rotation * skew;
            const M3D predicted_point_covariance = derivative * sonar_registration_prior * derivative.transpose();
            auto match = uwfl2::MatchSonarPoint(*sonar_registration_view, sonar_registration_generation,
                config, body, rotation, s.pos, sonar_rotation * source.covariance * sonar_rotation.transpose(), predicted_point_covariance);
            unresolved_normal[i] = match.unresolved_plane_normal;
            Nearest_Points[i].clear();
            for (const auto &neighbor : match.search.neighbors)
            {
                PointType point;
                point.x = neighbor.position.x(); point.y = neighbor.position.y(); point.z = neighbor.position.z();
                Nearest_Points[i].push_back(point);
            }
            if (!match.row) continue;
            auto row = *match.row;
            point_selected_surf[i] = true;
            uwfl2::SonarCorrelatedRow correlated;
            correlated.measurement = row;
            correlated.cached_plane = match.cached_plane;
            if (match.cached_plane)
            {
                const auto &plane = *match.cached_plane;
                correlated.plane_noise_jacobian << (rotation * body + s.pos - plane.center).transpose(),
                    -plane.normal.transpose();
            }
            matches[i] = correlated;
            plane_match[i] = match.is_plane;
        }
        for (int i = 0; i < feats_down_size; ++i)
        {
            if (unresolved_normal[i]) ++sonar_unresolved_plane_normals;
            if (!matches[i]) continue;
            rows.push_back(*matches[i]);
            corr_normvect->points[rows.size() - 1].intensity = matches[i]->measurement.residual;
            if (plane_match[i]) ++sonar_plane_rows; else ++sonar_point_rows;
        }
        effct_feat_num = rows.size();
        corr_normvect->resize(rows.size());
        lidar_update_max_effective_features = std::max(lidar_update_max_effective_features, effct_feat_num);
        if (rows.empty()) { sonar_geometry_rank = 0; ekfom_data.valid = false; return; }
        const auto system = uwfl2::WhitenSonarRows(rows);
        if (!system.valid) { sonar_geometry_rank = 0; ekfom_data.valid = false; return; }
        ekfom_data.h_x = system.jacobian;
        ekfom_data.h = system.innovation;
        sonar_geometry_rank = uwfl2::SonarGeometryRank(ekfom_data.h_x, sonar_typical_range);
        sonar_mean_squared_whitened_residual = ekfom_data.h.squaredNorm() / rows.size();
        return;
    }

    /** closest surface search and residual computation **/
    #ifdef MP_EN
        omp_set_num_threads(MP_PROC_NUM);
        #pragma omp parallel for
    #endif
    for (int i = 0; i < feats_down_size; i++)
    {
        PointType &point_body  = feats_down_body->points[i]; 
        PointType &point_world = feats_down_world->points[i]; 

        /* transform to the local map frame */
        V3D p_body(point_body.x, point_body.y, point_body.z);
        V3D p_global(s.rot * (s.offset_R_L_I*p_body + s.offset_T_L_I) + s.pos);
        point_world.x = p_global(0);
        point_world.y = p_global(1);
        point_world.z = p_global(2);
        point_world.intensity = point_body.intensity;

        vector<float> pointSearchSqDis(NUM_MATCH_POINTS);

        auto &points_near = Nearest_Points[i];

        if (ekfom_data.converge)
        {
            /** Find the closest surfaces in the map **/
            ikdtree->Nearest_Search(point_world, NUM_MATCH_POINTS, points_near, pointSearchSqDis);
            point_selected_surf[i] = points_near.size() < NUM_MATCH_POINTS ? false : pointSearchSqDis[NUM_MATCH_POINTS - 1] > 5 ? false : true;
        }

        if (!point_selected_surf[i]) continue;

        VF(4) pabcd;
        point_selected_surf[i] = false;
        if (esti_plane(pabcd, points_near, 0.1f))
        {
            float pd2 = pabcd(0) * point_world.x + pabcd(1) * point_world.y + pabcd(2) * point_world.z + pabcd(3);
            float s = 1 - 0.9 * fabs(pd2) / sqrt(p_body.norm());

            if (s > 0.9)
            {
                point_selected_surf[i] = true;
                normvec->points[i].x = pabcd(0);
                normvec->points[i].y = pabcd(1);
                normvec->points[i].z = pabcd(2);
                normvec->points[i].intensity = pd2;
            }
        }
    }
    
    effct_feat_num = 0;

    for (int i = 0; i < feats_down_size; i++)
    {
        if (point_selected_surf[i])
        {
            laserCloudOri->points[effct_feat_num] = feats_down_body->points[i];
            corr_normvect->points[effct_feat_num] = normvec->points[i];
            effct_feat_num ++;
        }
    }
    lidar_update_max_effective_features =
        std::max(lidar_update_max_effective_features, effct_feat_num);
    
    /*** Computation of Measuremnt Jacobian matrix H and measurents vector ***/
    if (!lidar_scan_quality.features_are_sufficient(
            static_cast<std::size_t>(effct_feat_num)))
    {
        sonar_geometry_rank = 0;
        ekfom_data.valid = false;
        return;
    }
    // Auxiliary measurements are already applied at their own timestamps.
    // Keep the original FAST-LIO2 scan-to-map update layout here.
    ekfom_data.h_x = MatrixXd::Zero(effct_feat_num, 12);
    ekfom_data.h = Eigen::VectorXd::Zero(effct_feat_num);

    for (int i = 0; i < effct_feat_num; i++)
    {
        const PointType &laser_p  = laserCloudOri->points[i];
        V3D point_this_be(laser_p.x, laser_p.y, laser_p.z);
        V3D point_this = s.offset_R_L_I * point_this_be + s.offset_T_L_I;
        M3D point_crossmat;
        point_crossmat<<SKEW_SYM_MATRX(point_this);

        /*** get the normal vector of closest surface/corner ***/
        const PointType &norm_p = corr_normvect->points[i];
        V3D norm_vec(norm_p.x, norm_p.y, norm_p.z);

        /*** calculate the Measuremnt Jacobian matrix H ***/
        V3D C(s.rot.conjugate() *norm_vec);
        V3D A(point_crossmat * C);
        ekfom_data.h_x.block<1, 12>(i,0) << norm_p.x, norm_p.y, norm_p.z, VEC_FROM_ARRAY(A), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0;

        /*** Measuremnt: distance to the closest surface/corner ***/
        ekfom_data.h(i) = -norm_p.intensity;

        if (whiten_sonar)
        {
            // The underwater path supports separate horizontal and vertical
            // scan covariance by whitening each point-to-plane residual.
            const double nz2 = std::clamp(
                static_cast<double>(norm_p.z) * static_cast<double>(norm_p.z),
                0.0, 1.0);
            const double point_cov = std::max(
                1e-12, LASER_POINT_COV_XY * (1.0 - nz2) +
                           LASER_POINT_COV_Z * nz2);
            const double inv_sigma = 1.0 / std::sqrt(point_cov);
            ekfom_data.h_x.block<1, 12>(i, 0) *= inv_sigma;
            ekfom_data.h(i) *= inv_sigma;
        }
    }

    sonar_geometry_rank = uwfl2::SonarGeometryRank(ekfom_data.h_x, sonar_typical_range);

}

class LaserMappingNode : public rclcpp::Node
{
public:
    LaserMappingNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions()) : Node("laser_mapping", options)
    {
        DeclareParameters();
        LoadParameters();
        input_buffers_.ConfigureSonarStream(
            !lid_topic.empty(), sonar_frequency_hz);
        sonar_availability_.SetFrequency(sonar_frequency_hz);
        InitializeEstimator();
        InitializeLoopClosure();

        /*** ROS subscribe initialization ***/
        // Keep all timestamp-bearing sensor ingress off the mapping/backend
        // executors.  This prevents CPU-heavy registration from delaying IMU
        // or auxiliary callbacks until after the correction epoch has passed.
        // Preserve FIFO execution within each sensor topic while allowing the
        // independent topics to drain concurrently. A reentrant shared group
        // can reorder two callbacks from the same subscription.
        sensor_callback_group_ = this->create_callback_group(
            rclcpp::CallbackGroupType::MutuallyExclusive, false);
        dvl_callback_group_ = this->create_callback_group(
            rclcpp::CallbackGroupType::MutuallyExclusive, false);
        pressure_callback_group_ = this->create_callback_group(
            rclcpp::CallbackGroupType::MutuallyExclusive, false);
        magnetometer_callback_group_ = this->create_callback_group(
            rclcpp::CallbackGroupType::MutuallyExclusive, false);
        // Sonar ingress has a dedicated executor. The callback only reserves
        // acquisition time and queues the raw message; conversion runs in a
        // FIFO worker and cannot be delayed by mapping or loop closure.
        lidar_callback_group_ = this->create_callback_group(
            rclcpp::CallbackGroupType::MutuallyExclusive, false);
        processing_callback_group_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        // Corrected-map construction and MarkerArray serialization can be
        // expensive for spherical, dense displays. Keep it off the estimator
        // executor so RViz load cannot change loop-closure timing/results.
        backend_callback_group_ = this->create_callback_group(
            rclcpp::CallbackGroupType::MutuallyExclusive, false);
        prediction_callback_group_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        rclcpp::SubscriptionOptions sensor_options;
        sensor_options.callback_group = sensor_callback_group_;
        rclcpp::SubscriptionOptions lidar_options;
        lidar_options.callback_group = lidar_callback_group_;

        if (lid_topic.empty())
        {
            RCLCPP_WARN(this->get_logger(),
                        "sonar.topic is empty. Sonar subscription is disabled; node will run IMU-only odometry.");
        }
        else
        {
            auto lidar_qos = rclcpp::QoS(rclcpp::KeepLast(200000));
            // The deployed Sonar-3D driver and the recorded bags both offer
            // RELIABLE delivery.  Downgrading this subscription to BEST_EFFORT
            // let accelerated replay plus RViz silently lose terminal scans,
            // changing the selected keyframes and whether a loop was proposed.
            lidar_qos.reliable().durability_volatile();
            sub_pcl_pc_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
                lid_topic, lidar_qos,
                [this](sensor_msgs::msg::PointCloud2::UniquePtr message) {
                    if (sonar_time_offset != 0.0)  // thesis: per-dive sonar stamp fix (SVIn+)
                        message->header.stamp = get_ros_time(
                            get_time_sec(message->header.stamp) + sonar_time_offset);
                    if (!replay_gate_.enabled())
                    {
                        enqueue_sonar(std::move(message));
                        return;
                    }
                    double key = get_time_sec(message->header.stamp);
                    try
                    {
                        const PointCloudTiming timing = p_pre->inspect_timing(*message);
                        if (timing.has_point_time)
                            key += timing.begin_offset_seconds;
                    }
                    catch (const std::exception &) {}
                    auto held = std::make_shared<sensor_msgs::msg::PointCloud2::UniquePtr>(
                        std::move(message));
                    replay_gate_.push(key, uwfl2::ReplayReorderGate::Sonar,
                        [this, held]() { enqueue_sonar(std::move(*held)); });
                },
                lidar_options);
        }
        sub_imu_ = this->create_subscription<sensor_msgs::msg::Imu>(
            imu_topic, rclcpp::QoS(rclcpp::KeepLast(200000)),
            [this](sensor_msgs::msg::Imu::UniquePtr message) {
                if (!replay_gate_.enabled())
                {
                    imu_cbk(std::move(message));
                    return;
                }
                const double key = get_time_sec(message->header.stamp);
                auto held = std::make_shared<sensor_msgs::msg::Imu::UniquePtr>(
                    std::move(message));
                replay_gate_.push(key, uwfl2::ReplayReorderGate::Imu,
                    [this, held]() { imu_cbk(std::move(*held)); });
            }, sensor_options);
        if (replay_gate_.enabled())
        {
            aux_fusion_.set_ingress_hook(
                [this](double stamp, int rank, std::function<void()> deliver) {
                    replay_gate_.push(stamp, rank, std::move(deliver));
                });
        }
        aux_fusion_.create_subscriptions(
            *this, dvl_callback_group_, pressure_callback_group_,
            magnetometer_callback_group_);
        // thesis/sup-visual: camera ingress in its own group on the sensor executor (only when enabled).
        if (visual_fusion_.enabled())
        {
            camera_callback_group_ = this->create_callback_group(
                rclcpp::CallbackGroupType::MutuallyExclusive, false);
            rclcpp::SubscriptionOptions camera_options;
            camera_options.callback_group = camera_callback_group_;
            bool image_reliable = true;
            this->get_parameter_or<bool>("visual.image_reliable", image_reliable, true);
            rclcpp::QoS image_qos = image_reliable
                ? rclcpp::QoS(rclcpp::KeepLast(10)).reliable()
                : rclcpp::SensorDataQoS();
            if (replay_gate_.enabled())
            {
                // A 5-deep best-effort queue drops a varying set of frames
                // under load; deep queue, same reliability as configured.
                image_qos.keep_last(5000);
                visual_fusion_.set_max_pending_images(2000);
            }
            sub_image_ = this->create_subscription<sensor_msgs::msg::Image>(
                visual_img_topic, image_qos,
                [this](const sensor_msgs::msg::Image::SharedPtr msg) {
                    if (!replay_gate_.enabled())
                    {
                        visual_fusion_.push_image(*msg);
                        return;
                    }
                    // keyed by CAPTURE time (header + visual.time_offset): the frame a scan selects (capture
                    // <= scan end) is then always released before the IMU sample that lets the scan run
                    replay_gate_.push(get_time_sec(msg->header.stamp) + visual_fusion_.time_offset(),
                        uwfl2::ReplayReorderGate::Camera,
                        [this, msg]() { visual_fusion_.push_image(*msg); });
                },
                camera_options);
            RCLCPP_INFO(this->get_logger(), "Visual fusion subscribing to '%s' (%s), update mode %s",
                        visual_img_topic.c_str(), image_reliable ? "reliable" : "best effort",
                        visual_fusion_.reprojection_mode() ? "reprojection" : "velocity");
        }
        if (corrected_map_publish_enabled_)
        {
            pubCorrectedMap_ =
                this->create_publisher<visualization_msgs::msg::MarkerArray>(
                    corrected_map_topic_,
                    rclcpp::QoS(256).transient_local().reliable());
        }
        if (recent_cloud_publish_enabled_)
        {
            recent_cloud_pub_ =
                this->create_publisher<sensor_msgs::msg::PointCloud2>(
                    recent_cloud_topic_,
                    rclcpp::QoS(1).reliable().durability_volatile());
        }
        pubOdomAftMapped_ = this->create_publisher<nav_msgs::msg::Odometry>("/Odometry", 20);
        local_odometry_pub_ = this->create_publisher<nav_msgs::msg::Odometry>("/OdometryLocal", 20);
        navigation_health_pub_ = this->create_publisher<diagnostic_msgs::msg::DiagnosticArray>(
            "/uwfl2/navigation_health", 1);
        sonar_diagnostics_pub_ = this->create_publisher<diagnostic_msgs::msg::DiagnosticArray>(
            "/uwfl2/sonar_diagnostics", rclcpp::QoS(200));
        if (loop_closure_)
        {
            loop_diagnostics_pub_ =
                this->create_publisher<diagnostic_msgs::msg::DiagnosticArray>(
                    "/uwfl2/loop_closure_diagnostics", rclcpp::QoS(50));
        }
        tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
        static_tf_broadcaster_ = std::make_unique<tf2_ros::StaticTransformBroadcaster>(*this);

        //------------------------------------------------------------------------------------------------------
        // Drive processing from wall time so rosbag replay can drain buffered
        // messages even after simulated /clock stops publishing. Sensor callbacks
        // are isolated in their own callback group and only fill mutex-protected
        // buffers; the EKF state remains owned by this processing callback.
        timer_ = this->create_wall_timer(std::chrono::milliseconds(1),
                                         std::bind(&LaserMappingNode::timer_callback, this),
                                         processing_callback_group_);
        navigation_health_timer_ = this->create_wall_timer(std::chrono::seconds(1),
            std::bind(&LaserMappingNode::publish_navigation_health, this),
            processing_callback_group_);
        if (pubCorrectedMap_)
        {
            corrected_map_timer_ = this->create_wall_timer(
                std::chrono::milliseconds(20),
                std::bind(&LaserMappingNode::maybe_publish_corrected_map, this),
                backend_callback_group_);
        }
        if (recent_cloud_pub_)
        {
            const auto period = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::duration<double>(1.0 / recent_cloud_publish_rate_hz_));
            recent_cloud_timer_ = this->create_wall_timer(
                period, std::bind(&LaserMappingNode::publish_recent_cloud, this),
                backend_callback_group_);
        }
        const auto prediction_timer_period =
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::duration<double>(
                    1.0 / odometry_publish_rate_hz));
        // thesis/sup-visual: in deterministic replay the wall-timed predictor
        // would make the published /Odometry samples depend on timing; publish
        // the corrected state of every processed packet only.
        if (!replay_gate_.enabled())
        {
        prediction_timer_ = this->create_wall_timer(
            prediction_timer_period,
            std::bind(&LaserMappingNode::publish_high_rate_odometry_prediction,
                      this),
            prediction_callback_group_);
        }
        map_save_srv_ = this->create_service<std_srvs::srv::Trigger>("map_save", std::bind(&LaserMappingNode::map_save_callback, this, std::placeholders::_1, std::placeholders::_2));
        if (loop_closure_)
        {
            if (loop_visualization_enabled_)
            {
                const auto visualization_qos =
                    rclcpp::QoS(2).transient_local().reliable();
                raw_graph_path_pub_ = this->create_publisher<nav_msgs::msg::Path>(
                    "/uwfl2_lc/raw_path", visualization_qos);
                optimized_graph_path_pub_ = this->create_publisher<nav_msgs::msg::Path>(
                    "/uwfl2_lc/optimized_path", visualization_qos);
                loop_markers_pub_ =
                    this->create_publisher<visualization_msgs::msg::MarkerArray>(
                        "/uwfl2_lc/markers", visualization_qos);
            }
        }

        RCLCPP_INFO(this->get_logger(), "Node init finished.");
    }

    ~LaserMappingNode() override
    {
        if (backend_executor_)
        {
            backend_executor_->cancel();
        }
        if (backend_executor_thread_.joinable())
        {
            backend_executor_thread_.join();
        }
        if (sensor_executor_)
        {
            sensor_executor_->cancel();
        }
        if (sensor_executor_thread_.joinable())
        {
            sensor_executor_thread_.join();
        }
        if (lidar_executor_)
        {
            lidar_executor_->cancel();
        }
        if (lidar_executor_thread_.joinable())
        {
            lidar_executor_thread_.join();
        }
        {
            std::lock_guard<std::mutex> lock(sonar_ingress_mutex_);
            sonar_ingress_stopping_ = true;
        }
        sonar_ingress_condition_.notify_all();
        if (sonar_preprocess_thread_.joinable())
        {
            sonar_preprocess_thread_.join();
        }
    }

    void StartSensorIngress()
    {
        if (pubCorrectedMap_)
        {
            backend_executor_ =
                std::make_unique<rclcpp::executors::SingleThreadedExecutor>();
            backend_executor_->add_callback_group(
                backend_callback_group_, this->get_node_base_interface());
            backend_executor_thread_ = std::thread([this]() {
                backend_executor_->spin();
            });
        }
        // IMU, magnetometer, pressure, and DVL exceed 1000 callbacks/s during
        // 2x NTNU replay. Let their tiny, mutex-protected ingress callbacks run
        // concurrently so low-rate DVL cannot sit behind high-rate topics.
        sensor_executor_ =
            std::make_unique<rclcpp::executors::MultiThreadedExecutor>(
                rclcpp::ExecutorOptions(), 4);
        sensor_executor_->add_callback_group(
            sensor_callback_group_, this->get_node_base_interface());
        sensor_executor_->add_callback_group(
            dvl_callback_group_, this->get_node_base_interface());
        sensor_executor_->add_callback_group(
            pressure_callback_group_, this->get_node_base_interface());
        sensor_executor_->add_callback_group(
            magnetometer_callback_group_, this->get_node_base_interface());
        if (camera_callback_group_)   // thesis/sup-visual
        {
            sensor_executor_->add_callback_group(
                camera_callback_group_, this->get_node_base_interface());
        }
        if (replay_gate_.enabled())   // thesis/sup-visual deterministic replay
        {
            replay_flush_callback_group_ = this->create_callback_group(
                rclcpp::CallbackGroupType::MutuallyExclusive, false);
            replay_flush_timer_ = this->create_wall_timer(
                std::chrono::milliseconds(100),
                [this]() {
                    if (replay_gate_.flush_if_idle())
                    {
                        input_buffers_.drain_mode.store(2);
                        RCLCPP_WARN(this->get_logger(),
                            "replay.deterministic: input idle, flushed the gate "
                            "(%lu messages released in total). Input rank:count@first_stamp "
                            "(0 sonar 1 dvl 2 pressure 3/4 mag 5 camera 9 imu): %s",
                            static_cast<unsigned long>(replay_gate_.released()),
                            replay_gate_.summary().c_str());
                    }
                },
                replay_flush_callback_group_);
            sensor_executor_->add_callback_group(
                replay_flush_callback_group_, this->get_node_base_interface());
        }
        sensor_executor_thread_ = std::thread([this]() {
            sensor_executor_->spin();
        });

        if (!lid_topic.empty())
        {
            sonar_preprocess_thread_ =
                std::thread(&LaserMappingNode::run_sonar_preprocessor, this);
            lidar_executor_ =
                std::make_unique<rclcpp::executors::SingleThreadedExecutor>();
            lidar_executor_->add_callback_group(
                lidar_callback_group_, this->get_node_base_interface());
            lidar_executor_thread_ = std::thread([this]() {
                lidar_executor_->spin();
            });
        }
    }

private:

    void enqueue_sonar(sensor_msgs::msg::PointCloud2::UniquePtr message)
    {
        const double header_timestamp = get_time_sec(message->header.stamp);
        double acquisition_begin_time = header_timestamp;
        try
        {
            const PointCloudTiming timing = p_pre->inspect_timing(*message);
            if (timing.has_point_time)
                acquisition_begin_time += timing.begin_offset_seconds;
        }
        catch (const std::exception &error)
        {
            // The worker reports the complete conversion error. Reserve the
            // header epoch here so the failed message can still release its
            // event watermark instead of stalling navigation.
            RCLCPP_WARN(
                this->get_logger(),
                "Could not inspect sonar point timing at %.9f: %s",
                header_timestamp, error.what());
        }
        input_buffers_.NoteSonarReceipt(acquisition_begin_time);
        {
            std::lock_guard<std::mutex> lock(sonar_ingress_mutex_);
            sonar_ingress_queue_.push_back(
                {std::move(message), acquisition_begin_time});
        }
        sonar_ingress_condition_.notify_one();
    }

    void run_sonar_preprocessor()
    {
        while (true)
        {
            PendingSonarCloud pending;
            {
                std::unique_lock<std::mutex> lock(sonar_ingress_mutex_);
                sonar_ingress_condition_.wait(lock, [this]() {
                    return sonar_ingress_stopping_ ||
                           !sonar_ingress_queue_.empty();
                });
                if (sonar_ingress_stopping_ && sonar_ingress_queue_.empty())
                {
                    return;
                }
                pending = std::move(sonar_ingress_queue_.front());
                sonar_ingress_queue_.pop_front();
            }
            const double header_timestamp =
                get_time_sec(pending.message->header.stamp);
            try
            {
                ensure_sonar_frame_attached_to_body(
                    pending.message->header.frame_id);
                standard_pcl_cbk(
                    std::move(pending.message),
                    pending.acquisition_begin_time);
            }
            catch (const std::exception& error)
            {
                // A malformed scan must not leave a permanent pending-event
                // barrier.  Record an empty epoch so transport can advance;
                // the mapper will naturally skip its measurement update.
                RCLCPP_ERROR(
                    this->get_logger(),
                    "Sonar preprocessing failed at %.9f: %s. "
                    "Advancing the event watermark with an empty scan.",
                    header_timestamp, error.what());
                input_buffers_.PushSonar(
                    std::make_shared<PointCloudXYZI>(),
                    pending.acquisition_begin_time);
            }
            catch (...)
            {
                RCLCPP_ERROR(
                    this->get_logger(),
                    "Sonar preprocessing failed at %.9f with an unknown "
                    "exception. Advancing the event watermark with an empty "
                    "scan.", header_timestamp);
                input_buffers_.PushSonar(
                    std::make_shared<PointCloudXYZI>(),
                    pending.acquisition_begin_time);
            }
        }
    }

    void standard_pcl_cbk(
        sensor_msgs::msg::PointCloud2::UniquePtr msg,
        double acquisition_begin_time)
    {
        PointCloudXYZI::Ptr ptr(new PointCloudXYZI());
        // Conversion remains outside the shared input lock.
        p_pre->process(msg, ptr);
        if (!input_buffers_.PushSonar(ptr, acquisition_begin_time))
        {
            RCLCPP_WARN_THROTTLE(
                this->get_logger(), *this->get_clock(), 2000,
                "Dropped sonar scan with invalid, duplicate, or out-of-order "
                "acquisition timestamp %.9f.",
                acquisition_begin_time);
        }
    }

    void imu_cbk(sensor_msgs::msg::Imu::UniquePtr msg)
    {
        const auto &a = msg->linear_acceleration;
        const auto &w = msg->angular_velocity;
        if (!uwfl2::imu_sample_uses_si_units(
                V3D(a.x, a.y, a.z), V3D(w.x, w.y, w.z)))
        {
            RCLCPP_WARN_THROTTLE(
                this->get_logger(), *this->get_clock(), 2000,
                "Rejected IMU sample outside the ROS SI-unit bounds "
                "(acceleration m/s^2, angular velocity rad/s)."
            );
            return;
        }
        input_buffers_.PushImu(sensor_msgs::msg::Imu::ConstSharedPtr(std::move(msg)));
    }

    bool auxiliary_callbacks_ready(double target_time, double latest_imu_time)
    {
        if (!auxiliary_fusion_enabled)
        {
            return true;
        }
        const bool draining = input_buffers_.ImuTransportDraining();
        const auto watermark = aux_fusion_.correction_watermark(
            latest_imu_time, input_buffers_.first_timestamp_imu,
            draining);
        return target_time <= watermark.safe_time +
                              uwfl2::kAcquisitionTimeTolerance;
    }

    enum class ImuPacketResult { Unavailable, Waiting, Ready };

    bool sync_packages(MeasureGroup &meas, bool &imu_only_measure)
    {
        while (!input_buffers_.lidar_pushed && !input_buffers_.lidar_buffer.empty() && input_buffers_.last_processed_time > 0.0 &&
               input_buffers_.time_buffer.front() < input_buffers_.last_processed_time - 1e-4)
        {
            ++input_buffers_.sonar_late_dropped;
            input_buffers_.max_sonar_late_age = std::max(
                input_buffers_.max_sonar_late_age,
                input_buffers_.last_processed_time - input_buffers_.time_buffer.front());
            input_buffers_.lidar_buffer.pop_front();
            input_buffers_.time_buffer.pop_front();
        }

        if (input_buffers_.lidar_buffer.empty() || input_buffers_.imu_buffer.empty()) {
            return false;
        }

        // A future scan must not batch an outage into one long propagation
        // packet. Navigate up to its start, retaining its full deskew interval.
        if (input_buffers_.NavigationPacketPrecedesSonar(
                imu_only_packet_duration(), expected_imu_period(), expected_imu_timeout(), lidar_timeout))
            return false;

        // A queued scan owns its acquisition interval. Process() already splits
        // propagation at each auxiliary epoch; outer packet splitting changes
        // initialization and discards motion history needed for scan deskew.
        /*** push a lidar scan ***/
        if(!input_buffers_.lidar_pushed)
        {
            meas.lidar = input_buffers_.lidar_buffer.front();
            meas.lidar_beg_time = input_buffers_.time_buffer.front();
            if (meas.lidar->points.size() <= 1) // time too little
            {
                lidar_end_time = meas.lidar_beg_time + input_buffers_.lidar_mean_scantime;
            }
            else if (meas.lidar->points.back().curvature / double(1000) < 0.5 * input_buffers_.lidar_mean_scantime)
            {
                lidar_end_time = meas.lidar_beg_time + input_buffers_.lidar_mean_scantime;
            }
            else
            {
                input_buffers_.scan_num ++;
                lidar_end_time = meas.lidar_beg_time + meas.lidar->points.back().curvature / double(1000);
                input_buffers_.lidar_mean_scantime += (meas.lidar->points.back().curvature / double(1000) - input_buffers_.lidar_mean_scantime) / input_buffers_.scan_num;
            }

            meas.lidar_end_time = lidar_end_time;

            input_buffers_.lidar_pushed = true;
        }

        if (input_buffers_.last_timestamp_imu < lidar_end_time)
        {
            return false;
        }
        if (!auxiliary_callbacks_ready(lidar_end_time, input_buffers_.last_timestamp_imu))
        {
            return false;
        }

        /*** push imu data, and pop from imu buffer ***/
        double imu_time = get_time_sec(input_buffers_.imu_buffer.front()->header.stamp);
        meas.imu.clear();
        while ((!input_buffers_.imu_buffer.empty()) && (imu_time < lidar_end_time))
        {
            imu_time = get_time_sec(input_buffers_.imu_buffer.front()->header.stamp);
            if(imu_time > lidar_end_time) break;
            meas.imu.push_back(input_buffers_.imu_buffer.front());
            input_buffers_.imu_buffer.pop_front();
        }

        // Retain the next real sample in its input queue, but expose the pair
        // bracketing a fractional scan endpoint to propagation and DVL.
        if (!input_buffers_.imu_buffer.empty() &&
            get_time_sec(input_buffers_.imu_buffer.front()->header.stamp) > lidar_end_time)
            meas.imu.push_back(input_buffers_.imu_buffer.front());

        input_buffers_.lidar_buffer.pop_front();
        input_buffers_.time_buffer.pop_front();
        input_buffers_.lidar_pushed = false;
        input_buffers_.last_scan_end_time = meas.lidar_end_time;
        return true;
    }

    ImuPacketResult sync_imu_only_packages(MeasureGroup &meas)
    {
        const bool pending_scan = !input_buffers_.lidar_buffer.empty();
        if ((pending_scan && !input_buffers_.NavigationPacketPrecedesSonar(
                imu_only_packet_duration(), expected_imu_period(), expected_imu_timeout(), lidar_timeout)) ||
            input_buffers_.lidar_pushed || input_buffers_.sonar_processing ||
            input_buffers_.imu_buffer.empty()) {
            scheduling_wait_reason_.store(2, std::memory_order_relaxed);
            return ImuPacketResult::Unavailable;
        }

        const double latest_imu_time = get_time_sec(input_buffers_.imu_buffer.back()->header.stamp);
        const double first_imu_time = get_time_sec(input_buffers_.imu_buffer.front()->header.stamp);
        double packet_begin_time = input_buffers_.last_processed_time > 0.0 ? input_buffers_.last_processed_time : first_imu_time;
        if (input_buffers_.last_processed_time > 0.0 && first_imu_time > packet_begin_time + expected_imu_timeout())
        {
            packet_begin_time = first_imu_time;
        }
        // NavigationPacketPrecedesSonar may select a real IMU sample just
        // before a scan even when the nominal 10 ms packet endpoint lies a
        // fraction of a millisecond inside that scan. Clamp the requested
        // endpoint to the acquisition boundary; otherwise the sonar watermark
        // rejects the packet forever and neither path can advance.
        const double target_packet_end_time =
            input_buffers_.NavigationPacketEndTime(
                packet_begin_time, imu_only_packet_duration());
        const double propagation_horizon =
            input_buffers_.PropagationWatermark(latest_imu_time);
        if (propagation_horizon < target_packet_end_time - 1e-6)
        {
            scheduling_wait_reason_.store(3, std::memory_order_relaxed);
            return ImuPacketResult::Unavailable;
        }
        // Select a complete packet before popping anything. A partial packet
        // would change the next correction epoch with callback timing.
        const auto packet_tail = std::find_if(
            input_buffers_.imu_buffer.begin(), input_buffers_.imu_buffer.end(),
            [&](const auto &imu) {
                return get_time_sec(imu->header.stamp) >=
                    target_packet_end_time - 0.5 * expected_imu_period();
            });
        if (packet_tail == input_buffers_.imu_buffer.end())
        {
            scheduling_wait_reason_.store(4, std::memory_order_relaxed);
            return ImuPacketResult::Unavailable;
        }
        const double packet_tail_time = get_time_sec((*packet_tail)->header.stamp);
        if (packet_tail_time > propagation_horizon + 1e-6)
        {
            scheduling_wait_reason_.store(5, std::memory_order_relaxed);
            return ImuPacketResult::Unavailable;
        }
        if (!auxiliary_callbacks_ready(target_packet_end_time, latest_imu_time))
        {
            scheduling_wait_reason_.store(6, std::memory_order_relaxed);
            return ImuPacketResult::Waiting;
        }

        meas.imu.clear();
        meas.lidar.reset(new PointCloudXYZI());
        meas.lidar_beg_time = packet_begin_time;
        double last_included_imu_time = packet_begin_time;

        while (!input_buffers_.imu_buffer.empty())
        {
            const double imu_time = get_time_sec(input_buffers_.imu_buffer.front()->header.stamp);
            // A near-future sample is still a real acquisition. A microsecond
            // duplicate tolerance can erase an IMU observation after sonar.
            if (input_buffers_.last_processed_time > 0.0 &&
                imu_time <= input_buffers_.last_processed_time + uwfl2::kAcquisitionTimeTolerance)
            {
                input_buffers_.imu_buffer.pop_front();
                continue;
            }
            meas.imu.push_back(input_buffers_.imu_buffer.front());
            input_buffers_.imu_buffer.pop_front();
            last_included_imu_time = imu_time;
            // Select the real IMU sample nearest the requested output epoch.
            // Without the half-sample tolerance, a 200.078 Hz stream misses the
            // exact 10 ms boundary by a few microseconds and is decimated by
            // three samples (about 66.7 Hz) instead of two (about 100 Hz).
            if (imu_time >= target_packet_end_time - 0.5 * expected_imu_period()) break;
        }

        if (meas.imu.empty())
        {
            scheduling_wait_reason_.store(7, std::memory_order_relaxed);
            return ImuPacketResult::Unavailable;
        }
        meas.lidar_end_time = last_included_imu_time;
        lidar_end_time = meas.lidar_end_time;
        scheduling_wait_reason_.store(0, std::memory_order_relaxed);
        return ImuPacketResult::Ready;
    }

    void DeclareParameters()
    {
        this->declare_parameter<bool>("publish.corrected_map_enable", false);
        this->declare_parameter<string>("publish.corrected_map_topic",
                                        "/uwfl2/corrected_map");
        this->declare_parameter<double>("publish.corrected_map_point_size", 0.03);
        this->declare_parameter<double>("publish.corrected_map_voxel_size", 0.15);
        this->declare_parameter<bool>("publish.recent_cloud_enable", true);
        this->declare_parameter<string>("publish.recent_cloud_topic",
                                        "/uwfl2/recent_cloud");
        this->declare_parameter<double>("publish.recent_cloud_window_seconds", 5.0);
        this->declare_parameter<double>("publish.recent_cloud_voxel_size", 0.03);
        this->declare_parameter<double>("publish.recent_cloud_publish_rate", 5.0);
        this->declare_parameter<string>("sonar.topic", "/points_raw");
        this->declare_parameter<double>("sonar.frequency", 4.0);
        this->declare_parameter<double>("sonar.time_offset", 0.0);
        this->declare_parameter<vector<double>>("sonar.translation", {0.0, 0.0, 0.0});
        this->declare_parameter<vector<double>>("sonar.rotation", {0.0, 0.0, 0.0});
        this->declare_parameter<float>("sonar.max_range", 300.0F);
        this->declare_parameter<double>("sonar.min_range", 0.01);
        this->declare_parameter<double>("sonar.xy_covariance", LASER_POINT_COV_DEFAULT);
        this->declare_parameter<double>("sonar.z_covariance", LASER_POINT_COV_DEFAULT);
        this->declare_parameter<bool>("sonar.adaptive_registration", false);
        this->declare_parameter<double>("sonar.range_noise_std_m", 0.0);
        this->declare_parameter<double>("sonar.angular_noise_std_deg", 0.0);
        this->declare_parameter<string>("imu.topic", "/imu/data");
        this->declare_parameter<double>("imu.frequency", 100.0);
        this->declare_parameter<double>("imu.initial_gravity_estimate", G_m_s2);
        this->declare_parameter<double>("imu.gyroscope_covariance", 0.1);
        this->declare_parameter<double>("imu.accelerometer_covariance", 0.1);
        this->declare_parameter<double>("imu.gyroscope_bias_covariance", 0.0001);
        this->declare_parameter<double>("imu.accelerometer_bias_covariance", 0.0001);
        this->declare_parameter<vector<double>>(
            "imu.initial_gyroscope_bias", vector<double>{});
        this->declare_parameter<double>("imu.init_gyroscope_bias_covariance", 0.0001);
        this->declare_parameter<double>("imu.init_accelerometer_bias_covariance", 0.001);
        this->declare_parameter<double>("imu.init_gravity_covariance", 0.00001);
        this->declare_parameter<double>("imu.orientation_covariance", 3.0461742e-6);
        this->declare_parameter<double>("imu.accel_attitude_covariance", 1.2184697e-3);
        this->declare_parameter<bool>("imu.accel_attitude_use_raw_gravity", false);
        this->declare_parameter<double>("imu.accel_attitude_norm_gate", 2.0);

        this->declare_parameter<int>("mapping.max_iteration", 4);
        this->declare_parameter<double>("mapping.filter_size_surf", 0.5);
        this->declare_parameter<double>("mapping.filter_size_map", 0.5);
        this->declare_parameter<double>("mapping.cube_side_length", 200.0);
        this->declare_parameter<string>("mapping.map_file_path", "");
        this->declare_parameter<bool>("loop_closure.enable", false);
        this->declare_parameter<string>("loop_closure.profile", "balanced");
        aux_fusion_.declare_parameters(*this);
        // thesis/sup-visual: camera module ported from thesis/tight-visual. visual.enabled false (default)
        // = no camera subscription, no camera update: the supervisor's behaviour unchanged.
        this->declare_parameter<bool>("visual.enabled", false);
        this->declare_parameter<bool>("visual.dropout_vio_enable", false);
        this->declare_parameter<double>("visual.dropout_vio_after", 1.0);
        this->declare_parameter<int>("visual.dropout_vio_keep_scans", 3);
        this->declare_parameter<double>("visual.dropout_vio_max_depth_age", 30.0);
        this->declare_parameter<double>("visual.dropout_vio_period", -1.0);
        // thesis/sup-visual: deterministic replay (default off = unchanged behaviour).
        this->declare_parameter<bool>("replay.deterministic", false);
        // thesis/sup-visual diagnostic (default off = unchanged): log the cumulative world-z rotation
        // (and gyro-bias z change) each update source applies, to find what drifts the heading.
        this->declare_parameter<bool>("debug.yaw_ledger", false);
        // thesis/sup-visual (default off = unchanged): the tight camera update may not change the gyro bias.
        this->declare_parameter<bool>("visual.reproj_freeze_gyro_bias", false);
        this->declare_parameter<double>("replay.horizon", 2.0);
        this->declare_parameter<double>("replay.flush_after", 2.0);
        this->declare_parameter<std::string>("visual.img_topic", "/IsaacSim/uw_camera/processed");
        this->declare_parameter<double>("visual.fx", 1144.0834);
        this->declare_parameter<double>("visual.fy", 1144.0834);
        this->declare_parameter<double>("visual.cx", 960.0);
        this->declare_parameter<double>("visual.cy", 540.0);
        this->declare_parameter<int>("visual.image_width", 1920);
        this->declare_parameter<int>("visual.image_height", 1080);
        this->declare_parameter<std::vector<double>>("visual.extrinsic_R_cam_sonar", std::vector<double>());
        this->declare_parameter<std::vector<double>>("visual.extrinsic_T_cam_sonar", std::vector<double>());
        this->declare_parameter<int>("visual.max_features", 300);
        this->declare_parameter<double>("visual.feature_quality", 0.01);
        this->declare_parameter<double>("visual.min_feature_distance", 12.0);
        this->declare_parameter<double>("visual.max_fb_error_px", 1.5);
        this->declare_parameter<int>("visual.min_tracked_features", 30);
        this->declare_parameter<int>("visual.min_depth_features", 12);
        this->declare_parameter<double>("visual.max_reprojection_error_px", 3.0);
        this->declare_parameter<double>("visual.max_translation_per_frame_m", 1.0);
        this->declare_parameter<double>("visual.position_cov", 0.05);
        this->declare_parameter<double>("visual.innovation_gate_sigma", 3.0);
        this->declare_parameter<double>("visual.image_scale", 0.5);
        this->declare_parameter<double>("visual.max_image_dt", 0.25);
        // false restores the old best-effort SensorDataQoS; kept only for A/B comparison.
        this->declare_parameter<bool>("visual.image_reliable", true);

    }

    void LoadParameters()
    {
        this->get_parameter_or<bool>("publish.corrected_map_enable",
                                     corrected_map_publish_enabled_, false);
        this->get_parameter_or<string>("publish.corrected_map_topic",
                                       corrected_map_topic_, "/uwfl2/corrected_map");
        this->get_parameter_or<double>("publish.corrected_map_point_size",
                                       corrected_map_point_size_, 0.03);
        this->get_parameter_or<double>("publish.corrected_map_voxel_size",
                                       corrected_map_voxel_size_, 0.15);
        this->get_parameter_or<bool>("publish.recent_cloud_enable",
                                     recent_cloud_publish_enabled_, true);
        this->get_parameter_or<string>("publish.recent_cloud_topic",
                                       recent_cloud_topic_, "/uwfl2/recent_cloud");
        this->get_parameter_or<double>("publish.recent_cloud_window_seconds",
                                       recent_cloud_window_seconds_, 5.0);
        this->get_parameter_or<double>("publish.recent_cloud_voxel_size",
                                       recent_cloud_voxel_size_, 0.03);
        this->get_parameter_or<double>("publish.recent_cloud_publish_rate",
                                       recent_cloud_publish_rate_hz_, 5.0);
        this->get_parameter_or<string>("sonar.topic", lid_topic, "/points_raw");
        this->get_parameter_or<double>("sonar.frequency", sonar_frequency_hz, 4.0);
        this->get_parameter_or<double>("sonar.time_offset", sonar_time_offset, 0.0);
        this->get_parameter_or<vector<double>>("sonar.translation", extrinT,
                                               {0.0, 0.0, 0.0});
        this->get_parameter_or<vector<double>>("sonar.rotation", extrinR,
                                               {0.0, 0.0, 0.0});
        this->get_parameter_or<float>("sonar.max_range", DET_RANGE, 300.0F);
        this->get_parameter_or<double>("sonar.min_range", p_pre->blind, 0.01);
        this->get_parameter_or<double>("sonar.xy_covariance", LASER_POINT_COV_XY,
                                       double(LASER_POINT_COV_DEFAULT));
        this->get_parameter_or<double>("sonar.z_covariance", LASER_POINT_COV_Z,
                                       double(LASER_POINT_COV_DEFAULT));
        sonar_adaptive_registration = this->get_parameter("sonar.adaptive_registration").as_bool();
        if (sonar_adaptive_registration)
        {
            const double range_std = this->get_parameter("sonar.range_noise_std_m").as_double();
            const double angle_std = this->get_parameter("sonar.angular_noise_std_deg").as_double() * M_PI / 180.0;
            if (!std::isfinite(range_std) || range_std <= 0 || !std::isfinite(angle_std) || angle_std <= 0)
                throw std::invalid_argument("Adaptive registration requires a known, positive sonar noise profile");
            p_imu->SetSonarNoiseVariance(V3D(range_std * range_std, angle_std * angle_std, angle_std * angle_std));
            sonar_registration_view = std::make_unique<uwfl2::SonarRegistrationView>(2.0, sonar_map_point_budget, 4096);
        }

        this->get_parameter_or<string>("imu.topic", imu_topic, "/imu/data");
        this->get_parameter_or<double>("imu.frequency", imu_rate_hz, 100.0);
        this->get_parameter_or<double>("imu.initial_gravity_estimate",
                                       initial_gravity_estimate, G_m_s2);
        this->get_parameter_or<double>("imu.gyroscope_covariance", gyroscope_covariance, 0.1);
        this->get_parameter_or<double>("imu.accelerometer_covariance", accelerometer_covariance, 0.1);
        this->get_parameter_or<double>("imu.gyroscope_bias_covariance", gyroscope_bias_covariance, 0.0001);
        this->get_parameter_or<double>("imu.accelerometer_bias_covariance", accelerometer_bias_covariance, 0.0001);
        this->get_parameter_or<vector<double>>(
            "imu.initial_gyroscope_bias", initial_gyroscope_bias, {});
        if (!initial_gyroscope_bias.empty() &&
            (initial_gyroscope_bias.size() != 3 ||
             !std::all_of(initial_gyroscope_bias.begin(),
                          initial_gyroscope_bias.end(),
                          [](double value) { return std::isfinite(value); })))
        {
            throw std::invalid_argument(
                "imu.initial_gyroscope_bias must be empty or contain 3 finite values");
        }
        this->get_parameter_or<double>("imu.init_gyroscope_bias_covariance", init_gyroscope_bias_covariance, 0.0001);
        this->get_parameter_or<double>("imu.init_accelerometer_bias_covariance", init_accelerometer_bias_covariance, 0.001);
        this->get_parameter_or<double>("imu.init_gravity_covariance", init_grav_cov,
                                       0.00001);
        this->get_parameter_or<double>("imu.orientation_covariance",
                                       imu_orientation_cov, 3.0461742e-6);
        this->get_parameter_or<double>("imu.accel_attitude_covariance",
                                       accel_attitude_cov, 1.2184697e-3);
        this->get_parameter_or<bool>("imu.accel_attitude_use_raw_gravity",
                                     accel_attitude_use_raw_gravity, false);
        this->get_parameter_or<double>("imu.accel_attitude_norm_gate",
                                       accel_attitude_norm_gate, 2.0);

        this->get_parameter_or<int>("mapping.max_iteration", NUM_MAX_ITERATIONS, 4);
        this->get_parameter_or<double>("mapping.filter_size_surf",
                                       filter_size_surf_min, 0.5);
        this->get_parameter_or<double>("mapping.filter_size_map",
                                       filter_size_map_min, 0.5);
        this->get_parameter_or<double>("mapping.cube_side_length", cube_len, 200.0);
        this->get_parameter_or<string>("mapping.map_file_path", map_file_path, "");
        LASER_POINT_COV_XY = std::max(1e-12, LASER_POINT_COV_XY);
        LASER_POINT_COV_Z = std::max(1e-12, LASER_POINT_COV_Z);
        imu_orientation_cov = std::max(1e-12, imu_orientation_cov);
        accel_attitude_cov = std::max(1e-8, accel_attitude_cov);
        accel_attitude_norm_gate = std::max(0.0, accel_attitude_norm_gate);
        if (!std::isfinite(sonar_frequency_hz) || sonar_frequency_hz <= 0.0)
        {
            RCLCPP_WARN(this->get_logger(),
                        "sonar.frequency must be positive. Falling back to 4 Hz.");
            sonar_frequency_hz = 4.0;
        }
        if (!std::isfinite(corrected_map_point_size_) ||
            corrected_map_point_size_ <= 0.0)
        {
            RCLCPP_WARN(this->get_logger(),
                        "publish.corrected_map_point_size must be positive. "
                        "Using 0.03 m.");
            corrected_map_point_size_ = 0.03;
        }
        if (!std::isfinite(corrected_map_voxel_size_) ||
            corrected_map_voxel_size_ <= 0.0)
        {
            RCLCPP_WARN(this->get_logger(),
                        "publish.corrected_map_voxel_size must be positive. "
                        "Using 0.15 m.");
            corrected_map_voxel_size_ = 0.15;
        }
        corrected_map_display_voxels_ =
            uwfl2::CorrectedMapDisplayVoxels(corrected_map_voxel_size_);
        if (!std::isfinite(recent_cloud_window_seconds_) ||
            recent_cloud_window_seconds_ <= 0.0)
        {
            RCLCPP_WARN(this->get_logger(),
                        "publish.recent_cloud_window_seconds must be positive. "
                        "Using 5 seconds.");
            recent_cloud_window_seconds_ = 5.0;
        }
        if (!std::isfinite(recent_cloud_voxel_size_) ||
            recent_cloud_voxel_size_ < 0.0)
        {
            RCLCPP_WARN(this->get_logger(),
                        "publish.recent_cloud_voxel_size must be non-negative. "
                        "Using 0.03 m.");
            recent_cloud_voxel_size_ = 0.03;
        }
        if (!std::isfinite(recent_cloud_publish_rate_hz_) ||
            recent_cloud_publish_rate_hz_ <= 0.0)
        {
            RCLCPP_WARN(this->get_logger(),
                        "publish.recent_cloud_publish_rate must be positive. "
                        "Using 5 Hz.");
            recent_cloud_publish_rate_hz_ = 5.0;
        }
        lidar_timeout = uwfl2::timeout_from_frequency(sonar_frequency_hz, 4.0);
        if (imu_rate_hz <= 0.0)
        {
            RCLCPP_WARN(this->get_logger(),
                        "imu.frequency must be positive. Falling back to 100 Hz.");
            imu_rate_hz = 100.0;
        }
        if (!std::isfinite(initial_gravity_estimate) ||
            initial_gravity_estimate <= 0.0)
        {
            RCLCPP_WARN(this->get_logger(),
                        "imu.initial_gravity_estimate must be positive. Falling back to %.2f m/s^2.",
                        G_m_s2);
            initial_gravity_estimate = G_m_s2;
        }
        aux_fusion_.load_parameters(*this);
        visual_fusion_.load_parameters(*this);   // thesis/sup-visual
        this->get_parameter_or<bool>("visual.dropout_vio_enable", dropout_vio_enable, false);
        this->get_parameter_or<double>("visual.dropout_vio_after", dropout_vio_after, 1.0);
        this->get_parameter_or<int>("visual.dropout_vio_keep_scans", dropout_vio_keep_scans, 3);
        this->get_parameter_or<double>("visual.dropout_vio_max_depth_age", dropout_vio_max_depth_age, 30.0);
        this->get_parameter_or<double>("visual.dropout_vio_period", dropout_vio_period, -1.0);
        if (dropout_vio_period <= 0.0) dropout_vio_period = 1.0 / std::max(0.1, sonar_frequency_hz);
        if (dropout_vio_enable)
            RCLCPP_INFO(this->get_logger(), "dropout_vio ON: camera update every %.3f s in IMU-only packets after %.2f s "
                        "without sonar, depth from %d kept scans (max age %.0f s)%s", dropout_vio_period, dropout_vio_after,
                        dropout_vio_keep_scans, dropout_vio_max_depth_age,
                        visual_fusion_.enabled() ? "" : " -- but visual.enabled is false, so it does nothing");
        {
            bool deterministic = false;
            double horizon = 2.0, flush_after = 2.0;
            this->get_parameter_or<bool>("replay.deterministic", deterministic, false);
            this->get_parameter_or<bool>("debug.yaw_ledger", yaw_ledger_, false);
            this->get_parameter_or<bool>("visual.reproj_freeze_gyro_bias", reproj_freeze_bg_, false);
            this->get_parameter_or<double>("replay.horizon", horizon, 2.0);
            this->get_parameter_or<double>("replay.flush_after", flush_after, 2.0);
            replay_gate_.configure(deterministic, horizon, flush_after);
            if (deterministic)
            {
                input_buffers_.drain_mode.store(1);
                RCLCPP_WARN(this->get_logger(),
                    "replay.deterministic: all sensor input released in stamp order, "
                    "%.2f s behind the newest IMU stamp; flush after %.2f s of no input; "
                    "high-rate prediction output off (corrected odometry only).",
                    horizon, flush_after);
            }
        }
        this->get_parameter_or<std::string>("visual.img_topic", visual_img_topic,
                                            std::string("/camera/image_raw"));
        p_imu->set_level_initial_frame(true);
        whiten_sonar = aux_fusion_.dvl_enabled() || aux_fusion_.pressure_enabled();
        auxiliary_fusion_enabled = aux_fusion_.dvl_enabled() ||
                                   aux_fusion_.pressure_enabled() ||
                                   aux_fusion_.mag_enabled();
        const double disabled_aux_cov = 1e-12;
        init_b_dvl_cov = aux_fusion_.dvl_enabled() ? aux_fusion_.dvl_b_init_cov() : disabled_aux_cov;
        init_b_pressure_cov = aux_fusion_.pressure_enabled()
                                  ? aux_fusion_.pressure_b_init_cov()
                                  : disabled_aux_cov;

    }

    void InitializeEstimator()
    {
        // /*** variables definition ***/
        // int effect_feat_num = 0, frame_num = 0;
        // double deltaT, deltaR, aver_time_consu = 0, aver_time_icp = 0, aver_time_match = 0, aver_time_incre = 0, aver_time_solve = 0, aver_time_const_H_time = 0;
        // bool flg_EKF_converged, EKF_stop_flg = 0;



        memset(point_selected_surf, true, sizeof(point_selected_surf));
        downSizeFilterSurf.setLeafSize(filter_size_surf_min, filter_size_surf_min, filter_size_surf_min);
        memset(point_selected_surf, true, sizeof(point_selected_surf));

        if (extrinT.size() != 3)
        {
            RCLCPP_WARN(this->get_logger(),
                        "sonar.translation must have 3 values. Using zero translation.");
            extrinT = {0.0, 0.0, 0.0};
        }
        Lidar_T_wrt_IMU<<VEC_FROM_ARRAY(extrinT);
        Lidar_R_wrt_IMU = uwfl2::rotation_from_rpy_degrees(extrinR);
        p_imu->set_extrinsic(Lidar_T_wrt_IMU, Lidar_R_wrt_IMU);
        p_imu->set_gravity(initial_gravity_estimate);
        p_imu->set_gyr_cov(V3D(gyroscope_covariance, gyroscope_covariance, gyroscope_covariance));
        p_imu->set_acc_cov(V3D(accelerometer_covariance, accelerometer_covariance, accelerometer_covariance));
        p_imu->set_gyr_bias_cov(V3D(gyroscope_bias_covariance, gyroscope_bias_covariance, gyroscope_bias_covariance));
        p_imu->set_acc_bias_cov(V3D(accelerometer_bias_covariance, accelerometer_bias_covariance, accelerometer_bias_covariance));
        if (initial_gyroscope_bias.size() == 3)
        {
            const V3D configured_bias(initial_gyroscope_bias[0],
                                      initial_gyroscope_bias[1],
                                      initial_gyroscope_bias[2]);
            p_imu->set_initial_gyroscope_bias(configured_bias);
            RCLCPP_INFO(this->get_logger(),
                        "Using fixed initial gyroscope bias [%.6f, %.6f, %.6f] rad/s.",
                        configured_bias.x(), configured_bias.y(), configured_bias.z());
        }
        p_imu->set_initial_cov(V3D(init_gyroscope_bias_covariance, init_gyroscope_bias_covariance, init_gyroscope_bias_covariance),
                               V3D(init_accelerometer_bias_covariance, init_accelerometer_bias_covariance, init_accelerometer_bias_covariance),
                               init_grav_cov);
        p_imu->set_initial_aux_cov(V3D(init_b_dvl_cov, init_b_dvl_cov, init_b_dvl_cov),
                                   init_b_pressure_cov);

        fill(epsi, epsi + state_ikfom::DOF, 0.001);
        kf.init_dyn_share(mapping_process_model, mapping_process_jacobian,
                          df_dw, h_share_model, NUM_MAX_ITERATIONS, epsi);
        odometry_prediction_kf_.init_dyn_share(
            mapping_process_model, mapping_process_jacobian, df_dw, h_share_model,
            NUM_MAX_ITERATIONS, epsi);

    }

    void InitializeLoopClosure()
    {
        bool loop_enabled = false;
        string loop_profile;
        this->get_parameter_or<bool>("loop_closure.enable", loop_enabled, false);
        this->get_parameter_or<string>("loop_closure.profile", loop_profile, "balanced");
        if (loop_profile != "balanced" && loop_profile != "simulation")
        {
            throw std::invalid_argument(
                "Unknown loop_closure.profile '" + loop_profile +
                "' (expected balanced or simulation)");
        }
        const auto loop_profile_file = std::filesystem::path(
            ament_index_cpp::get_package_share_directory("fast_lio")) /
            "config" / "loop_closure" / (loop_profile + ".yaml");
        auto loop_config =
            uwfl2::loop_closure::load_config_profile(loop_profile_file);
        loop_config.enabled = loop_enabled;
        loop_visualization_enabled_ = loop_enabled;
        loop_config.shadow_map.voxel_size_m = filter_size_map_min;
        if (loop_config.enabled)
        {
            loop_closure_ =
                std::make_unique<uwfl2::loop_closure::LoopClosureManager>(loop_config);
            RCLCPP_INFO(this->get_logger(),
                        "Loop closure enabled with '%s' profile (%s): automatic place-based "
                        "detection and RViz markers active (no elapsed-time gate).",
                        loop_profile.c_str(), loop_profile_file.c_str());
        }
        else
        {
            RCLCPP_INFO(this->get_logger(),
                        "Loop closure disabled by loop_closure.enable=false.");
        }

    }

    void ensure_sonar_frame_attached_to_body(const std::string &frame_id)
    {
        if (frame_id.empty())
        {
            if (!empty_sonar_frame_warned_)
            {
                RCLCPP_WARN(this->get_logger(),
                            "Incoming sonar cloud has an empty frame_id; RViz cannot place it in the UWFL2 TF tree.");
                empty_sonar_frame_warned_ = true;
            }
            return;
        }
        if (frame_id == "body" || frame_id == sonar_frame_id_)
        {
            return;
        }
        if (!sonar_frame_id_.empty())
        {
            RCLCPP_ERROR(this->get_logger(),
                         "Sonar frame changed from '%s' to '%s'; refusing to create a second static sensor transform.",
                         sonar_frame_id_.c_str(), frame_id.c_str());
            return;
        }

        Eigen::Quaterniond body_to_sonar_quat(Lidar_R_wrt_IMU);
        body_to_sonar_quat.normalize();
        geometry_msgs::msg::TransformStamped body_to_sonar;
        body_to_sonar.header.stamp = this->get_clock()->now();
        body_to_sonar.header.frame_id = "body";
        body_to_sonar.child_frame_id = frame_id;
        body_to_sonar.transform.translation.x = Lidar_T_wrt_IMU.x();
        body_to_sonar.transform.translation.y = Lidar_T_wrt_IMU.y();
        body_to_sonar.transform.translation.z = Lidar_T_wrt_IMU.z();
        body_to_sonar.transform.rotation.x = body_to_sonar_quat.x();
        body_to_sonar.transform.rotation.y = body_to_sonar_quat.y();
        body_to_sonar.transform.rotation.z = body_to_sonar_quat.z();
        body_to_sonar.transform.rotation.w = body_to_sonar_quat.w();
        static_tf_broadcaster_->sendTransform(body_to_sonar);
        sonar_frame_id_ = frame_id;
        RCLCPP_INFO(this->get_logger(),
                    "Attached sonar frame '%s' to UWFL2 body using sonar.rotation/translation.",
                    sonar_frame_id_.c_str());
    }

    void reset_high_rate_odometry_prediction_locked()
    {
        auto state = kf.get_x();
        auto covariance = kf.get_P();
        odometry_prediction_kf_.change_x(state);
        odometry_prediction_kf_.change_P(covariance);
        odometry_prediction_Q_ = p_imu->Q;
        odometry_prediction_acceleration_scale_ =
            p_imu->AccelerationScale();
        odometry_prediction_time_ = lidar_end_time;
        odometry_prediction_correction_time_ = lidar_end_time;
        odometry_prediction_observation_time_ =
            imu_observation_calendar_.NextEpoch();
        next_odometry_prediction_publish_time_ =
            lidar_end_time + 1.0 / odometry_publish_rate_hz;
        odometry_prediction_ready_ = true;
    }

    void publish_local_odometry(const nav_msgs::msg::Odometry &odometry)
    {
        local_odometry_pub_->publish(odometry);
        pubOdomAftMapped_->publish(odometry);
        tf_broadcaster_->sendTransform(uwfl2::make_odometry_transform(odometry));
    }

    void publish_corrected_odometry()
    {
        publish_local_odometry(uwfl2::make_odometry(
            state_point, kf.get_P(), get_ros_time(lidar_end_time), geoQuat));
    }

    void publish_predicted_odometry(
        const state_ikfom &state, const MainEkf::cov &covariance,
        double timestamp)
    {
        const Eigen::Quaterniond orientation(
            state.rot.toRotationMatrix());
        geometry_msgs::msg::Quaternion quaternion;
        quaternion.x = orientation.x();
        quaternion.y = orientation.y();
        quaternion.z = orientation.z();
        quaternion.w = orientation.w();
        const auto odometry = uwfl2::make_odometry(
            state, covariance, get_ros_time(timestamp), quaternion);
        publish_local_odometry(odometry);
    }

    void publish_high_rate_odometry_prediction()
    {
        double pending_sonar_time =
            std::numeric_limits<double>::infinity();
        {
            std::lock_guard<std::mutex> lock(input_buffers_.mtx_buffer);
            if (input_buffers_.lidar_pushed)
            {
                pending_sonar_time = lidar_end_time;
            }
            else if (!input_buffers_.time_buffer.empty() &&
                     !input_buffers_.lidar_buffer.empty())
            {
                const double scan_begin_time =
                    input_buffers_.time_buffer.front();
                const auto &scan = input_buffers_.lidar_buffer.front();
                double scan_duration = input_buffers_.lidar_mean_scantime;
                if (scan && scan->points.size() > 1U)
                {
                    const double measured_duration =
                        scan->points.back().curvature / 1000.0;
                    if (measured_duration >=
                        0.5 * input_buffers_.lidar_mean_scantime)
                    {
                        scan_duration = measured_duration;
                    }
                }
                pending_sonar_time = scan_begin_time + scan_duration;
            }
        }

        {
            std::lock_guard<std::mutex> lock(
                odometry_prediction_state_mutex_);
            if (!odometry_prediction_ready_ ||
                odometry_prediction_time_ < 0.0)
            {
                return;
            }

            const double prediction_horizon = std::min(
                pending_sonar_time, odometry_prediction_observation_time_);
            const auto imu_samples = input_buffers_.PredictionSamples(
                odometry_prediction_time_, odometry_prediction_correction_time_,
                prediction_horizon);
            if (imu_samples.size() < 2U)
            {
                return;
            }

            struct PredictedOutput
            {
                state_ikfom state;
                MainEkf::cov covariance;
                double timestamp = -1.0;
            };
            std::vector<PredictedOutput> outputs;

            for (std::size_t i = 1; i < imu_samples.size(); ++i)
            {
                const auto &head = imu_samples[i - 1];
                const auto &tail = imu_samples[i];
                const double head_time = get_time_sec(head->header.stamp);
                const double tail_time = get_time_sec(tail->header.stamp);
                if (tail_time <= odometry_prediction_time_ + 1e-9)
                {
                    continue;
                }
                if (head_time > odometry_prediction_time_ + 1e-6)
                {
                    odometry_prediction_ready_ = false;
                    RCLCPP_WARN_THROTTLE(
                        this->get_logger(), *this->get_clock(), 5000,
                        "IMU prediction history does not cover the corrected epoch. "
                        "Waiting for a fresh filter correction.");
                    return;
                }
                if (head_time >= pending_sonar_time - 1e-9 ||
                    tail_time > pending_sonar_time + 1e-9 ||
                    tail_time > odometry_prediction_observation_time_ + 1e-9)
                {
                    break;
                }
                const double segment_begin =
                    std::max(head_time, odometry_prediction_time_);
                const double segment_dt = tail_time - segment_begin;
                if (!std::isfinite(segment_dt) || segment_dt <= 0.0 ||
                    segment_dt > 0.1)
                {
                    continue;
                }

                input_ikfom input;
                input.gyro = V3D(
                    0.5 * (head->angular_velocity.x + tail->angular_velocity.x),
                    0.5 * (head->angular_velocity.y + tail->angular_velocity.y),
                    0.5 * (head->angular_velocity.z + tail->angular_velocity.z));
                input.acc = odometry_prediction_acceleration_scale_ * V3D(
                    0.5 * (head->linear_acceleration.x + tail->linear_acceleration.x),
                    0.5 * (head->linear_acceleration.y + tail->linear_acceleration.y),
                    0.5 * (head->linear_acceleration.z + tail->linear_acceleration.z));

                const double output_period =
                    1.0 / odometry_publish_rate_hz;
                // Driver timestamps can arrive in bursts. Integrate the same
                // averaged IMU input at fixed output epochs inside the segment.
                while (next_odometry_prediction_publish_time_ <=
                       tail_time + 1e-9)
                {
                    const double output_time =
                        next_odometry_prediction_publish_time_;
                    if (output_time > odometry_prediction_time_ + 1e-9)
                    {
                        double prediction_dt =
                            output_time - odometry_prediction_time_;
                        odometry_prediction_kf_.predict(
                            prediction_dt,
                            odometry_prediction_Q_, input);
                        odometry_prediction_time_ = output_time;
                    }
                    if (output_time >
                        last_odometry_prediction_published_time_ + 1e-6)
                    {
                        PredictedOutput output{
                            odometry_prediction_kf_.get_x(),
                            odometry_prediction_kf_.get_P(), output_time};
                        if (coalesce_odometry_output_ && !outputs.empty())
                        {
                            outputs.back() = std::move(output);
                        }
                        else
                        {
                            outputs.push_back(std::move(output));
                        }
                    }
                    next_odometry_prediction_publish_time_ += output_period;
                }
                if (tail_time > odometry_prediction_time_ + 1e-9)
                {
                    double prediction_dt =
                        tail_time - odometry_prediction_time_;
                    odometry_prediction_kf_.predict(
                        prediction_dt,
                        odometry_prediction_Q_, input);
                    odometry_prediction_time_ = tail_time;
                }
            }
            if (!outputs.empty())
            {
                const auto wall_now = std::chrono::steady_clock::now();
                if (odometry_rate_window_sensor_time_ < 0.0)
                {
                    odometry_rate_window_sensor_time_ = outputs.back().timestamp;
                    odometry_rate_window_wall_time_ = wall_now;
                }
                const double wall_elapsed =
                    std::chrono::duration<double>(
                        wall_now - odometry_rate_window_wall_time_)
                        .count();
                if (wall_elapsed >= 0.25)
                {
                    const double sensor_elapsed =
                        outputs.back().timestamp -
                        odometry_rate_window_sensor_time_;
                    const double replay_rate =
                        std::max(0.0, sensor_elapsed) / wall_elapsed;
                    if (replay_rate > 2.0)
                    {
                        coalesce_odometry_output_ = true;
                    }
                    else if (replay_rate < 1.5)
                    {
                        coalesce_odometry_output_ = false;
                    }
                    odometry_rate_window_sensor_time_ =
                        outputs.back().timestamp;
                    odometry_rate_window_wall_time_ = wall_now;
                }
            }

            const std::size_t first_output =
                coalesce_odometry_output_ && !outputs.empty()
                    ? outputs.size() - 1U
                    : 0U;
            for (std::size_t i = first_output; i < outputs.size(); ++i)
            {
                const auto &output = outputs[i];
                if (output.timestamp >
                    last_odometry_prediction_published_time_ + 1e-6)
                {
                    last_odometry_prediction_published_time_ = output.timestamp;
                    publish_predicted_odometry(
                        output.state, output.covariance, output.timestamp);
                }
            }
        }
    }

    void publish_estimator_outputs()
    {
        if (!p_imu->IsInitialized())
        {
            publish_corrected_odometry();
        }
        else
        {
            std::lock_guard<std::mutex> lock(
                odometry_prediction_state_mutex_);
            // A prediction may already be newer when scan processing is
            // delayed. Never send TF/Odometry backward; reset the private
            // predictor from the corrected state and let its next output carry
            // the correction forward monotonically.
            if (lidar_end_time >
                last_odometry_prediction_published_time_ + 1e-6)
            {
                publish_corrected_odometry();
                last_odometry_prediction_published_time_ = lidar_end_time;
            }
            reset_high_rate_odometry_prediction_locked();
        }
    }

    void publish_navigation_health()
    {
        diagnostic_msgs::msg::DiagnosticArray message;
        message.header.stamp = this->now();
        diagnostic_msgs::msg::DiagnosticStatus status;
        status.name = "uwfl2/navigation";
        status.hardware_id = "uwfl2";
        double imu_stamp, first_imu_stamp, sonar_stamp, scan_stamp, frontier,
               sonar_lag, sonar_late_age, pending_scan_begin,
               pending_scan_end, queued_imu_front;
        std::size_t sonar_received, sonar_late_dropped,
                    sonar_nonmonotonic_dropped, pending_sonar_epochs,
                    queued_sonar_scans, queued_imu_samples;
        bool scan_is_pushed;
        bool sonar_preprocessing, navigation_precedes_scan;
        uwfl2::MappingInputBuffers::SonarWatermarkStatus sonar_watermark;
        uwfl2::MappingInputBuffers::Clock::time_point imu_receipt;
        {
            std::lock_guard<std::mutex> lock(input_buffers_.mtx_buffer);
            imu_stamp = input_buffers_.last_timestamp_imu;
            first_imu_stamp = input_buffers_.first_timestamp_imu;
            sonar_stamp = input_buffers_.last_timestamp_lidar;
            scan_stamp = input_buffers_.last_scan_end_time;
            frontier = input_buffers_.last_processed_time;
            imu_receipt = input_buffers_.last_imu_receipt;
            sonar_received = input_buffers_.sonar_received;
            sonar_late_dropped = input_buffers_.sonar_late_dropped;
            sonar_nonmonotonic_dropped =
                input_buffers_.sonar_nonmonotonic_dropped;
            sonar_lag = input_buffers_.max_sonar_acquisition_lag;
            sonar_late_age = input_buffers_.max_sonar_late_age;
            pending_sonar_epochs =
                input_buffers_.pending_sonar_timestamps.size();
            queued_sonar_scans = input_buffers_.lidar_buffer.size();
            queued_imu_samples = input_buffers_.imu_buffer.size();
            queued_imu_front = input_buffers_.imu_buffer.empty()
                ? -1.0
                : get_time_sec(input_buffers_.imu_buffer.front()->header.stamp);
            scan_is_pushed = input_buffers_.lidar_pushed;
            sonar_preprocessing = input_buffers_.sonar_processing;
            pending_scan_begin = input_buffers_.time_buffer.empty()
                ? -1.0 : input_buffers_.time_buffer.front();
            pending_scan_end = input_buffers_.lidar_pushed
                ? lidar_end_time : -1.0;
            navigation_precedes_scan =
                input_buffers_.NavigationPacketPrecedesSonar(
                    imu_only_packet_duration(), expected_imu_period(),
                    expected_imu_timeout(), lidar_timeout);
            sonar_watermark = input_buffers_.SonarWatermark(imu_stamp);
        }
        const auto aux = aux_fusion_.availability();
        const auto aux_watermark = aux_fusion_.correction_watermark(
            imu_stamp, first_imu_stamp,
            sonar_watermark.draining);
        // Acquisition ages must not mix synthetic/bag epochs with host wall time.
        // With simulation time enabled, /clock also reveals a stalled IMU stream.
        const double now = this->get_parameter("use_sim_time").as_bool()
            ? std::max(this->now().seconds(), imu_stamp) : imu_stamp;
        const auto available = [now](double stamp, double timeout) {
            return stamp >= 0.0 && now - stamp <= timeout;
        };
        const double imu_receipt_age = std::chrono::duration<double>(
            uwfl2::MappingInputBuffers::Clock::now() - imu_receipt).count();
        const bool imu_ok = available(imu_stamp, expected_imu_timeout()) &&
            (this->get_parameter("use_sim_time").as_bool() ||
             imu_receipt_age <= std::max(0.25, expected_imu_timeout()));
        const bool sonar_ok = !lid_topic.empty() && available(sonar_stamp, 2.0 * lidar_timeout);
        const bool dvl_ok = aux_fusion_.dvl_enabled() &&
            available(last_dvl_applied_time_, 2.0 * aux.dvl_timeout);
        const bool usable_sonar = sonar_ok &&
            available(scan_stamp, 2.0 * lidar_timeout) &&
            sonar_condition_ == "accepted_geometry_rank_unassessed";
        const bool initialized = p_imu->IsInitialized();
        status.level = !initialized || !imu_ok ? diagnostic_msgs::msg::DiagnosticStatus::ERROR :
            (!usable_sonar && !dvl_ok ? diagnostic_msgs::msg::DiagnosticStatus::WARN :
                                      diagnostic_msgs::msg::DiagnosticStatus::OK);
        status.message = !initialized ? "initializing" : !imu_ok ? "IMU unavailable" :
            !usable_sonar && !dvl_ok ? "degraded: no usable sonar or fused DVL" : "aided navigation";
        auto add = [&](const std::string &key, const std::string &value) {
            diagnostic_msgs::msg::KeyValue item;
            item.key = key; item.value = value; status.values.push_back(item);
        };
        add("sonar_condition", !sonar_ok ? (lid_topic.empty() ? "disabled" : "missing") : sonar_condition_);
        add("geometry_rank", "unassessed; partial/full information classification deferred to CP-3");
        add("sonar_input_condition", uwfl2::SonarConditionName(sonar_availability_.At(now).condition));
        add("last_sonar_geometry_rank", std::to_string(last_sonar_geometry_rank_));
        add("sonar_recovering", sonar_recovery_.Recovering() ? "true" : "false");
        add("recovery_candidates", std::to_string(sonar_recovery_.Consecutive()));
        add("provisional_scans", std::to_string(provisional_scans_.size()));
        add("imu_available", imu_ok ? "true" : "false");
        add("imu_receipt_age_wall_seconds", std::to_string(imu_receipt_age));
        add("dvl_received", aux_fusion_.dvl_enabled() && available(aux.dvl_stamp, 2.0 * aux.dvl_timeout) ? "true" : "false");
        add("dvl_recently_fused", dvl_ok ? "true" : "false");
        add("pressure_received", aux_fusion_.pressure_enabled() && available(aux.pressure_stamp, 2.0 * aux.pressure_timeout) ? "true" : "false");
        add("magnetometer_received", aux_fusion_.mag_enabled() && available(aux.magnetometer_stamp, 2.0 * aux.magnetometer_timeout) ? "true" : "false");
        add("state_timestamp", std::to_string(frontier));
        add("latest_imu_timestamp", std::to_string(imu_stamp));
        add("latest_sonar_timestamp", std::to_string(sonar_stamp));
        add("last_completed_scan_timestamp", std::to_string(scan_stamp));
        add("latest_dvl_timestamp", std::to_string(aux.dvl_stamp));
        add("latest_pressure_timestamp", std::to_string(aux.pressure_stamp));
        add("latest_magnetometer_timestamp",
            std::to_string(aux.magnetometer_stamp));
        add("auxiliary_watermark_time",
            std::to_string(aux_watermark.safe_time));
        add("sonar_watermark_time",
            std::to_string(sonar_watermark.safe_time));
        add("scan_is_pushed", scan_is_pushed ? "true" : "false");
        add("pending_scan_begin_timestamp",
            std::to_string(pending_scan_begin));
        add("pending_scan_end_timestamp",
            std::to_string(pending_scan_end));
        add("queued_sonar_scans", std::to_string(queued_sonar_scans));
        add("queued_imu_samples", std::to_string(queued_imu_samples));
        add("queued_imu_front_timestamp", std::to_string(queued_imu_front));
        add("sonar_preprocessing",
            sonar_preprocessing ? "true" : "false");
        add("navigation_packet_precedes_scan",
            navigation_precedes_scan ? "true" : "false");
        add("processing_stage",
            std::to_string(processing_stage_.load(std::memory_order_relaxed)));
        add("scheduling_wait_reason",
            std::to_string(scheduling_wait_reason_.load(
                std::memory_order_relaxed)));
        add("availability_time_reference", this->get_parameter("use_sim_time").as_bool()
            ? "sensor_time_and_ros_clock" : "latest_imu_acquisition_time");
        add("processing_lag_seconds", std::to_string(imu_stamp - frontier));
        add("imu_observations", std::to_string(imu_observation_count_));
        add("aux_considered", std::to_string(aux_considered_count_));
        add("aux_applied", std::to_string(aux_applied_count_));
        add("magnetometer_considered", std::to_string(mag_considered_count_));
        add("heading_reference", aux_fusion_.north_status());
        add("startup_heading_gap_deg", std::to_string(aux_fusion_.startup_gap()*180./M_PI));
        add("startup_dip_gap_deg", std::to_string(aux_fusion_.startup_dip_gap()*180./M_PI));
        add("active_compass", std::to_string(aux_fusion_.active_compass()));
        add("compass_switches", std::to_string(aux_fusion_.compass_switches()));
        for (size_t i = 0; i < 2; ++i) {
            const std::string prefix = i ? "mag2_" : "mag1_";
            add(prefix + "noise_scale", std::to_string(aux_fusion_.noise_scale(i)));
            add(prefix + "ready", aux_fusion_.compass_ready(i) ? "true" : "false");
            add(prefix + "samples", std::to_string(aux_fusion_.compass_samples(i)));
            add(prefix + "updates", std::to_string(aux_fusion_.compass_updates(i)));
        }
        add("mag_independent", std::to_string(aux_fusion_.independent));
        add("mag_unbracketed", std::to_string(mag_unbracketed_));
        add("magnetometer_applied", std::to_string(mag_applied_count_));
        add("pressure_applied", std::to_string(pressure_applied_count_));
        add("aux_late_dropped", std::to_string(late_aux_count_));
        add("dvl_late_dropped", std::to_string(late_dvl_count_));
        add("pressure_late_dropped", std::to_string(late_pressure_count_));
        add("magnetometer_late_dropped", std::to_string(late_magnetometer_count_));
        add("sonar_received", std::to_string(sonar_received));
        add("sonar_late_dropped", std::to_string(sonar_late_dropped));
        add("sonar_nonmonotonic_dropped",
            std::to_string(sonar_nonmonotonic_dropped));
        add("maximum_sonar_acquisition_lag_seconds", std::to_string(sonar_lag));
        add("maximum_sonar_late_age_seconds", std::to_string(sonar_late_age));
        add("correction_watermark_time", std::to_string(std::min(
            sonar_watermark.safe_time, aux_watermark.safe_time)));
        add("correction_watermark_lag_seconds", std::to_string(std::max(
            0.0, imu_stamp - std::min(
                sonar_watermark.safe_time, aux_watermark.safe_time))));
        add("transport_draining",
            sonar_watermark.draining ? "true" : "false");
        add("pending_sonar_epochs", std::to_string(pending_sonar_epochs));
        add("sonar_watermark_holding",
            sonar_watermark.holding ? "true" : "false");
        add("sonar_transport_missing",
            sonar_watermark.missing ? "true" : "false");
        add("dvl_watermark_holding",
            aux_watermark.dvl_holding ? "true" : "false");
        add("pressure_watermark_holding",
            aux_watermark.pressure_holding ? "true" : "false");
        add("magnetometer_watermark_holding",
            aux_watermark.magnetometer_holding ? "true" : "false");
        add("dvl_transport_missing",
            aux_watermark.dvl_missing ? "true" : "false");
        add("pressure_transport_missing",
            aux_watermark.pressure_missing ? "true" : "false");
        add("magnetometer_transport_missing",
            aux_watermark.magnetometer_missing ? "true" : "false");
        if (initialized)
        {
            const MainEkf::cov covariance = kf.get_P();
            const bool finite = covariance.allFinite();
            const double asymmetry = finite ? (covariance - covariance.transpose()).norm() : INFINITY;
            Eigen::SelfAdjointEigenSolver<MainEkf::cov> eigen;
            if (finite) eigen.compute((covariance + covariance.transpose()) * 0.5);
            const double minimum = finite && eigen.info() == Eigen::Success ? eigen.eigenvalues().minCoeff() : -INFINITY;
            add("covariance_trace", std::to_string(covariance.trace()));
            add("position_covariance_trace", std::to_string(covariance.block<3, 3>(0, 0).trace()));
            add("attitude_covariance_trace", std::to_string(covariance.block<3, 3>(3, 3).trace()));
            add("covariance_asymmetry", std::to_string(asymmetry));
            add("covariance_min_eigenvalue", std::to_string(minimum));
            if (!finite || asymmetry > 1e-8 || minimum < -1e-10)
            {
                status.level = diagnostic_msgs::msg::DiagnosticStatus::ERROR;
                status.message = "invalid estimator covariance";
            }
        }
        message.status.push_back(status);
        navigation_health_pub_->publish(message);
    }

    void publish_sonar_diagnostics(const std::string &stage, double timestamp,
                                   const uwfl2::LidarUpdateResult &result = {},
                                   const std::optional<uwfl2::SonarDetection> &interval_detection = std::nullopt)
    {
        if (stage == "geometry") last_sonar_geometry_rank_ = sonar_geometry_rank;
        if (sonar_diagnostics_pub_->get_subscription_count() == 0) return;
        diagnostic_msgs::msg::DiagnosticArray message;
        message.header.stamp = get_ros_time(timestamp);
        diagnostic_msgs::msg::DiagnosticStatus status;
        status.name = "uwfl2/sonar";
        status.hardware_id = "uwfl2";
        const auto detection = interval_detection.value_or(sonar_availability_.At(timestamp));
        status.message = uwfl2::SonarConditionName(detection.condition);
        auto add = [&](const std::string &key, const std::string &value) {
            diagnostic_msgs::msg::KeyValue entry;
            entry.key = key; entry.value = value; status.values.push_back(entry);
        };
        add("stage", stage);
        add("input_condition", status.message);
        add("finite_points", std::to_string(sonar_input_metrics_.finite_points));
        add("count_ratio", std::to_string(detection.count_ratio));
        add("azimuth_ratio", std::to_string(detection.azimuth_ratio));
        add("elevation_ratio", std::to_string(detection.elevation_ratio));
        add("missing_deadline_seconds", std::to_string(sonar_availability_.MissingDeadline()));
        add("acquisition_age_seconds", std::to_string(detection.acquisition_age));
        add("effective_points", std::to_string(effct_feat_num));
        add("registration_mode", sonar_adaptive_registration ? "adaptive_hybrid" : "original");
        add("plane_rows", std::to_string(sonar_plane_rows));
        add("point_rows", std::to_string(sonar_point_rows));
        add("unresolved_plane_normals", std::to_string(sonar_unresolved_plane_normals));
        add("registration_leaf_m", std::to_string(sonar_voxel_controller_ ? sonar_voxel_controller_->Leaf() : filter_size_surf_min));
        add("view_build_seconds", std::to_string(sonar_view_build_seconds));
        add("geometry_rank", std::to_string(sonar_geometry_rank));
        add("geometry_condition", effct_feat_num == 0 ? "unassessed_or_unusable" :
            sonar_geometry_rank < 6 ? "partially_informative" : "informative");
        add("accepted", result.accepted ? "true" : "false");
        add("update_reason", uwfl2::lidar_scan_status(result.reason));
        add("recovery_candidates", std::to_string(sonar_recovery_.Consecutive()));
        add("mean_squared_whitened_residual", std::to_string(sonar_mean_squared_whitened_residual));
        add("dx_position_m", std::to_string(sonar_dx_position_));
        add("dx_rotation_rad", std::to_string(sonar_dx_rotation_));
        std::vector<double> residuals;
        for (int i = 0; i < effct_feat_num; ++i)
            residuals.push_back(std::abs(corr_normvect->points[i].intensity));
        double residual_sum = 0.0;
        for (double residual : residuals) residual_sum += residual;
        add("residual_mean_m", std::to_string(residuals.empty() ? 0.0 : residual_sum / residuals.size()));
        add("residual_p95_m", std::to_string(uwfl2::SonarQuantile(residuals, 0.95)));
        add("map_points_inserted", std::to_string(result.map_points_inserted));
        add("active_map_points", std::to_string(ikdtree->validnum()));
        {
            std::lock_guard<std::mutex> lock(mapping_output_mutex);
            add("pending_history_scans", std::to_string(pending_mapping_scans_.size()));
        }
        add("scan_processing_seconds", std::to_string(std::chrono::duration<double>(
            std::chrono::steady_clock::now() - sonar_processing_start_).count()));
        add("acquisition_lag_seconds", std::to_string(std::max(0.0,
            input_buffers_.last_processed_time - timestamp)));
        message.status.push_back(status);
        sonar_diagnostics_pub_->publish(message);
    }

    bool prepare_adaptive_sonar_scan(double timestamp)
    {
        const auto &covariances = p_imu->ScanMeasurementCovariances();
        if (covariances.size() != feats_undistort->size() || covariances.empty()) return false;
        std::vector<uwfl2::SonarReferencePoint> points;
        points.reserve(covariances.size());
        for (std::size_t i = 0; i < covariances.size(); ++i)
        {
            const auto &point = feats_undistort->points[i];
            points.push_back({V3D(point.x, point.y, point.z), covariances[i]});
        }
        if (!sonar_voxel_controller_)
        {
            const auto initial = uwfl2::VoxelizeSonarPoints(points, filter_size_surf_min, 100000);
            if (!initial.complete || initial.points.empty()) return false;
            std::vector<double> ranges;
            for (const auto &point : initial.points) ranges.push_back(point.position.norm());
            const double median = std::max(1e-3, uwfl2::SonarQuantile(ranges, 0.5));
            const std::size_t count = initial.points.size();
            const double gain = filter_size_surf_min / (20.0 * count);
            // Frozen scale-relative settings, calibrated from the initial scan
            // at the existing leaf size; no donor LiDAR numerical presets.
            sonar_voxel_controller_ = std::make_unique<uwfl2::SonarVoxelController>(uwfl2::SonarVoxelControlConfig{
                filter_size_surf_min, filter_size_surf_min / 3, filter_size_surf_min * 2,
                20, std::max<std::size_t>(1, count / 2), std::max<std::size_t>(1, count * 3 / 2),
                median * 2, 1, 0.5, 0.5, gain, gain * 10, 0, gain / sonar_frequency_hz});
        }
        const double interval = last_adaptive_sonar_time_ < 0 ? 1 / sonar_frequency_hz : timestamp - last_adaptive_sonar_time_;
        if (interval <= 0) return false;
        const auto scan = uwfl2::PrepareAdaptiveSonarScan(*sonar_voxel_controller_, points, interval, 100000);
        if (!scan.complete) return false;
        last_adaptive_sonar_time_ = timestamp;
        sonar_scan_points = scan.update.points;
        sonar_update_cells = scan.update.cells;
        sonar_registration_leaf = scan.leaf;
        feats_down_body->resize(sonar_scan_points.size());
        for (std::size_t i = 0; i < sonar_scan_points.size(); ++i)
        {
            PointType point;
            point.x = sonar_scan_points[i].position.x(); point.y = sonar_scan_points[i].position.y(); point.z = sonar_scan_points[i].position.z();
            point.intensity = point.curvature = 0;
            feats_down_body->points[i] = point;
            sonar_scan_points[i].position = V3D(point.x, point.y, point.z);
            point_selected_surf[i] = true;
        }
        return true;
    }

    void timer_callback()
    {
        processing_stage_.store(1, std::memory_order_relaxed);
        try_commit_loop_correction();
        if (provisional_map_reset_requested_)
        {
            provisional_map_reset_requested_ = false;
            clear_provisional_map();
        }
        maybe_publish_loop_visualization();
        bool imu_only_measure = false;
        bool has_measurement = false;
        {
            std::lock_guard<std::mutex> lock(input_buffers_.mtx_buffer);
            has_measurement = sync_packages(Measures, imu_only_measure);
            if (!has_measurement)
            {
                imu_only_measure = sync_imu_only_packages(Measures) == ImuPacketResult::Ready;
                has_measurement = imu_only_measure;
            }
            if (has_measurement)
                input_buffers_.reserved_imu_until = Measures.lidar_end_time;
        }

        if(has_measurement)
        {
            processing_stage_.store(2, std::memory_order_relaxed);
            uwfl2::LidarUpdateResult lidar_update_result;
            const auto interval_availability = sonar_availability_;
            effct_feat_num = 0;
            feats_down_size = 0;
            sonar_plane_rows = sonar_point_rows = sonar_unresolved_plane_normals = 0;
            sonar_mean_squared_whitened_residual = 0.0;
            sonar_view_build_seconds = 0;
            add_point_size = 0;
            sonar_geometry_rank = 0;
            sonar_dx_position_ = sonar_dx_rotation_ = 0.0;
            if (sonar_adaptive_registration && ikdtree->Root_Node != nullptr &&
                (interval_availability.At(Measures.lidar_end_time).condition ==
                     uwfl2::SonarInputCondition::Missing ||
                 (!imu_only_measure && (!Measures.lidar || Measures.lidar->empty()))))
                sonar_recovery_.RequireValidation();
            if (!imu_only_measure)
            {
                sonar_processing_start_ = std::chrono::steady_clock::now();
                sonar_input_metrics_ = uwfl2::MeasureSonarInput(Measures.lidar->points);
                sonar_typical_range = sonar_input_metrics_.median_range;
                sonar_availability_.Observe(Measures.lidar_beg_time, sonar_input_metrics_);
                publish_sonar_diagnostics("input", Measures.lidar_beg_time);
            }
            else if (sonar_availability_.At(Measures.lidar_end_time).condition ==
                     uwfl2::SonarInputCondition::Missing &&
                     Measures.lidar_end_time - last_missing_diagnostic_time_ >= 0.05)
            {
                last_missing_diagnostic_time_ = Measures.lidar_end_time;
                publish_sonar_diagnostics("availability", Measures.lidar_end_time);
            }
            if (flg_first_scan)
            {
                first_lidar_time = Measures.lidar_beg_time;
                p_imu->first_lidar_time = first_lidar_time;
                flg_first_scan = false;
            }

            double process_begin_time = input_buffers_.last_processed_time > 0.0 ? input_buffers_.last_processed_time : Measures.lidar_beg_time;
            if (!p_imu->IsInitialized())
            {
                p_imu->Process(Measures, kf, feats_undistort);
                if (!p_imu->IsInitialized())
                {
                    input_buffers_.SetProcessedTime(Measures.lidar_end_time);
                    update_state_outputs();
                    return;
                }
                process_begin_time = p_imu->InitializationTime();
                input_buffers_.SetProcessedTime(process_begin_time);
                imu_observation_calendar_.Reset(process_begin_time);
                if (auxiliary_fusion_enabled)
                {
                    aux_fusion_.initialize_pressure_reference_pose(kf.get_x());
                }
                // Preserve post-window samples/events in this packet, but do
                // not map a scan whose early portion predates initialization.
                while (!Measures.imu.empty() &&
                       get_time_sec(Measures.imu.front()->header.stamp) <= process_begin_time + 1e-9)
                    Measures.imu.pop_front();
                if (Measures.lidar_end_time <= process_begin_time + 1e-9)
                {
                    update_state_outputs();
                    return;
                }
                if (Measures.imu.empty())
                    Measures.imu.push_back(p_imu->InitializationSample());
                Measures.lidar.reset(new PointCloudXYZI());
                Measures.lidar_beg_time = process_begin_time;
                imu_only_measure = true;
            }

            std::vector<AuxiliarySensorFusion::TimedMeasurement> timed_measurements;
            if (auxiliary_fusion_enabled)
            {
                aux_fusion_.initialize_pressure_reference_pose(kf.get_x());
                timed_measurements = aux_fusion_.take_timed_measurements(
                    process_begin_time, Measures.lidar_end_time);
                const auto late = aux_fusion_.take_late_measurement_counts();
                late_aux_count_ += late.total();
                late_dvl_count_ += late.dvl;
                late_pressure_count_ += late.pressure;
                late_magnetometer_count_ += late.magnetometer;
                if (aux_timeline_started_ && late.total() > 0)
                    RCLCPP_WARN_THROTTLE(
                        this->get_logger(), *this->get_clock(), 5000,
                        "Dropped out-of-sequence auxiliary measurements: DVL=%zu pressure=%zu magnetometer=%zu.",
                        late.dvl, late.pressure, late.magnetometer);
                aux_timeline_started_ = true;
            }
            const auto observations =
                imu_observation_calendar_.Take(Measures.imu, Measures.lidar_end_time);
            struct Event { double timestamp; bool attitude; std::size_t index; };
            std::vector<Event> events;
            // Magnetic events use existing IMU boundaries. A magnetic-only
            // split would otherwise change dt² Q and the deskew history.
            for (std::size_t i = 0; i < timed_measurements.size(); ++i)
            {
                auto &m = timed_measurements[i];
                if (m.kind == AuxiliarySensorFusion::MeasurementKind::Magnetometer)
                {
                    const auto next = std::lower_bound(Measures.imu.begin(), Measures.imu.end(),
                        m.timestamp, [](const auto &a, double t){return get_time_sec(a->header.stamp)<t;});
                    // A partial prediction may be recomputed in the next packet.
                    // Never move its anchor for a compass-only correction.
                    if (next == Measures.imu.end() ||
                        get_time_sec((*next)->header.stamp)>Measures.lidar_end_time)
                    {
                        ++mag_unbracketed_;
                        continue;
                    }
                    const double boundary = get_time_sec((*next)->header.stamp);
                    m.lag = std::max(0.,boundary-m.timestamp);
                }
                events.push_back({m.timestamp+ m.lag, false, i});
            }
            for (std::size_t i = 0; i < observations.size(); ++i)
                events.push_back({observations[i].timestamp, true, i});
            // Equal-time auxiliary events retain their order, followed by IMU observations.
            std::stable_sort(events.begin(), events.end(),
                [](const Event &a, const Event &b) { return a.timestamp < b.timestamp; });
            std::vector<double> timestamps;
            for (const auto &event : events) timestamps.push_back(event.timestamp);
            const auto measurement_imu = p_imu->ImuSamplesForMeasurements(Measures.imu);
            // Keep this gyro integral independent of the pose corrections
            // driven by the tilt observation it will calibrate.
            const V3D gyro_bias = p_imu->InitialGyroscopeBias();
            const bool observe_accel_bias = accel_attitude_use_raw_gravity && aux_fusion_.dvl_enabled();
            if (observe_accel_bias)
            {
                accel_bias_observer_.trim_imu(process_begin_time);
                for (const auto &sample : measurement_imu)
                {
                    const auto &w = sample->angular_velocity;
                    const auto &a = sample->linear_acceleration;
                    accel_bias_observer_.add_imu(get_time_sec(sample->header.stamp),
                        V3D(w.x, w.y, w.z) - gyro_bias, V3D(a.x, a.y, a.z));
                }
            }
            const M3D yl_R0 = kf.get_x().rot.toRotationMatrix();
            const double yl_bg0 = kf.get_x().bg[2];
            double yl_ev_yaw = 0.0, yl_ev_bg = 0.0;
            auto event_update = [&](std::size_t index, ImuProcess::Ekf &filter) -> bool {
                    const auto &event = events[index];
                    // A queued returning scan cannot hide the missing interval
                    // traversed by this propagation packet. Reporting uses the
                    // causal pre-scan detector; it never modifies the filter.
                    const auto detection = interval_availability.At(event.timestamp);
                    if (!imu_only_measure && event.timestamp < Measures.lidar_beg_time &&
                        detection.condition == uwfl2::SonarInputCondition::Missing &&
                        event.timestamp - last_missing_diagnostic_time_ >= 0.05)
                    {
                        last_missing_diagnostic_time_ = event.timestamp;
                        publish_sonar_diagnostics("availability", event.timestamp, {}, detection);
                    }
                    if (event.attitude)
                    {
                        const auto &window = observations[event.index].samples;
                        const bool orientation = !aux_fusion_.scalar_aiding() &&
                            apply_imu_orientation_update(window.back(), filter, p_imu->HasFixedGravityDirection());
                        const bool tilt = apply_accel_attitude_update(
                            window, filter,
                            p_imu->HasFixedGravityDirection(),
                            p_imu->AccelerationScale(), accel_bias_observer_.bias());
                        ++imu_observation_count_;
                        return orientation || tilt;
                    }
                    const auto &measurement = timed_measurements[event.index];
                    const bool applied = aux_fusion_.apply_timed_measurement(measurement, measurement_imu, filter);
                    ++aux_considered_count_;
                    if (applied) ++aux_applied_count_;
                    if (measurement.kind == AuxiliarySensorFusion::MeasurementKind::Magnetometer)
                    {
                        ++mag_considered_count_;
                        const auto &ref = aux_fusion_.reference;
                        const auto &startup = aux_fusion_.startup_enu_yaw;
                        if ((published_version_ < 0 && startup) ||
                            (ref.available && ref.version != published_version_)) {
                            const double yaw = ref.available ? ref.yaw() : *startup;
                            published_version_ = ref.version;
                            geometry_msgs::msg::TransformStamped tf;
                            tf.header.stamp = get_ros_time(event.timestamp);
                            tf.header.frame_id = "camera_init";
                            tf.child_frame_id = "ENU";
                            tf.transform.rotation.z = -std::sin(yaw/2);
                            tf.transform.rotation.w = std::cos(yaw/2);
                            static_tf_broadcaster_->sendTransform(tf);
                        }
                        if (applied) ++mag_applied_count_;
                    }
                    if (applied && measurement.kind == AuxiliarySensorFusion::MeasurementKind::Pressure)
                        ++pressure_applied_count_;
                    if (applied && measurement.kind == AuxiliarySensorFusion::MeasurementKind::Dvl)
                    {
                        last_dvl_applied_time_ = measurement.timestamp;
                        if (observe_accel_bias)
                        {
                            const auto velocity = aux_fusion_.dvl_velocity_at_imu(
                                *measurement.dvl, gyro_bias, measurement_imu);
                            if (velocity)
                                accel_bias_observer_.add_velocity(measurement.timestamp, *velocity);
                        }
                    }
                    return applied;
                };
            p_imu->Process(Measures, kf, feats_undistort, timestamps,
                [&](std::size_t index, ImuProcess::Ekf &filter) {
                    if (!yaw_ledger_) return event_update(index, filter);
                    const M3D Rb = filter.get_x().rot.toRotationMatrix();
                    const double bgb = filter.get_x().bg[2];
                    const bool r = event_update(index, filter);
                    const state_ikfom xa = filter.get_x();
                    const int k = events[index].attitude ? 1
                        : 2 + static_cast<int>(timed_measurements[events[index].index].kind);
                    yl_ev_yaw += yl_inc(Rb, xa.rot.toRotationMatrix());
                    yl_ev_bg += xa.bg[2] - bgb;
                    yl_add(k, Rb, bgb, xa);
                    return r;
                });
            if (yaw_ledger_)
            {   // propagation = total change over Process minus what the events applied
                yl_yaw_[0] += yl_inc(yl_R0, kf.get_x().rot.toRotationMatrix()) - yl_ev_yaw;
                yl_bg_[0] += kf.get_x().bg[2] - yl_bg0 - yl_ev_bg;
                ++yl_n_[0];
            }
            processing_stage_.store(3, std::memory_order_relaxed);
            if (auxiliary_fusion_enabled)
                aux_fusion_.warn_timeouts(*this, Measures.lidar_end_time);
            aux_fusion_.age_compasses(Measures.lidar_end_time);
            input_buffers_.SetProcessedTime(Measures.lidar_end_time);
            update_state_outputs();
            processing_stage_.store(4, std::memory_order_relaxed);

            if (imu_only_measure)
            {
                // Packet scheduling is not a sonar availability observation.
                // The health publisher derives missing input from acquisition age.
                if (lid_topic.empty()) sonar_condition_ = "disabled";
                if (lid_topic.empty())
                {
                    // Intentional no-lidar mode. Startup already reported this once.
                }
                else if (input_buffers_.last_timestamp_lidar <= 0.0)
                {
                    RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                                         "No LiDAR messages received on '%s'. Running IMU-only odometry.",
                                         lid_topic.c_str());
                }
                else
                {
                    const double lidar_gap = Measures.lidar_end_time - input_buffers_.last_timestamp_lidar;
                    if (lidar_gap >= lidar_timeout)
                    {
                        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                                             "No LiDAR scan for %.2f s (timeout %.2f s). Running IMU-only odometry.",
                                             lidar_gap, lidar_timeout);
                    }
                    if (dropout_vio_enable && lidar_gap >= dropout_vio_after &&
                        Measures.lidar_end_time - dropout_last_camera_time >= dropout_vio_period - 1e-6)
                    {
                        ++dropout_packets;
                        dropout_last_camera_time = Measures.lidar_end_time;
                        if (dropout_visual_step()) ++dropout_visual_applied;
                        RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                                             "dropout_vio: no sonar scan for %.2f s; %zu dropout packets, %zu with a "
                                             "camera update (depth from %zu kept scans)%s", lidar_gap, dropout_packets,
                                             dropout_visual_applied, dropout_depth_world.size(),
                                             visual_fusion_.gap_propagating()
                                                 ? (" [propagate: " + std::to_string(visual_fusion_.diagnostics().gap_landmarks) + " points carried, " +
                                                    std::to_string(visual_fusion_.diagnostics().gap_candidates) + " candidates, " +
                                                    std::to_string(visual_fusion_.diagnostics().gap_triangulated) + " triangulated, seeded " +
                                                    std::to_string(visual_fusion_.diagnostics().gap_seeded) + "x]").c_str()
                                                 : "");
                    }
                }
                processing_stage_.store(5, std::memory_order_relaxed);
                publish_estimator_outputs();
                processing_stage_.store(0, std::memory_order_relaxed);
                return;
            }

            if (feats_undistort->empty() || (feats_undistort == NULL))
            {
                if (sonar_adaptive_registration) sonar_recovery_.RequireValidation();
                sonar_condition_ = "empty";
                RCLCPP_WARN(this->get_logger(), "No point, publish IMU-only odometry for this scan.\n");
                lidar_update_result = lidar_scan_quality.reject_sparse_input(0);
                publish_sonar_diagnostics("geometry", Measures.lidar_end_time, lidar_update_result);
                publish_estimator_outputs();
                return;
            }

            flg_EKF_inited = (Measures.lidar_beg_time - first_lidar_time) < INIT_TIME ? \
                            false : true;
            /*** Segment the map in lidar FOV ***/
            if (!sonar_adaptive_registration) lasermap_fov_segment();

            /*** downsample the feature points in a scan ***/
            if (sonar_adaptive_registration)
            {
                if (!prepare_adaptive_sonar_scan(Measures.lidar_end_time))
                {
                    sonar_recovery_.RequireValidation();
                    sonar_condition_ = "unusable_noise_metadata";
                    lidar_update_result = lidar_scan_quality.reject_sparse_input(0);
                    publish_sonar_diagnostics("geometry", Measures.lidar_end_time, lidar_update_result);
                    publish_estimator_outputs();
                    return;
                }
            }
            else
            {
                downSizeFilterSurf.setInputCloud(feats_undistort);
                downSizeFilterSurf.filter(*feats_down_body);
            }

            feats_down_size = feats_down_body->points.size();
            if (!lidar_scan_quality.input_is_sufficient(
                    static_cast<std::size_t>(feats_down_size)))
            {
                lidar_update_result = lidar_scan_quality.reject_sparse_input(
                    static_cast<std::size_t>(feats_down_size));
                if (sonar_adaptive_registration) sonar_recovery_.RequireValidation();
                sonar_condition_ = "unusable_sparse_input";
                RCLCPP_WARN_THROTTLE(
                    this->get_logger(), *this->get_clock(), 2000,
                    "Rejected sparse sonar scan: %d downsampled points (minimum %d).",
                    feats_down_size, minimum_scan_points);
                publish_sonar_diagnostics("geometry", Measures.lidar_end_time, lidar_update_result);
                publish_estimator_outputs();
                return;
            }
            /*** initialize the map kdtree ***/
            if(ikdtree->Root_Node == nullptr)
            {
                RCLCPP_INFO(this->get_logger(), "Initialize the map kdtree");
                if(lidar_scan_quality.map_initialization_is_sufficient(
                       static_cast<std::size_t>(feats_down_size)))
                {
                    ikdtree->set_downsample_param(filter_size_map_min);
                    feats_down_world->resize(feats_down_size);
                    for(int i = 0; i < feats_down_size; i++)
                    {
                        pointBodyToWorld(&(feats_down_body->points[i]), &(feats_down_world->points[i]));
                    }
                    if (sonar_adaptive_registration && !record_sonar_scan_uncertainty())
                    {
                        sonar_condition_ = "unusable_noise_metadata";
                        publish_estimator_outputs();
                        return;
                    }
                    if (sonar_adaptive_registration)
                    {
                        lasermap_fov_segment();
                        ikdtree->Build(sonar_integration_world);
                    }
                    else ikdtree->Build(feats_down_world->points);
                    sonar_condition_ = "map_initialization";
                    sonar_recovery_ = uwfl2::SonarRecovery{};
                    clear_provisional_map();
                    lidar_update_result =
                        lidar_scan_quality.accept_map_initialization(
                            static_cast<std::size_t>(feats_down_size));
                    lidar_update_result.map_points_inserted =
                        static_cast<std::size_t>(ikdtree->validnum());
                    if (loop_closure_)
                    {
                        ++active_tree_generation_;
                        loop_closure_->notify_active_tree_generation(
                            active_tree_generation_);
                    }

                    accumulate_mapping_output(Measures.lidar_end_time);
                    submit_loop_keyframe(Measures.lidar_end_time);
                }
                else
                {
                    sonar_condition_ = "unusable_sparse_input";
                    lidar_update_result = lidar_scan_quality.reject_sparse_input(
                        static_cast<std::size_t>(feats_down_size));
                }
                publish_sonar_diagnostics("geometry", Measures.lidar_end_time, lidar_update_result);
                publish_estimator_outputs();
                return;
            }

            if (sonar_adaptive_registration && !rebuild_sonar_registration_view())
            {
                sonar_recovery_.RequireValidation();
                sonar_condition_ = "unusable_map_uncertainty";
                lidar_update_result = lidar_scan_quality.reject_sparse_input(feats_down_size);
                publish_sonar_diagnostics("geometry", Measures.lidar_end_time, lidar_update_result);
                publish_estimator_outputs();
                return;
            }

            /*** ICP and iterated Kalman filter update ***/
            normvec->resize(feats_down_size);
            feats_down_world->resize(feats_down_size);

            pointSearchInd_surf.resize(feats_down_size);
            Nearest_Points.resize(feats_down_size);

            /*** iterated state estimation ***/
            double solve_H_time = 0;

            // --- thesis/sup-visual: monocular visual velocity update ---------------------------
            // Same placement as in thesis/tight-visual: after IMU propagation and the timed
            // auxiliary updates, BEFORE the sonar solve. Depth comes from this scan's undistorted
            // cloud (sonar frame), so the PnP translation is metric. Applied outside the sonar
            // transaction, so a rejected sonar update does not roll it back.
            if (visual_fusion_.enabled())
            {
                visual_fusion_.set_depth_cloud(feats_undistort, Measures.lidar_end_time);
                visual_fusion_.set_gap_active(false);   // a real scan: not in a sonar gap (no-op unless gap_depth=propagate was used)
                visual_fusion_.push_imu(Measures.imu);
                visual_fusion_.take_measurement(Measures.lidar_end_time, kf, *this);
                const V3D raw_gyro =
                    Measures.imu.empty()
                        ? V3D::Zero()
                        : V3D(Measures.imu.back()->angular_velocity.x,
                              Measures.imu.back()->angular_velocity.y,
                              Measures.imu.back()->angular_velocity.z);
                Eigen::VectorXd visual_residual;
                Eigen::MatrixXd visual_H, visual_R;
                // Tight build: per-feature reprojection against the cloned pose; otherwise
                // (and always in the 27-state build) the loose PnP velocity update.
                const bool visual_ok = visual_fusion_.reprojection_mode()
                    ? visual_fusion_.build_reprojection_update(kf, visual_residual, visual_H, visual_R)
                    : visual_fusion_.build_update(kf.get_x(), raw_gyro, visual_residual, visual_H, visual_R);
                if (visual_ok)
                {
                    const M3D yl_Rb = kf.get_x().rot.toRotationMatrix();
                    const double yl_bgb = kf.get_x().bg[2];
                    if (reproj_freeze_bg_ && visual_fusion_.reprojection_mode())
                        aux_fusion_.apply_external_update(visual_residual, visual_H, visual_R, kf, 15, 3);  // bg rows
                    else
                        aux_fusion_.apply_external_update(visual_residual, visual_H, visual_R, kf);
                    if (yaw_ledger_) yl_add(5, yl_Rb, yl_bgb, kf.get_x());
                }
                visual_fusion_.clear_measurement();
            }

            const double lidar_update_cov =
                (whiten_sonar || sonar_adaptive_registration) ? 1.0 : LASER_POINT_COV_XY;
            lidar_update_max_effective_features = 0;
            uwfl2::LidarUpdateTransaction<MainEkf> lidar_transaction(kf);
            const auto sonar_prior = kf.get_x();
            sonar_registration_prior = kf.get_P();
            const bool update_applied =
                kf.update_iterated_dyn_share_modified(lidar_update_cov,
                                                      solve_H_time);
            lidar_update_result = lidar_scan_quality.evaluate_update(
                static_cast<std::size_t>(feats_down_size),
                static_cast<std::size_t>(lidar_update_max_effective_features),
                update_applied);
            if (sonar_adaptive_registration)
            {
                if (!lidar_update_result.accepted) sonar_recovery_.RequireValidation();
                else
                {
                    Eigen::Matrix<double, state_ikfom::DOF, 1> delta;
                    kf.get_x().boxminus(delta, sonar_prior);
                    // Compare recovery candidates in the fixed local frame, not
                    // different body tangents as the vehicle rotates.
                    uwfl2::SonarRecovery::PoseCovariance transport =
                        uwfl2::SonarRecovery::PoseCovariance::Identity();
                    transport.bottomRightCorner<3, 3>() = sonar_prior.rot.toRotationMatrix();
                    const auto decision = sonar_recovery_.Candidate(active_tree_generation_,
                        transport * delta.head<6>(),
                        transport * sonar_registration_prior.topLeftCorner<6, 6>() * transport.transpose(),
                        static_cast<double>(effct_feat_num) / feats_down_size,
                        sonar_mean_squared_whitened_residual);
                    if (decision == uwfl2::SonarRecovery::Decision::Validating ||
                        decision == uwfl2::SonarRecovery::Decision::Inconsistent)
                    {
                        lidar_update_result.accepted = false;
                        lidar_update_result.reason = decision == uwfl2::SonarRecovery::Decision::Validating
                            ? uwfl2::LidarScanRejectionReason::kRecoveryValidation
                            : uwfl2::LidarScanRejectionReason::kInconsistentRecovery;
                    }
                    else if (decision == uwfl2::SonarRecovery::Decision::Resumed)
                        clear_provisional_map();
                }
            }
            lidar_transaction.finish(lidar_update_result);
#ifdef UWFL_HAS_CLONE_STATE
            // tight camera update: the pose after this scan's full update becomes the clone the
            // next image's features are reprojected from (no-op in velocity mode)
            if (visual_fusion_.enabled()) visual_fusion_.clone_state(kf);
#endif
            Eigen::Matrix<double, state_ikfom::DOF, 1> sonar_delta;
            kf.get_x().boxminus(sonar_delta, sonar_prior);
            sonar_dx_position_ = sonar_delta.head<3>().norm();
            sonar_dx_rotation_ = sonar_delta.segment<3>(3).norm();
            if (yaw_ledger_)
            {
                yl_add(6, sonar_prior.rot.toRotationMatrix(), sonar_prior.bg[2], kf.get_x());
                yl_print(Measures.lidar_end_time);
            }
            if (!lidar_update_result.accepted)
            {
                sonar_condition_ = lidar_update_result.reason == uwfl2::LidarScanRejectionReason::kRecoveryValidation
                    ? "recovery_validation" :
                    lidar_update_result.reason == uwfl2::LidarScanRejectionReason::kInconsistentRecovery
                        ? "inconsistent_recovery" : "unusable_correspondences";
                update_state_outputs();
                if (sonar_adaptive_registration && effct_feat_num == 0)
                    retain_provisional_scan();

                RCLCPP_WARN_THROTTLE(
                    this->get_logger(), *this->get_clock(), 2000,
                    "Held sonar update: %s, %d effective features (minimum %d).",
                    uwfl2::lidar_scan_status(lidar_update_result.reason),
                    lidar_update_max_effective_features,
                    minimum_effective_features);
                publish_sonar_diagnostics("geometry", Measures.lidar_end_time, lidar_update_result);
                publish_estimator_outputs();
                return;
            }

            update_state_outputs();

            if (sonar_adaptive_registration && !record_sonar_scan_uncertainty())
            {
                sonar_recovery_.RequireValidation();
                auto state = sonar_prior;
                auto covariance = sonar_registration_prior;
                kf.change_x(state); kf.change_P(covariance);
#ifdef UWFL_HAS_CLONE_STATE
                if (visual_fusion_.enabled()) visual_fusion_.clone_state(kf);   // re-clone after the rollback
#endif
                update_state_outputs();
                sonar_condition_ = "unusable_noise_metadata";
                lidar_update_result.accepted = false;
                publish_sonar_diagnostics("geometry", Measures.lidar_end_time, lidar_update_result);
                publish_estimator_outputs();
                return;
            }

            if (dropout_vio_enable) dropout_remember_scan(feats_undistort, Measures.lidar_end_time);
            /******* Publish odometry *******/
            // Count-based acceptance does not establish full six-DOF observability.
            sonar_condition_ = "accepted_geometry_rank_unassessed";
            publish_estimator_outputs();

            /*** add the feature points to map kdtree ***/
            if (sonar_adaptive_registration) lasermap_fov_segment();
            lidar_update_result.map_points_inserted = map_incremental();
            if (loop_closure_)
            {
                ++active_tree_generation_;
                loop_closure_->notify_active_tree_generation(
                    active_tree_generation_);
            }

            accumulate_mapping_output(Measures.lidar_end_time);
            submit_loop_keyframe(Measures.lidar_end_time);
            publish_sonar_diagnostics("geometry", Measures.lidar_end_time, lidar_update_result);
        }
    }

    struct ProvisionalScan
    {
        PointCloudXYZI::Ptr points;
        state_ikfom anchor;
        MainEkf::cov anchor_covariance;
    };

    void clear_provisional_map()
    {
        if (provisional_scans_.empty()) return;
        provisional_scans_.clear();
    }

    void retain_provisional_scan()
    {
        // Diagnostic bookkeeping only: retain uncertain navigation anchors,
        // but never publish them or feed them to correspondence search, the
        // trusted tree, or loop closure.
        PointCloudXYZI::Ptr points(new PointCloudXYZI());
        points->resize(feats_undistort->size());
        for (std::size_t i = 0; i < points->size(); ++i)
            pointBodyToWorld(&feats_undistort->points[i], &points->points[i]);
        provisional_scans_.push_back({points, kf.get_x(), kf.get_P()});
        if (provisional_scans_.size() > 20) provisional_scans_.pop_front();
    }

    // --- thesis/sup-visual: camera through sonar dropouts (visual.dropout_vio_*) ---
    void dropout_remember_scan(const PointCloudXYZI::Ptr &cloud_sonar, double stamp)
    {
        if (!cloud_sonar || cloud_sonar->empty()) return;
        const auto s = kf.get_x();
        PointCloudXYZI::Ptr world(new PointCloudXYZI());
        world->resize(cloud_sonar->size());
        for (std::size_t i = 0; i < cloud_sonar->size(); ++i)
        {
            const auto &pi = cloud_sonar->points[i];
            const V3D pw = s.rot * (s.offset_R_L_I * V3D(pi.x, pi.y, pi.z) + s.offset_T_L_I) + s.pos;
            world->points[i] = pi;
            world->points[i].x = pw.x(); world->points[i].y = pw.y(); world->points[i].z = pw.z();
        }
        dropout_depth_world.emplace_back(stamp, world);
        while (static_cast<int>(dropout_depth_world.size()) > std::max(1, dropout_vio_keep_scans))
            dropout_depth_world.pop_front();
    }

    /// Kept scans re-expressed in the CURRENT sonar frame (what VisualFusion::set_depth_cloud expects).
    PointCloudXYZI::Ptr dropout_depth_cloud(double now)
    {
        const auto s = kf.get_x();
        const M3D R_wb = s.rot.toRotationMatrix();
        const M3D R_LI = s.offset_R_L_I.toRotationMatrix();
        const V3D T_LI = s.offset_T_L_I;
        PointCloudXYZI::Ptr out(new PointCloudXYZI());
        for (const auto &entry : dropout_depth_world)
        {
            if (now - entry.first > dropout_vio_max_depth_age) continue;
            for (const auto &pw : entry.second->points)
            {
                const V3D p_l = R_LI.transpose() * (R_wb.transpose() * (V3D(pw.x, pw.y, pw.z) - s.pos) - T_LI);
                PointType q = pw;
                q.x = p_l.x(); q.y = p_l.y(); q.z = p_l.z();
                out->push_back(q);
            }
        }
        return out;
    }

    /// One camera update in an IMU-only packet of a sonar gap: the scan path's measurement/update sequence
    /// (same gate, same update, same gyro-bias freeze, same clone), with depth from the kept scans.
    bool dropout_visual_step()
    {
        if (!visual_fusion_.enabled() || dropout_depth_world.empty()) return false;
        const PointCloudXYZI::Ptr depth = dropout_depth_cloud(Measures.lidar_end_time);
        if (!depth || depth->empty()) return false;
        visual_fusion_.set_depth_cloud(depth, Measures.lidar_end_time);
        visual_fusion_.set_gap_active(true);
        visual_fusion_.push_imu(Measures.imu);
        visual_fusion_.take_measurement(Measures.lidar_end_time, kf, *this);
        const V3D raw_gyro = Measures.imu.empty() ? V3D::Zero()
            : V3D(Measures.imu.back()->angular_velocity.x, Measures.imu.back()->angular_velocity.y,
                  Measures.imu.back()->angular_velocity.z);
        Eigen::VectorXd visual_residual;
        Eigen::MatrixXd visual_H, visual_R;
        const bool visual_ok = visual_fusion_.reprojection_mode()
            ? visual_fusion_.build_reprojection_update(kf, visual_residual, visual_H, visual_R)
            : visual_fusion_.build_update(kf.get_x(), raw_gyro, visual_residual, visual_H, visual_R);
        if (visual_ok)
        {
            if (reproj_freeze_bg_ && visual_fusion_.reprojection_mode())
                aux_fusion_.apply_external_update(visual_residual, visual_H, visual_R, kf, 15, 3);  // bg rows
            else
                aux_fusion_.apply_external_update(visual_residual, visual_H, visual_R, kf);
        }
        visual_fusion_.clear_measurement();
#ifdef UWFL_HAS_CLONE_STATE
        visual_fusion_.clone_state(kf);
#endif
        update_state_outputs();
        return visual_ok;
    }

    void map_save_callback(std_srvs::srv::Trigger::Request::ConstSharedPtr req, std_srvs::srv::Trigger::Response::SharedPtr res)
    {
        try
        {
            // Persist exactly the same one-point-per-display-voxel geometry
            // used by /uwfl2/corrected_map.  The old implementation wrote the
            // dense corrected snapshot, so the saved PCD did not match RViz.
            const PointCloudXYZI snapshot = corrected_map_display_snapshot();
            if (snapshot.empty())
            {
                res->success = false;
                res->message = "Map is empty; no PCD was written.";
            }
            else
            {
                const auto saved_path = save_to_pcd(snapshot);
                res->success = true;
                res->message = "RViz corrected map saved to " + saved_path + " with " +
                               std::to_string(snapshot.size()) + " points.";
                RCLCPP_INFO(this->get_logger(), "%s", res->message.c_str());
            }
        }
        catch (const std::exception &error)
        {
            res->success = false;
            res->message = std::string("Map save failed: ") + error.what();
        }
    }

    using MappingScan = uwfl2::loop_closure::MappingScan;
    using MappingScanVector =
        std::vector<MappingScan, Eigen::aligned_allocator<MappingScan>>;
    using MappingScanQueue =
        std::deque<MappingScan, Eigen::aligned_allocator<MappingScan>>;

    static void append_mapping_scans(PointCloudXYZI &cloud,
                                     const MappingScanVector &scans)
    {
        std::size_t additional_points = 0;
        for (const MappingScan &scan : scans)
        {
            if (scan.points_world)
            {
                additional_points += scan.points_world->size();
            }
        }
        const std::size_t required_capacity =
            cloud.points.size() + additional_points;
        if (required_capacity > cloud.points.capacity())
        {
            const std::size_t geometric_capacity =
                cloud.points.capacity() > 0U
                    ? cloud.points.capacity() + cloud.points.capacity() / 2U
                    : 1024U;
            cloud.points.reserve(
                std::max(required_capacity, geometric_capacity));
        }
        for (const MappingScan &scan : scans)
        {
            if (!scan.points_world)
            {
                continue;
            }
            for (const auto &point : *scan.points_world)
            {
                PointType converted;
                converted.x = point.x;
                converted.y = point.y;
                converted.z = point.z;
                converted.intensity = point.intensity;
                converted.normal_x = converted.normal_y = converted.normal_z = 0.0F;
                converted.curvature = 0.0F;
                cloud.points.push_back(converted);
            }
        }
        cloud.width = static_cast<std::uint32_t>(cloud.size());
        cloud.height = 1;
        cloud.is_dense = false;
    }

    visualization_msgs::msg::Marker mapping_points_marker(
        const PointCloudXYZI &cloud, std::int32_t id,
        const builtin_interfaces::msg::Time &stamp) const
    {
        visualization_msgs::msg::Marker marker;
        marker.header.frame_id = "camera_init";
        marker.header.stamp = stamp;
        marker.ns = "uwfl2_corrected_map";
        marker.id = id;
        marker.type = visualization_msgs::msg::Marker::SPHERE_LIST;
        marker.action = visualization_msgs::msg::Marker::ADD;
        marker.pose.orientation.w = 1.0;
        // A zero lifetime keeps every accumulated map chunk until an explicit
        // loop-correction resynchronization replaces the complete map.
        marker.lifetime = rclcpp::Duration::from_seconds(0.0);
        marker.scale.x = corrected_map_point_size_;
        marker.scale.y = corrected_map_point_size_;
        marker.scale.z = corrected_map_point_size_;
        marker.points.reserve(cloud.size());
        marker.colors.reserve(cloud.size());
        for (const PointType &point : cloud.points)
        {
            geometry_msgs::msg::Point output;
            output.x = point.x;
            output.y = point.y;
            output.z = point.z;
            marker.points.push_back(output);

            const float z_normalized = std::clamp(
                static_cast<float>((point.z + 5.0) / 10.0), 0.0F, 1.0F);
            std_msgs::msg::ColorRGBA color;
            color.r = std::clamp(1.5F - std::abs(4.0F * z_normalized - 3.0F),
                                 0.0F, 1.0F);
            color.g = std::clamp(1.5F - std::abs(4.0F * z_normalized - 2.0F),
                                 0.0F, 1.0F);
            color.b = std::clamp(1.5F - std::abs(4.0F * z_normalized - 1.0F),
                                 0.0F, 1.0F);
            color.a = 1.0F;
            marker.colors.push_back(color);
        }
        return marker;
    }

    PointCloudXYZI select_new_corrected_map_display_points(
        const PointCloudXYZI &cloud, bool reset)
    {
        if (reset)
        {
            corrected_map_display_voxels_.clear();
        }

        PointCloudXYZI selected;
        selected.reserve(cloud.size());
        for (const PointType &point : cloud.points)
        {
            if (corrected_map_display_voxels_.insert(
                    point.x, point.y, point.z))
            {
                selected.push_back(point);
            }
        }
        selected.width = static_cast<std::uint32_t>(selected.size());
        selected.height = 1;
        selected.is_dense = false;
        return selected;
    }

    PointCloudXYZI corrected_map_display_snapshot() const
    {
        const PointCloudXYZI corrected = corrected_mapping_snapshot();
        uwfl2::CorrectedMapDisplayVoxels voxels(corrected_map_voxel_size_);
        PointCloudXYZI display;
        display.reserve(corrected.size());
        for (const PointType &point : corrected.points)
        {
            if (voxels.insert(point.x, point.y, point.z))
            {
                display.push_back(point);
            }
        }
        display.width = static_cast<std::uint32_t>(display.size());
        display.height = 1;
        display.is_dense = false;
        return display;
    }

    void enqueue_mapping_scan_for_visualization(const MappingScan &scan)
    {
        if (!corrected_map_publish_enabled_ || !pubCorrectedMap_ ||
            !scan.points_world ||
            (pubCorrectedMap_->get_subscription_count() == 0 &&
             pubCorrectedMap_->get_intra_process_subscription_count() == 0))
        {
            return;
        }

        std::lock_guard<std::mutex> lock(corrected_map_queue_mutex_);
        latest_corrected_map_sensor_time_ =
            std::max(latest_corrected_map_sensor_time_, scan.timestamp);
        if (corrected_map_queue_.size() >= 256U)
        {
            corrected_map_queue_.clear();
            corrected_map_publish_requested_.store(true);
        }
        corrected_map_queue_.push_back(scan);
    }

    void enqueue_recent_cloud_scan(const MappingScan &scan)
    {
        if (!recent_cloud_publish_enabled_ || !scan.points_world ||
            !std::isfinite(scan.timestamp))
        {
            return;
        }

        std::lock_guard<std::mutex> lock(recent_cloud_mutex_);
        // A rosbag restart or seek can move sensor time backwards. Never mix
        // points from two different passes through the bag.
        if (!recent_cloud_scans_.empty() &&
            scan.timestamp < recent_cloud_scans_.back().timestamp)
        {
            recent_cloud_scans_.clear();
        }
        recent_cloud_scans_.push_back(scan);
        const double oldest_allowed =
            scan.timestamp - recent_cloud_window_seconds_;
        while (!recent_cloud_scans_.empty() &&
               recent_cloud_scans_.front().timestamp < oldest_allowed)
        {
            recent_cloud_scans_.pop_front();
        }
    }

    void publish_recent_cloud()
    {
        if (!recent_cloud_pub_ ||
            (recent_cloud_pub_->get_subscription_count() == 0 &&
             recent_cloud_pub_->get_intra_process_subscription_count() == 0))
        {
            return;
        }

        MappingScanQueue scans;
        double newest_timestamp = 0.0;
        {
            std::lock_guard<std::mutex> lock(recent_cloud_mutex_);
            if (recent_cloud_scans_.empty())
            {
                return;
            }
            newest_timestamp = recent_cloud_scans_.back().timestamp;
            const double oldest_allowed =
                newest_timestamp - recent_cloud_window_seconds_;
            while (!recent_cloud_scans_.empty() &&
                   recent_cloud_scans_.front().timestamp < oldest_allowed)
            {
                recent_cloud_scans_.pop_front();
            }
            scans = recent_cloud_scans_;
        }

        PointCloudXYZI combined;
        std::size_t point_count = 0U;
        for (const MappingScan &scan : scans)
        {
            if (scan.points_world)
            {
                point_count += scan.points_world->size();
            }
        }
        combined.reserve(point_count);
        for (const MappingScan &scan : scans)
        {
            if (!scan.points_world)
            {
                continue;
            }
            for (const auto &source : *scan.points_world)
            {
                if (!std::isfinite(source.x) || !std::isfinite(source.y) ||
                    !std::isfinite(source.z))
                {
                    continue;
                }
                PointType point;
                point.x = source.x;
                point.y = source.y;
                point.z = source.z;
                point.intensity = source.intensity;
                point.normal_x = point.normal_y = point.normal_z = 0.0F;
                point.curvature = 0.0F;
                combined.push_back(point);
            }
        }
        combined.width = static_cast<std::uint32_t>(combined.size());
        combined.height = 1;
        combined.is_dense = false;

        PointCloudXYZI output;
        if (recent_cloud_voxel_size_ > 0.0 && !combined.empty())
        {
            pcl::VoxelGrid<PointType> filter;
            const float leaf = static_cast<float>(recent_cloud_voxel_size_);
            filter.setLeafSize(leaf, leaf, leaf);
            filter.setInputCloud(combined.makeShared());
            filter.filter(output);
        }
        else
        {
            output = std::move(combined);
        }

        sensor_msgs::msg::PointCloud2 message;
        pcl::toROSMsg(output, message);
        message.header.frame_id = "camera_init";
        message.header.stamp = rclcpp::Time(
            static_cast<std::int64_t>(std::llround(newest_timestamp * 1e9)),
            RCL_ROS_TIME);
        recent_cloud_pub_->publish(message);
    }

    void append_mapping_scan_display_points(
        const MappingScan &scan, PointCloudXYZI &display_cloud)
    {
        if (!scan.points_world)
        {
            return;
        }

        display_cloud.reserve(
            display_cloud.size() + scan.points_world->size());
        for (const auto &point : *scan.points_world)
        {
            if (!corrected_map_display_voxels_.insert(
                    point.x, point.y, point.z))
            {
                continue;
            }
            PointType converted;
            converted.x = point.x;
            converted.y = point.y;
            converted.z = point.z;
            converted.intensity = point.intensity;
            converted.normal_x = converted.normal_y = converted.normal_z = 0.0F;
            converted.curvature = 0.0F;
            display_cloud.push_back(converted);
        }
    }

    void accumulate_mapping_output(double timestamp)
    {
        // Retain history for on-demand map saving even when display and LC are off.
        if (!feats_undistort || feats_undistort->empty())
        {
            return;
        }

        PointCloudXYZI::Ptr dense_cloud(new PointCloudXYZI());
        dense_cloud->reserve(feats_undistort->size());
        auto dense_covariances = std::make_shared<std::vector<M3D>>();
        const auto &scan_covariances = p_imu->ScanMeasurementCovariances();
        const M3D sonar_rotation = state_point.rot.toRotationMatrix() * state_point.offset_R_L_I.toRotationMatrix();
        for (std::size_t i = 0; i < feats_undistort->size(); ++i)
        {
            const PointType &point_body = feats_undistort->points[i];
            if (sonar_adaptive_registration)
            {
                const auto cell = uwfl2::SonarVoxelCell(V3D(point_body.x, point_body.y, point_body.z), sonar_registration_leaf);
                if (!cell || sonar_accepted_cells.count(*cell) == 0) continue;
            }
            PointType point_world;
            RGBpointBodyToWorld(&point_body, &point_world);
            if (std::isfinite(point_world.x) && std::isfinite(point_world.y) &&
                std::isfinite(point_world.z))
            {
                dense_cloud->push_back(point_world);
                if (sonar_adaptive_registration)
                    dense_covariances->push_back(sonar_rotation * scan_covariances.at(i) * sonar_rotation.transpose());
            }
        }
        if (dense_cloud->empty())
        {
            return;
        }
        dense_cloud->width = static_cast<std::uint32_t>(dense_cloud->size());
        dense_cloud->height = 1;
        dense_cloud->is_dense = false;

        PointCloudXYZI compact_cloud;
        pcl::VoxelGrid<PointType> compact_filter;
        const float compact_leaf = static_cast<float>(filter_size_map_min);
        compact_filter.setLeafSize(compact_leaf, compact_leaf, compact_leaf);
        compact_filter.setInputCloud(dense_cloud);
        if (!sonar_adaptive_registration) compact_filter.filter(compact_cloud);
        auto compact_covariances = std::make_shared<std::vector<M3D>>();
        if (sonar_adaptive_registration)
        {
            std::vector<uwfl2::SonarReferencePoint> references;
            for (std::size_t i = 0; i < dense_cloud->size(); ++i)
            {
                const auto &point = dense_cloud->points[i];
                references.push_back({V3D(point.x, point.y, point.z), (*dense_covariances)[i]});
            }
            const auto compact = uwfl2::VoxelizeSonarPoints(references, filter_size_map_min, 100000);
            if (!compact.complete) throw std::runtime_error("Cannot preserve compact scan covariance");
            compact_cloud.clear();
            for (const auto &reference : compact.points)
            {
                PointType point;
                point.x = reference.position.x(); point.y = reference.position.y(); point.z = reference.position.z();
                compact_cloud.push_back(point);
                compact_covariances->push_back(reference.covariance);
            }
        }

        const auto copy_points = [](const PointCloudXYZI &cloud) {
            auto points =
                std::make_shared<std::vector<uwfl2::loop_closure::PointXYZI>>();
            points->reserve(cloud.size());
            for (const PointType &point : cloud.points)
            {
                points->push_back(
                    {point.x, point.y, point.z, point.intensity});
            }
            return points;
        };

        MappingScan scan;
        scan.timestamp = timestamp;
        scan.T_local_vehicle.rotation = Eigen::Quaterniond(
            state_point.rot.toRotationMatrix()).normalized();
        scan.T_local_vehicle.translation = state_point.pos;
        scan.points_world = copy_points(*dense_cloud);
        scan.compact_points_world = copy_points(compact_cloud);
        if (sonar_adaptive_registration)
        {
            scan.measurement_covariances_world = dense_covariances;
            scan.compact_measurement_covariances_world = compact_covariances;
        }
        {
            std::lock_guard<std::mutex> lock(mapping_output_mutex);
            // Keep scan-owned dense storage until a save or loop correction
            // needs one contiguous PCL cloud. Appending every scan directly to
            // a growing vector repeatedly copied the full mission map.
            pending_mapping_scans_.push_back(scan);
        }
        enqueue_recent_cloud_scan(scan);
        enqueue_mapping_scan_for_visualization(scan);
    }

    MappingScanVector pending_mapping_scans() const
    {
        std::lock_guard<std::mutex> lock(mapping_output_mutex);
        return pending_mapping_scans_;
    }

    PointCloudXYZI corrected_mapping_snapshot() const
    {
        PointCloudXYZI snapshot;
        MappingScanVector pending;
        {
            std::lock_guard<std::mutex> lock(mapping_output_mutex);
            snapshot = *pcl_wait_pub;
            pending = pending_mapping_scans_;
        }
        append_mapping_scans(snapshot, pending);
        return snapshot;
    }

    void commit_mapping_submap(const MappingScanVector &scans)
    {
        if (scans.empty())
        {
            return;
        }
        std::lock_guard<std::mutex> lock(mapping_output_mutex);
        append_mapping_scans(*pcl_wait_pub, scans);
        pending_mapping_scans_.clear();
    }

private:
    struct CorrectedMappingOutput
    {
        PointCloudXYZI::Ptr cloud;
        MappingScanVector pending_scans;
    };

    CorrectedMappingOutput prepare_corrected_mapping_output(
        const uwfl2::loop_closure::ShadowMapResult &shadow_map,
        const uwfl2::loop_closure::PoseGraphSnapshot &live_graph,
        const uwfl2::loop_closure::Pose3d &latest_correction) const
    {
        CorrectedMappingOutput output;
        if (!shadow_map.corrected_history_points)
        {
            return output;
        }

        output.cloud = std::make_shared<PointCloudXYZI>();
        output.cloud->points.reserve(
            shadow_map.corrected_history_points->size());
        for (const auto &point : *shadow_map.corrected_history_points)
        {
            PointType converted;
            converted.x = point.x;
            converted.y = point.y;
            converted.z = point.z;
            converted.intensity = point.intensity;
            converted.normal_x = converted.normal_y = converted.normal_z = 0.0F;
            converted.curvature = 0.0F;
            output.cloud->points.push_back(converted);
        }

        // The shadow map intentionally belongs to the graph snapshot that was
        // evaluated when the transaction started.  Preserve every keyframe
        // appended since then.  These tail scans have not seen a loop factor,
        // so the registration's latest rigid correction is the best bounded
        // transform available until the asynchronous history rebuild runs.
        const auto append_corrected_points = [&](const auto &source) {
            if (!source)
            {
                return;
            }
            for (const auto &point : *source)
            {
                const Eigen::Vector3d corrected =
                    latest_correction.rotation *
                        Eigen::Vector3d(point.x, point.y, point.z) +
                    latest_correction.translation;
                if (!corrected.allFinite())
                {
                    continue;
                }
                PointType converted;
                converted.x = static_cast<float>(corrected.x());
                converted.y = static_cast<float>(corrected.y());
                converted.z = static_cast<float>(corrected.z());
                converted.intensity = point.intensity;
                converted.normal_x = converted.normal_y = converted.normal_z =
                    0.0F;
                converted.curvature = 0.0F;
                output.cloud->points.push_back(converted);
            }
        };
        for (std::size_t index = shadow_map.graph_node_count;
             index < live_graph.keyframes.size(); ++index)
        {
            for (const MappingScan &scan :
                 live_graph.keyframes[index].map_scans_world)
            {
                append_corrected_points(scan.points_world);
            }
        }

        const auto pending = pending_mapping_scans();
        output.pending_scans.reserve(pending.size());
        for (const MappingScan &scan : pending)
        {
            if (!scan.points_world)
            {
                continue;
            }
            const auto transform_points = [&](const auto &source) {
                if (!source)
                {
                    return std::shared_ptr<const std::vector<
                        uwfl2::loop_closure::PointXYZI>>{};
                }
                auto corrected_points = std::make_shared<std::vector<
                    uwfl2::loop_closure::PointXYZI>>();
                corrected_points->reserve(source->size());
                for (const auto &point : *source)
                {
                    const Eigen::Vector3d corrected =
                        latest_correction.rotation *
                            Eigen::Vector3d(point.x, point.y, point.z) +
                        latest_correction.translation;
                    if (corrected.allFinite())
                    {
                        corrected_points->push_back(
                            {static_cast<float>(corrected.x()),
                             static_cast<float>(corrected.y()),
                             static_cast<float>(corrected.z()),
                             point.intensity});
                    }
                }
                return std::shared_ptr<const std::vector<
                    uwfl2::loop_closure::PointXYZI>>(corrected_points);
            };
            MappingScan corrected_scan = scan;
            corrected_scan.T_local_vehicle = uwfl2::loop_closure::compose(
                latest_correction, scan.T_local_vehicle);
            corrected_scan.points_world = transform_points(scan.points_world);
            corrected_scan.compact_points_world =
                transform_points(scan.compact_points_world);
            const auto transform_covariances = [&](const auto &source) {
                if (!source) return std::shared_ptr<const std::vector<M3D>>{};
                auto covariances = std::make_shared<std::vector<M3D>>();
                const M3D rotation = latest_correction.rotation.toRotationMatrix();
                for (const auto &covariance : *source)
                    covariances->push_back(rotation * covariance * rotation.transpose());
                return std::shared_ptr<const std::vector<M3D>>(covariances);
            };
            corrected_scan.measurement_covariances_world = transform_covariances(scan.measurement_covariances_world);
            corrected_scan.compact_measurement_covariances_world = transform_covariances(scan.compact_measurement_covariances_world);
            output.pending_scans.push_back(std::move(corrected_scan));
        }
        output.cloud->width =
            static_cast<std::uint32_t>(output.cloud->points.size());
        output.cloud->height = 1;
        output.cloud->is_dense = false;
        return output;
    }

    void try_commit_loop_correction()
    {
        if (!loop_closure_)
        {
            return;
        }
        const auto candidate = loop_closure_->take_pending_correction();
        if (!candidate)
        {
            return;
        }
        const auto commit_started = std::chrono::steady_clock::now();
        const auto elapsed_ms = [&]() {
            return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - commit_started)
                .count();
        };
        const auto reject = [&](const std::string &reason) {
            loop_closure_->notify_correction_result(
                false, elapsed_ms(), reason);
        };
        if (!candidate->shadow_map || !candidate->registration ||
            !candidate->scan || !candidate->shadow_map->valid ||
            !candidate->registration->valid || !candidate->shadow_map->tree ||
            candidate->registration->scan_generation !=
                candidate->scan->scan_generation)
        {
            reject("invalid_pending_correction");
            return;
        }

        if (!candidate->transaction ||
            candidate->shadow_map->transaction_id !=
                candidate->transaction->id)
        {
            reject("missing_or_mismatched_loop_transaction");
            return;
        }

        const auto &registration = *candidate->registration;
        const auto correction = uwfl2::loop_closure::compose(
            registration.T_local_vehicle_registered,
            uwfl2::loop_closure::inverse(registration.T_local_vehicle_raw));
        if (!correction.finite())
        {
            reject("nonfinite_registration_correction");
            return;
        }

        auto original_state = kf.get_x();
        state_ikfom corrected_state = original_state;
        const Eigen::Matrix3d correction_rotation =
            correction.rotation.toRotationMatrix();
        corrected_state.pos =
            correction_rotation * corrected_state.pos + correction.translation;
        corrected_state.rot = SO3(
            correction_rotation * corrected_state.rot.toRotationMatrix());
        corrected_state.vel = correction_rotation * corrected_state.vel;
        // A pose correction within a leveled world leaves physical Up fixed.
        // An arbitrary local gauge still transports its estimated gravity.
        const bool fixed_gravity = p_imu->HasFixedGravityDirection();
        if (!fixed_gravity)
            corrected_state.grav = SO3(correction_rotation) * original_state.grav;
        const bool protected_states_unchanged =
            corrected_state.offset_R_L_I.toRotationMatrix().isApprox(
                original_state.offset_R_L_I.toRotationMatrix(), 0.0) &&
            corrected_state.offset_T_L_I.isApprox(original_state.offset_T_L_I, 0.0) &&
            corrected_state.bg.isApprox(original_state.bg, 0.0) &&
            corrected_state.ba.isApprox(original_state.ba, 0.0) &&
            corrected_state.b_dvl.isApprox(original_state.b_dvl, 0.0) &&
            corrected_state.b_pressure.isApprox(original_state.b_pressure, 0.0);
        if (!protected_states_unchanged)
        {
            reject("protected_filter_state_changed");
            return;
        }

        uwfl2::loop_closure::Matrix6d correction_covariance =
            registration.covariance +
            registration.graph_anchor_covariance_position_rotation;
        correction_covariance =
            0.5 * (correction_covariance + correction_covariance.transpose());
        Eigen::Matrix<double, 2, 3> corrected_gravity_chart;
        Eigen::Matrix<double, 3, 2> original_gravity_tangent;
        Eigen::Matrix<double, 2, 1> zero_gravity_delta =
            Eigen::Matrix<double, 2, 1>::Zero();
        corrected_state.S2_Nx_yy(corrected_gravity_chart, 21);
        original_state.S2_Mx(original_gravity_tangent, zero_gravity_delta, 21);
        Eigen::Matrix2d gravity_tangent_transport = Eigen::Matrix2d::Identity();
        if (!fixed_gravity)
            gravity_tangent_transport = corrected_gravity_chart * correction_rotation *
                                        original_gravity_tangent;
        const auto transported_covariance =
            uwfl2::loop_closure::transport_uwfl2_covariance(
                kf.get_P(), correction_rotation,
                gravity_tangent_transport);
        const auto corrected_covariance =
            uwfl2::loop_closure::apply_pose_covariance_update(
                transported_covariance, correction_covariance);
        if (!corrected_state.pos.allFinite() ||
            !corrected_state.vel.allFinite() ||
            !corrected_state.rot.toRotationMatrix().allFinite() ||
            !uwfl2::loop_closure::covariance27_is_valid(corrected_covariance))
        {
            reject("invalid_corrected_state_or_covariance");
            return;
        }

        PointVector registered_scan;
        registered_scan.reserve(candidate->scan->sonar_points->size());
        const auto T_local_sonar = uwfl2::loop_closure::compose(
            registration.T_local_vehicle_registered,
            candidate->scan->T_vehicle_sonar);
        for (const auto &point : *candidate->scan->sonar_points)
        {
            const Eigen::Vector3d world =
                T_local_sonar.rotation * Eigen::Vector3d(point.x, point.y, point.z) +
                T_local_sonar.translation;
            if (!world.allFinite())
            {
                continue;
            }
            PointType transformed;
            transformed.x = static_cast<float>(world.x());
            transformed.y = static_cast<float>(world.y());
            transformed.z = static_cast<float>(world.z());
            transformed.intensity = point.intensity;
            registered_scan.push_back(transformed);
        }
        if (registered_scan.empty())
        {
            reject("registered_scan_empty");
            return;
        }

        const CorrectedMappingOutput corrected_mapping_output =
            prepare_corrected_mapping_output(
                *candidate->shadow_map, loop_closure_->graph_snapshot(),
                correction);

        const auto old_state = kf.get_x();
        const auto old_covariance = kf.get_P();
        const auto old_tree = ikdtree;
        const BoxPointType old_bounds = LocalMap_Points;
        const bool old_initialized = Localmap_Initialized;
        const std::uint64_t old_generation = active_tree_generation_;
        auto replacement_uncertainty = uwfl2::SonarMapUncertainty(sonar_map_point_budget);
        std::unique_ptr<uwfl2::SonarRegistrationView> replacement_view;
        try
        {
            auto replacement_tree = candidate->shadow_map->tree;
            const auto live_graph = loop_closure_->graph_snapshot();
            if (candidate->shadow_map->graph_node_count >
                live_graph.keyframes.size())
            {
                reject("shadow_graph_node_count_ahead_of_live_graph");
                return;
            }

            PointVector tail_points;
            std::vector<uwfl2::SonarReferencePoint> tail_sources;
            const M3D tail_rotation = correction.rotation.toRotationMatrix();
            const auto append_tail_scan = [&](const MappingScan &scan) {
                if (!scan.compact_points_world)
                {
                    return true;
                }
                const auto &points = *scan.compact_points_world;
                const auto &covariances =
                    scan.compact_measurement_covariances_world;
                if (sonar_adaptive_registration &&
                    (!covariances || covariances->size() != points.size()))
                {
                    return false;
                }
                for (std::size_t index = 0; index < points.size(); ++index)
                {
                    const auto &point = points[index];
                    const V3D corrected =
                        tail_rotation * V3D(point.x, point.y, point.z) +
                        correction.translation;
                    if (!corrected.allFinite())
                    {
                        continue;
                    }
                    PointType transformed;
                    transformed.x = static_cast<float>(corrected.x());
                    transformed.y = static_cast<float>(corrected.y());
                    transformed.z = static_cast<float>(corrected.z());
                    transformed.intensity = point.intensity;
                    tail_points.push_back(transformed);
                    if (sonar_adaptive_registration)
                    {
                        tail_sources.push_back(
                            {corrected,
                             tail_rotation * covariances->at(index) *
                                 tail_rotation.transpose()});
                    }
                }
                return true;
            };
            for (std::size_t index = candidate->shadow_map->graph_node_count;
                 index < live_graph.keyframes.size(); ++index)
            {
                for (const MappingScan &scan :
                     live_graph.keyframes[index].map_scans_world)
                {
                    if (!append_tail_scan(scan))
                    {
                        reject("adaptive_tail_covariance_size_mismatch");
                        return;
                    }
                }
            }
            for (const MappingScan &scan : pending_mapping_scans())
            {
                if (!append_tail_scan(scan))
                {
                    reject("adaptive_pending_covariance_size_mismatch");
                    return;
                }
            }
            if (sonar_adaptive_registration)
            {
                const auto &points = candidate->shadow_map->covariance_points;
                const auto &covariances = candidate->shadow_map->measurement_covariances;
                if (!points || !covariances || points->size() != covariances->size() ||
                    latest_loop_sonar_points_.size() != registered_scan.size())
                {
                    reject("adaptive_registration_input_size_mismatch");
                    return;
                }
                std::vector<uwfl2::SonarReferencePoint> sources;
                sources.reserve(points->size() + registered_scan.size());
                for (std::size_t i = 0; i < points->size(); ++i)
                    sources.push_back({V3D((*points)[i].x, (*points)[i].y, (*points)[i].z), (*covariances)[i]});
                sources.insert(sources.end(), tail_sources.begin(),
                               tail_sources.end());
                const M3D rotation = T_local_sonar.rotation.toRotationMatrix();
                for (std::size_t i = 0; i < registered_scan.size(); ++i)
                {
                    const auto &raw = candidate->scan->sonar_points->at(i);
                    if (!latest_loop_sonar_points_[i].position.isApprox(V3D(raw.x, raw.y, raw.z), 0))
                    {
                        reject("adaptive_registration_scan_point_mismatch");
                        return;
                    }
                    sources.push_back({V3D(registered_scan[i].x, registered_scan[i].y, registered_scan[i].z),
                        rotation * latest_loop_sonar_points_[i].covariance * rotation.transpose()});
                }
                if (!replacement_uncertainty.Record(sources))
                {
                    reject("adaptive_uncertainty_record_failed");
                    return;
                }
            }
            if (!tail_points.empty())
            {
                replacement_tree->Add_Points(tail_points, true);
            }
            replacement_tree->Add_Points(registered_scan, true);
            if (sonar_adaptive_registration)
            {
                PointVector points;
                if (!replacement_tree->Snapshot_Points(points, sonar_map_point_budget))
                {
                    reject("replacement_tree_snapshot_failed");
                    return;
                }
                std::vector<V3D> positions;
                for (const auto &point : points) positions.emplace_back(point.x, point.y, point.z);
                const auto references = replacement_uncertainty.Select(positions);
                replacement_view = std::make_unique<uwfl2::SonarRegistrationView>(2.0, sonar_map_point_budget, 4096);
                if (!references || !replacement_view->Replace(sonar_registration_generation + 1, *references))
                {
                    reject("replacement_registration_view_failed");
                    return;
                }
            }
            const auto committed =
                loop_closure_->commit_loop_candidate(candidate->transaction);
            if (!committed.candidate.evaluation.accepted)
            {
                reject("graph_commit_rejected:" +
                       committed.candidate.evaluation.reason);
                return;
            }
            // lasermap_fov_segment() assumes LocalMap_Points is the configured
            // cube, not the tight bounds of the points currently in the IKD
            // tree.  Supplying tree_range() makes every face look close and
            // causes its next deletion pass to erase nearly the entire
            // replacement map.
            BoxPointType replacement_bounds;
            const V3D corrected_sonar_position =
                corrected_state.pos +
                corrected_state.rot * corrected_state.offset_T_L_I;
            for (int axis = 0; axis < 3; ++axis)
            {
                replacement_bounds.vertex_min[axis] =
                    corrected_sonar_position(axis) - cube_len / 2.0;
                replacement_bounds.vertex_max[axis] =
                    corrected_sonar_position(axis) + cube_len / 2.0;
            }
            auto mutable_covariance = corrected_covariance;
            kf.change_x(corrected_state);
            kf.change_P(mutable_covariance);
            ikdtree = std::move(replacement_tree);
            LocalMap_Points = replacement_bounds;
            Localmap_Initialized = true;
            active_tree_generation_ =
                std::max(old_generation + 1,
                         candidate->shadow_map->shadow_tree_generation);
            loop_closure_->notify_active_tree_generation(active_tree_generation_);
            state_point = kf.get_x();
            pos_lid = state_point.pos +
                      state_point.rot * state_point.offset_T_L_I;
            position_last = state_point.pos;
            loop_closure_->notify_correction_result(
                true, elapsed_ms(), {}, correction);
            // Unregistered display geometry is not graph-corrected history.
            // Clear it after the atomic transaction, never reinterpret its anchors.
            provisional_map_reset_requested_ = true;
            // Recent scans are expressed in the old camera_init solution. A
            // pose-graph correction can be non-rigid across their keyframes,
            // so clearing is safer than publishing mixed coordinate solutions.
            // New registered scans immediately refill the configured window.
            {
                std::lock_guard<std::mutex> lock(recent_cloud_mutex_);
                recent_cloud_scans_.clear();
            }
            const auto &loop_evaluation = committed.candidate.evaluation;
            RCLCPP_INFO(
                this->get_logger(),
                "LC committed: %lu -> %lu.",
                static_cast<unsigned long>(loop_evaluation.source_id),
                static_cast<unsigned long>(loop_evaluation.target_id));
            if (corrected_mapping_output.cloud)
            {
                {
                    std::lock_guard<std::mutex> lock(mapping_output_mutex);
                    pcl_wait_pub = corrected_mapping_output.cloud;
                    pending_mapping_scans_ =
                        corrected_mapping_output.pending_scans;
                }
                {
                    std::lock_guard<std::mutex> lock(corrected_map_queue_mutex_);
                    corrected_map_queue_.clear();
                }
                corrected_map_publish_requested_.store(true);
            }
            // The private 100 Hz predictor must restart from the same corrected
            // state and covariance as the front end after the atomic LC commit.
            std::lock_guard<std::mutex> prediction_lock(
                odometry_prediction_state_mutex_);
            reset_high_rate_odometry_prediction_locked();
            if (sonar_adaptive_registration)
            {
                sonar_map_uncertainty = std::move(replacement_uncertainty);
                sonar_registration_view = std::move(replacement_view);
                ++sonar_registration_generation;
            }
        }
        catch (...)
        {
            auto rollback_state = old_state;
            auto rollback_covariance = old_covariance;
            kf.change_x(rollback_state);
            kf.change_P(rollback_covariance);
            ikdtree = old_tree;
            LocalMap_Points = old_bounds;
            Localmap_Initialized = old_initialized;
            active_tree_generation_ = old_generation;
            state_point = kf.get_x();
            pos_lid = state_point.pos +
                      state_point.rot * state_point.offset_T_L_I;
            std::lock_guard<std::mutex> prediction_lock(
                odometry_prediction_state_mutex_);
            reset_high_rate_odometry_prediction_locked();
            reject("commit_exception_rollback");
        }
    }

    void maybe_publish_corrected_map()
    {
        if (!corrected_map_publish_enabled_ || !pubCorrectedMap_)
        {
            return;
        }
        const std::size_t subscriber_count =
            pubCorrectedMap_->get_subscription_count() +
            pubCorrectedMap_->get_intra_process_subscription_count();
        if (subscriber_count > corrected_map_subscriber_count_)
        {
            corrected_map_publish_requested_.store(true);
        }
        corrected_map_subscriber_count_ = subscriber_count;
        if (subscriber_count == 0)
        {
            std::lock_guard<std::mutex> lock(corrected_map_queue_mutex_);
            corrected_map_queue_.clear();
            return;
        }

        const bool requested = corrected_map_publish_requested_.exchange(false);
        if (requested)
        {
            const PointCloudXYZI snapshot = corrected_mapping_snapshot();
            const PointCloudXYZI display_snapshot =
                select_new_corrected_map_display_points(snapshot, true);
            double snapshot_timestamp = 0.0;
            {
                std::lock_guard<std::mutex> lock(corrected_map_queue_mutex_);
                snapshot_timestamp = latest_corrected_map_sensor_time_;
            }
            next_corrected_map_marker_id_ = 1;
            visualization_msgs::msg::MarkerArray clear_output;
            visualization_msgs::msg::Marker clear;
            clear.header.frame_id = "camera_init";
            if (snapshot_timestamp > 0.0)
            {
                const auto nanoseconds = static_cast<std::int64_t>(
                    std::llround(snapshot_timestamp * 1e9));
                clear.header.stamp = rclcpp::Time(nanoseconds, RCL_ROS_TIME);
            }
            clear.action = visualization_msgs::msg::Marker::DELETEALL;
            clear_output.markers.push_back(clear);
            pubCorrectedMap_->publish(clear_output);

            // A complete 1 mm display map can exceed the practical DDS sample
            // size when encoded as one SPHERE_LIST. Publish bounded reliable
            // chunks instead. Transient history retains the clear + chunks so
            // late RViz/detector subscribers reconstruct the same map.
            constexpr std::size_t maximum_points_per_marker = 250000U;
            std::size_t chunk_count = 0U;
            for (std::size_t begin = 0U; begin < display_snapshot.size();
                 begin += maximum_points_per_marker)
            {
                const std::size_t end = std::min(
                    display_snapshot.size(), begin + maximum_points_per_marker);
                PointCloudXYZI chunk;
                chunk.points.insert(
                    chunk.points.end(), display_snapshot.points.begin() + begin,
                    display_snapshot.points.begin() + end);
                chunk.width = static_cast<std::uint32_t>(chunk.size());
                chunk.height = 1;
                chunk.is_dense = false;
                visualization_msgs::msg::MarkerArray chunk_output;
                chunk_output.markers.push_back(mapping_points_marker(
                    chunk, static_cast<std::int32_t>(chunk_count), clear.header.stamp));
                pubCorrectedMap_->publish(chunk_output);
                ++chunk_count;
            }

            visualization_msgs::msg::MarkerArray complete_output;
            visualization_msgs::msg::Marker complete;
            complete.header = clear.header;
            complete.ns = "uwfl2_corrected_map_resync_complete";
            complete.id = 0;
            complete.action = visualization_msgs::msg::Marker::ADD;
            complete.type = visualization_msgs::msg::Marker::POINTS;
            complete.pose.orientation.w = 1.0;
            complete.scale.x = complete.scale.y = corrected_map_point_size_;
            complete.color.a = 0.0F;
            complete_output.markers.push_back(complete);
            pubCorrectedMap_->publish(complete_output);
            next_corrected_map_marker_id_ = static_cast<std::int32_t>(chunk_count);
            RCLCPP_INFO(
                this->get_logger(),
                "Published corrected-map resynchronization: %zu points in %zu chunks",
                display_snapshot.size(), chunk_count);
            return;
        }

        MappingScanQueue scans;
        {
            std::lock_guard<std::mutex> lock(corrected_map_queue_mutex_);
            scans.swap(corrected_map_queue_);
        }

        // Preserve scan ownership and acquisition time. Merging every scan
        // drained by this wall timer into one marker assigned all points the
        // newest timestamp, making a sensor-time rolling window depend on
        // rosbag rate and CPU scheduling.
        visualization_msgs::msg::MarkerArray output;
        for (const MappingScan &scan : scans)
        {
            PointCloudXYZI display_cloud;
            append_mapping_scan_display_points(scan, display_cloud);
            if (!std::isfinite(scan.timestamp) || scan.timestamp <= 0.0)
            {
                continue;
            }
            display_cloud.width =
                static_cast<std::uint32_t>(display_cloud.size());
            display_cloud.height = 1;
            display_cloud.is_dense = false;
            const auto nanoseconds = static_cast<std::int64_t>(
                std::llround(scan.timestamp * 1e9));
            // Publish an empty ADD marker as a timestamped heartbeat when a
            // scan contributes no new display voxel. RViz is unchanged, while
            // rolling-window consumers can still advance sensor time, expire
            // old points, and distinguish "no new voxel" from stopped input.
            output.markers.push_back(mapping_points_marker(
                display_cloud, next_corrected_map_marker_id_++,
                rclcpp::Time(nanoseconds, RCL_ROS_TIME)));
        }
        if (!output.markers.empty())
        {
            pubCorrectedMap_->publish(output);
        }
    }

    static geometry_msgs::msg::Pose pose_message(
        const uwfl2::loop_closure::Pose3d &pose)
    {
        geometry_msgs::msg::Pose message;
        const auto normalized = pose.normalized();
        message.position.x = normalized.translation.x();
        message.position.y = normalized.translation.y();
        message.position.z = normalized.translation.z();
        message.orientation.w = normalized.rotation.w();
        message.orientation.x = normalized.rotation.x();
        message.orientation.y = normalized.rotation.y();
        message.orientation.z = normalized.rotation.z();
        return message;
    }

    void publish_graph_paths()
    {
        if (!loop_closure_ || !raw_graph_path_pub_ || !optimized_graph_path_pub_)
        {
            return;
        }
        const auto graph = loop_closure_->graph_snapshot();
        nav_msgs::msg::Path raw_path;
        nav_msgs::msg::Path optimized_path;
        raw_path.header.frame_id = "camera_init";
        optimized_path.header.frame_id = "camera_init";
        raw_path.header.stamp = this->get_clock()->now();
        optimized_path.header.stamp = raw_path.header.stamp;
        raw_path.poses.reserve(graph.raw_poses.size());
        optimized_path.poses.reserve(graph.optimized_poses.size());
        for (std::size_t index = 0; index < graph.raw_poses.size(); ++index)
        {
            geometry_msgs::msg::PoseStamped raw;
            geometry_msgs::msg::PoseStamped optimized;
            raw.header.frame_id = raw_path.header.frame_id;
            optimized.header.frame_id = optimized_path.header.frame_id;
            const auto nanoseconds = static_cast<std::int64_t>(
                std::llround(graph.timestamps[index] * 1e9));
            raw.header.stamp = rclcpp::Time(nanoseconds, RCL_ROS_TIME);
            optimized.header.stamp = raw.header.stamp;
            raw.pose = pose_message(graph.raw_poses[index]);
            optimized.pose = pose_message(graph.optimized_poses[index]);
            raw_path.poses.push_back(std::move(raw));
            optimized_path.poses.push_back(std::move(optimized));
        }
        raw_graph_path_pub_->publish(raw_path);
        optimized_graph_path_pub_->publish(optimized_path);
    }

    void maybe_publish_loop_visualization()
    {
        if (!loop_closure_)
        {
            return;
        }
        const auto now = std::chrono::steady_clock::now();
        if (now < next_loop_visualization_publish_)
        {
            return;
        }
        next_loop_visualization_publish_ = now + std::chrono::milliseconds(500);
        const auto stats = loop_closure_->stats();
        publish_loop_diagnostics(stats);
        publish_graph_paths();
        if (!loop_visualization_enabled_ || !loop_markers_pub_)
        {
            return;
        }

        const auto graph = loop_closure_->graph_snapshot();
        const auto events = loop_closure_->visualization_events();
        const auto stamp = this->get_clock()->now();
        visualization_msgs::msg::MarkerArray output;

        visualization_msgs::msg::Marker clear;
        clear.action = visualization_msgs::msg::Marker::DELETEALL;
        output.markers.push_back(clear);

        const auto marker = [&](int id, int type, const std::string &name) {
            visualization_msgs::msg::Marker result;
            result.header.frame_id = "camera_init";
            result.header.stamp = stamp;
            result.ns = name;
            result.id = id;
            result.type = type;
            result.action = visualization_msgs::msg::Marker::ADD;
            result.pose.orientation.w = 1.0;
            return result;
        };
        auto raw_points = marker(1, visualization_msgs::msg::Marker::SPHERE_LIST,
                                 "raw_keyframes");
        raw_points.scale.x = raw_points.scale.y = raw_points.scale.z = 0.45;
        raw_points.color.r = 1.0F;
        raw_points.color.g = 0.55F;
        raw_points.color.a = 0.7F;
        auto optimized_points = marker(
            2, visualization_msgs::msg::Marker::SPHERE_LIST,
            "optimized_keyframes");
        optimized_points.scale.x = optimized_points.scale.y =
            optimized_points.scale.z = 0.55;
        optimized_points.color.g = 1.0F;
        optimized_points.color.b = 0.25F;
        optimized_points.color.a = 0.9F;
        for (std::size_t index = 0; index < graph.raw_poses.size(); ++index)
        {
            geometry_msgs::msg::Point raw;
            raw.x = graph.raw_poses[index].translation.x();
            raw.y = graph.raw_poses[index].translation.y();
            raw.z = graph.raw_poses[index].translation.z();
            raw_points.points.push_back(raw);
            geometry_msgs::msg::Point optimized;
            optimized.x = graph.optimized_poses[index].translation.x();
            optimized.y = graph.optimized_poses[index].translation.y();
            optimized.z = graph.optimized_poses[index].translation.z();
            optimized_points.points.push_back(optimized);
        }
        output.markers.push_back(std::move(raw_points));
        output.markers.push_back(std::move(optimized_points));

        auto proposed = marker(3, visualization_msgs::msg::Marker::LINE_LIST,
                               "proposed_loops");
        auto rejected = marker(4, visualization_msgs::msg::Marker::LINE_LIST,
                               "rejected_loops");
        auto accepted = marker(5, visualization_msgs::msg::Marker::LINE_LIST,
                               "accepted_loops");
        proposed.scale.x = rejected.scale.x = 0.12;
        accepted.scale.x = 0.24;
        proposed.color.r = proposed.color.g = 1.0F;
        proposed.color.a = 0.8F;
        rejected.color.r = 1.0F;
        rejected.color.a = 0.35F;
        accepted.color.g = 1.0F;
        accepted.color.a = 1.0F;
        const auto append_edge = [&](visualization_msgs::msg::Marker &lines,
                                     const auto &event) {
            const auto source = std::find(graph.ids.begin(), graph.ids.end(),
                                          event.source_id);
            const auto target = std::find(graph.ids.begin(), graph.ids.end(),
                                          event.target_id);
            if (source == graph.ids.end() || target == graph.ids.end())
            {
                return;
            }
            for (const auto iterator : {source, target})
            {
                const std::size_t index = static_cast<std::size_t>(
                    std::distance(graph.ids.begin(), iterator));
                geometry_msgs::msg::Point point;
                point.x = graph.optimized_poses[index].translation.x();
                point.y = graph.optimized_poses[index].translation.y();
                point.z = graph.optimized_poses[index].translation.z();
                lines.points.push_back(point);
            }
        };
        for (const auto &event : events)
        {
            append_edge(event.accepted ? accepted
                                       : (event.rejected ? rejected : proposed),
                        event);
        }
        output.markers.push_back(std::move(proposed));
        output.markers.push_back(std::move(rejected));
        output.markers.push_back(std::move(accepted));

        const auto registration = loop_closure_->registration_snapshot();
        if (registration && registration->valid)
        {
            auto correction = marker(6, visualization_msgs::msg::Marker::ARROW,
                                     "state_correction");
            correction.scale.x = 0.18;
            correction.scale.y = 0.42;
            correction.scale.z = 0.50;
            correction.color.r = 0.75F;
            correction.color.b = 1.0F;
            correction.color.a = 1.0F;
            geometry_msgs::msg::Point begin;
            begin.x = registration->T_local_vehicle_raw.translation.x();
            begin.y = registration->T_local_vehicle_raw.translation.y();
            begin.z = registration->T_local_vehicle_raw.translation.z();
            geometry_msgs::msg::Point end;
            end.x = registration->T_local_vehicle_registered.translation.x();
            end.y = registration->T_local_vehicle_registered.translation.y();
            end.z = registration->T_local_vehicle_registered.translation.z();
            correction.points = {begin, end};
            output.markers.push_back(std::move(correction));
        }

        auto status = marker(7, visualization_msgs::msg::Marker::TEXT_VIEW_FACING,
                             "loop_status");
        status.scale.z = 1.2;
        status.color.r = status.color.g = status.color.b = status.color.a = 1.0F;
        if (!graph.optimized_poses.empty())
        {
            status.pose.position.x = graph.optimized_poses.back().translation.x();
            status.pose.position.y = graph.optimized_poses.back().translation.y();
            status.pose.position.z = graph.optimized_poses.back().translation.z() + 2.0;
        }
        status.text = "proposed: " +
                      std::to_string(stats.std_proposed) + " | accepted: " +
                      std::to_string(stats.std_accepted) + " | rejected: " +
                      std::to_string(stats.std_graph_rejected) + " | committed: " +
                      std::to_string(stats.corrections_committed);
        output.markers.push_back(std::move(status));
        loop_markers_pub_->publish(output);
    }

    void publish_loop_diagnostics(
        const uwfl2::loop_closure::LoopClosureStats &stats)
    {
        if (!loop_diagnostics_pub_)
        {
            return;
        }
        diagnostic_msgs::msg::DiagnosticArray message;
        message.header.stamp = this->get_clock()->now();
        diagnostic_msgs::msg::DiagnosticStatus status;
        status.name = "uwfl2/loop_closure";
        status.hardware_id = "uwfl2";
        status.level = diagnostic_msgs::msg::DiagnosticStatus::OK;
        status.message = stats.active_transaction_id == 0
                             ? "idle"
                             : stats.active_transaction_stage;
        const auto add = [&](const std::string &key, const auto &value) {
            diagnostic_msgs::msg::KeyValue item;
            item.key = key;
            item.value = std::to_string(value);
            status.values.push_back(std::move(item));
        };
        const auto add_text = [&](const std::string &key,
                                  const std::string &value) {
            diagnostic_msgs::msg::KeyValue item;
            item.key = key;
            item.value = value;
            status.values.push_back(std::move(item));
        };
        add("transaction_id", stats.active_transaction_id);
        add("source_id", stats.active_transaction_source_id);
        add("target_id", stats.active_transaction_target_id);
        add("transaction_age_ms", stats.active_transaction_age_ms);
        add("graph_queue_depth", stats.graph_queue_depth);
        add("detector_queue_depth", stats.detector_queue_depth);
        add("graph_queue_dropped", stats.dropped);
        add("detector_queue_dropped", stats.detector_dropped);
        add("graph_queue_time_ms_max", stats.graph_queue_time_ms_max);
        add("detector_queue_time_ms_max", stats.detector_queue_time_ms_max);
        add("descriptor_time_ms_max", stats.descriptor_time_ms_max);
        add("search_time_ms_max", stats.search_time_ms_max);
        add("verification_time_ms_max", stats.verification_time_ms_max);
        add("shadow_build_time_ms_max", stats.shadow_build_time_ms_max);
        add("registration_time_ms_max", stats.registration_time_ms_max);
        add("commit_time_ms_max", stats.commit_time_ms_max);
        add("candidate_to_commit_time_ms_last",
            stats.candidate_to_commit_time_ms_last);
        add("candidate_to_commit_time_ms_max",
            stats.candidate_to_commit_time_ms_max);
        add("candidate_accepted", stats.loops_accepted);
        add("candidate_rejected", stats.loops_rejected);
        add("committed", stats.corrections_committed);
        add("commit_rejected", stats.corrections_rejected);
        add("submitted_keyframes", stats.submitted);
        add("processed_keyframes", stats.processed);
        add("std_processed", stats.std_processed);
        add("std_proposed", stats.std_proposed);
        add("std_descriptor_rejected", stats.std_descriptor_rejected);
        add("std_geometry_rejected", stats.std_geometry_rejected);
        add("std_awaiting_confirmation", stats.std_awaiting_confirmation);
        add("std_graph_rejected", stats.std_graph_rejected);
        add_text("last_std_reason", stats.last_std_detection.reason);
        add("last_std_source_id", stats.last_std_detection.source_id);
        add("last_std_target_id", stats.last_std_detection.target_id);
        add("last_std_keypoints", stats.last_std_detection.keypoints);
        add("last_std_triangles", stats.last_std_detection.triangles);
        add("last_std_descriptor_matches",
            stats.last_std_detection.descriptor_matches);
        add("last_std_ransac_inliers",
            stats.last_std_detection.ransac_inliers);
        add("last_std_overlap", stats.last_std_detection.overlap);
        add("last_std_gravity_disagreement_rad",
            stats.last_std_detection.gravity_disagreement_rad);
        add("shadow_builds_started", stats.shadow_builds_started);
        add("shadow_builds_ready", stats.shadow_builds_ready);
        add("shadow_builds_failed", stats.shadow_builds_failed);
        add("registrations_ready", stats.registrations_ready);
        add("registrations_rejected", stats.registrations_rejected);
        add_text("last_registration_rejection_reason",
                 stats.last_registration_rejection_reason);
        add_text("last_commit_rejection_reason",
                 stats.last_commit_rejection_reason);
        add_text("last_graph_evaluation_reason",
                 stats.last_graph_evaluation.reason);
        add("last_graph_source_id", stats.last_graph_evaluation.source_id);
        add("last_graph_target_id", stats.last_graph_evaluation.target_id);
        add("last_graph_initial_nis",
            stats.last_graph_evaluation.initial_nis);
        add("last_graph_error_before",
            stats.last_graph_evaluation.graph_error_before);
        add("last_graph_error_after",
            stats.last_graph_evaluation.graph_error_after);
        add("last_existing_graph_error_before",
            stats.last_graph_evaluation.existing_graph_error_before);
        add("last_existing_graph_error_after",
            stats.last_graph_evaluation.existing_graph_error_after);
        add("last_loop_translation_error_before_m",
            stats.last_graph_evaluation.loop_translation_error_before);
        add("last_loop_translation_error_after_m",
            stats.last_graph_evaluation.loop_translation_error_after);
        add("last_loop_rotation_error_before_rad",
            stats.last_graph_evaluation.loop_rotation_error_before_rad);
        add("last_loop_rotation_error_after_rad",
            stats.last_graph_evaluation.loop_rotation_error_after_rad);
        add("last_maximum_pose_correction_translation_m",
            stats.last_graph_evaluation.maximum_pose_correction_translation_m);
        add("last_maximum_pose_correction_rotation_rad",
            stats.last_graph_evaluation.maximum_pose_correction_rotation_rad);
        add("last_maximum_pose_correction_tilt_rad",
            stats.last_graph_evaluation.maximum_pose_correction_tilt_rad);
        const auto registration = loop_closure_->registration_snapshot();
        if (registration)
        {
            add_text("latest_registration_reason", registration->reason);
            add("latest_registration_scan_timestamp",
                registration->scan_timestamp);
            add("latest_registration_scan_generation",
                registration->scan_generation);
            add("latest_registration_raw_effective_points",
                registration->raw_effective_points);
            add("latest_registration_initial_effective_points",
                registration->initial_effective_points);
            add("latest_registration_final_effective_points",
                registration->final_effective_points);
            add("latest_registration_raw_residual_mean_m",
                registration->raw_residual_mean_m);
            add("latest_registration_initial_residual_mean_m",
                registration->initial_residual_mean_m);
            add("latest_registration_final_residual_mean_m",
                registration->final_residual_mean_m);
            add("latest_registration_final_residual_p95_m",
                registration->final_residual_p95_m);
            add("latest_registration_information_min_eigenvalue",
                registration->information_min_eigenvalue);
            add("latest_registration_information_condition",
                registration->information_condition);
        }
        const auto events = loop_closure_->visualization_events();
        if (!events.empty())
        {
            add_text("last_candidate_status", events.back().status);
            add("last_candidate_source_id", events.back().source_id);
            add("last_candidate_target_id", events.back().target_id);
        }
        message.status.push_back(std::move(status));
        loop_diagnostics_pub_->publish(message);
    }

    void submit_loop_keyframe(double timestamp)
    {
        if (!loop_closure_ || !feats_down_body)
        {
            return;
        }
        const auto &state = kf.get_x();
        uwfl2::loop_closure::Pose3d T_local_vehicle;
        T_local_vehicle.rotation =
            Eigen::Quaterniond(state.rot.toRotationMatrix()).normalized();
        T_local_vehicle.translation = state.pos;

        uwfl2::loop_closure::Pose3d T_vehicle_sonar;
        T_vehicle_sonar.rotation =
            Eigen::Quaterniond(state.offset_R_L_I.toRotationMatrix()).normalized();
        T_vehicle_sonar.translation = state.offset_T_L_I;

        const auto pose_covariance =
            uwfl2::loop_closure::extract_graph_pose_covariance(
                kf.get_P(), state.rot.toRotationMatrix());
        PointVector supported_points;
        std::vector<uwfl2::SonarReferencePoint> supported_sonar_points;
        if (sonar_adaptive_registration)
        {
            for (std::size_t i = 0; i < sonar_scan_points.size(); ++i)
                if (point_selected_surf[i])
                {
                    supported_points.push_back(feats_down_body->points[i]);
                    supported_sonar_points.push_back(sonar_scan_points[i]);
                }
        }
        const std::uint64_t candidate_scan_generation =
            latest_scan_generation_ + 1;
        const auto scan_points = loop_closure_->notify_latest_scan(
            timestamp, candidate_scan_generation, active_tree_generation_,
            T_local_vehicle, T_vehicle_sonar,
            sonar_adaptive_registration ? supported_points : feats_down_body->points);
        if (!scan_points)
        {
            return;
        }
        latest_scan_generation_ = candidate_scan_generation;
        if (sonar_adaptive_registration)
            latest_loop_sonar_points_ = std::move(supported_sonar_points);
        if (!loop_closure_->should_select_keyframe(
                timestamp, T_local_vehicle, scan_points->size()))
        {
            return;
        }
        const auto mapping_scans = pending_mapping_scans();
        const bool submitted = loop_closure_->try_submit_scan_history(
            timestamp, T_local_vehicle, pose_covariance, T_vehicle_sonar,
            scan_points, mapping_scans,
            active_tree_generation_);
        if (submitted)
        {
            commit_mapping_submap(mapping_scans);
        }
    }

    uwfl2::MappingInputBuffers input_buffers_;
    AuxiliarySensorFusion aux_fusion_;
    // thesis/sup-visual
    VisualFusion visual_fusion_;
    std::string visual_img_topic;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_image_;
    rclcpp::CallbackGroup::SharedPtr camera_callback_group_;
    struct PendingSonarCloud
    {
        sensor_msgs::msg::PointCloud2::UniquePtr message;
        double acquisition_begin_time = 0.0;
    };
    std::mutex sonar_ingress_mutex_;
    std::condition_variable sonar_ingress_condition_;
    std::deque<PendingSonarCloud> sonar_ingress_queue_;
    bool sonar_ingress_stopping_ = false;
    std::thread sonar_preprocess_thread_;
    std::unique_ptr<rclcpp::executors::SingleThreadedExecutor>
        lidar_executor_;
    std::thread lidar_executor_thread_;
    std::unique_ptr<rclcpp::executors::MultiThreadedExecutor>
        sensor_executor_;
    std::thread sensor_executor_thread_;
    std::string sonar_condition_ = "initializing";
    uwfl2::SonarAvailability sonar_availability_;
    uwfl2::SonarInputMetrics sonar_input_metrics_;
    std::unique_ptr<uwfl2::SonarVoxelController> sonar_voxel_controller_;
    double last_adaptive_sonar_time_ = -1;
    double last_missing_diagnostic_time_ = -1.0;
    double sonar_dx_position_ = 0.0, sonar_dx_rotation_ = 0.0;
    // debug.yaw_ledger: 0 propagation, 1 tilt/attitude, 2 DVL, 3 pressure, 4 magnetometer, 5 camera, 6 sonar
    bool yaw_ledger_ = false;
    bool reproj_freeze_bg_ = false;
    double yl_yaw_[7] = {0, 0, 0, 0, 0, 0, 0}, yl_bg_[7] = {0, 0, 0, 0, 0, 0, 0};
    long yl_n_[7] = {0, 0, 0, 0, 0, 0, 0};
    double yl_last_print_ = -1.0;
    static double yl_inc(const M3D &Rb, const M3D &Ra)
    {
        const Eigen::AngleAxisd aa(Ra * Rb.transpose());
        return (aa.angle() * aa.axis()).z();
    }
    void yl_add(int k, const M3D &Rb, double bgb, const state_ikfom &xa)
    {
        yl_yaw_[k] += yl_inc(Rb, xa.rot.toRotationMatrix());
        yl_bg_[k] += xa.bg[2] - bgb;
        ++yl_n_[k];
    }
    void yl_print(double t)
    {
        if (!yaw_ledger_ || (yl_last_print_ >= 0.0 && t - yl_last_print_ < 10.0)) return;
        yl_last_print_ = t;
        const double d = 180.0 / M_PI;
        RCLCPP_INFO(this->get_logger(),
            "yaw_ledger t=%.1f deg[n] prop %+.2f[%ld] tilt %+.2f[%ld] dvl %+.2f[%ld] pres %+.2f[%ld] mag %+.2f[%ld] "
            "cam %+.2f[%ld] sonar %+.2f[%ld] | bg_z change deg/s: prop %+.4f tilt %+.4f dvl %+.4f mag %+.4f cam %+.4f sonar %+.4f",
            t, yl_yaw_[0] * d, yl_n_[0], yl_yaw_[1] * d, yl_n_[1], yl_yaw_[2] * d, yl_n_[2], yl_yaw_[3] * d, yl_n_[3],
            yl_yaw_[4] * d, yl_n_[4], yl_yaw_[5] * d, yl_n_[5], yl_yaw_[6] * d, yl_n_[6],
            yl_bg_[0] * d, yl_bg_[1] * d, yl_bg_[2] * d, yl_bg_[4] * d, yl_bg_[5] * d, yl_bg_[6] * d);
    }
    int last_sonar_geometry_rank_ = 0;
    std::chrono::steady_clock::time_point sonar_processing_start_ = std::chrono::steady_clock::now();
    rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr sonar_diagnostics_pub_;
    rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr navigation_health_pub_;
    rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr loop_diagnostics_pub_;
    rclcpp::TimerBase::SharedPtr navigation_health_timer_;
    uwfl2::ImuObservationCalendar imu_observation_calendar_;
    uwfl2::SonarRecovery sonar_recovery_;
    std::deque<ProvisionalScan> provisional_scans_;
    bool provisional_map_reset_requested_ = false;
    std::size_t imu_observation_count_ = 0;
    std::size_t aux_considered_count_ = 0;
    std::size_t aux_applied_count_ = 0;
    int published_version_ = -1;  // 0 denotes provisional ENU
    std::size_t mag_unbracketed_ = 0;
    std::size_t mag_considered_count_ = 0;
    std::size_t mag_applied_count_ = 0;
    std::size_t pressure_applied_count_ = 0;
    std::size_t late_aux_count_ = 0;
    std::size_t late_dvl_count_ = 0;
    std::size_t late_pressure_count_ = 0;
    std::size_t late_magnetometer_count_ = 0;
    double last_dvl_applied_time_ = -1.0;
    std::unique_ptr<uwfl2::loop_closure::LoopClosureManager> loop_closure_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr
        pubCorrectedMap_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr
        recent_cloud_pub_;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pubOdomAftMapped_;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr local_odometry_pub_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr raw_graph_path_pub_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr optimized_graph_path_pub_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr
        loop_markers_pub_;
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr sub_imu_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_pcl_pc_;
    rclcpp::CallbackGroup::SharedPtr sensor_callback_group_;
    rclcpp::CallbackGroup::SharedPtr dvl_callback_group_;
    rclcpp::CallbackGroup::SharedPtr pressure_callback_group_;
    rclcpp::CallbackGroup::SharedPtr magnetometer_callback_group_;
    rclcpp::CallbackGroup::SharedPtr lidar_callback_group_;
    rclcpp::CallbackGroup::SharedPtr processing_callback_group_;
    rclcpp::CallbackGroup::SharedPtr prediction_callback_group_;

    std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
    std::unique_ptr<tf2_ros::StaticTransformBroadcaster> static_tf_broadcaster_;
    uwfl2::AccelerometerBiasObserver accel_bias_observer_;
    rclcpp::TimerBase::SharedPtr timer_;
    rclcpp::TimerBase::SharedPtr corrected_map_timer_;
    rclcpp::TimerBase::SharedPtr recent_cloud_timer_;
    rclcpp::TimerBase::SharedPtr prediction_timer_;
    uwfl2::ReplayReorderGate replay_gate_;   // thesis/sup-visual
    rclcpp::CallbackGroup::SharedPtr replay_flush_callback_group_;
    rclcpp::TimerBase::SharedPtr replay_flush_timer_;
    rclcpp::CallbackGroup::SharedPtr backend_callback_group_;
    std::unique_ptr<rclcpp::executors::SingleThreadedExecutor>
        backend_executor_;
    std::thread backend_executor_thread_;
    rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr map_save_srv_;

    bool corrected_map_publish_enabled_ = false;
    std::string corrected_map_topic_ = "/uwfl2/corrected_map";
    double corrected_map_point_size_ = 0.03;
    double corrected_map_voxel_size_ = 0.15;
    bool recent_cloud_publish_enabled_ = true;
    std::string recent_cloud_topic_ = "/uwfl2/recent_cloud";
    double recent_cloud_window_seconds_ = 5.0;
    double recent_cloud_voxel_size_ = 0.03;
    double recent_cloud_publish_rate_hz_ = 5.0;
    std::string sonar_frame_id_;
    bool empty_sonar_frame_warned_ = false;
    std::atomic<bool> corrected_map_publish_requested_{false};
    std::size_t corrected_map_subscriber_count_ = 0;
    std::int32_t next_corrected_map_marker_id_ = 1;
    std::mutex corrected_map_queue_mutex_;
    MappingScanQueue corrected_map_queue_;
    std::mutex recent_cloud_mutex_;
    MappingScanQueue recent_cloud_scans_;
    double latest_corrected_map_sensor_time_ = 0.0;
    uwfl2::CorrectedMapDisplayVoxels corrected_map_display_voxels_{0.15};
    MainEkf odometry_prediction_kf_;
    Eigen::Matrix<double, process_noise_ikfom::DOF,
                  process_noise_ikfom::DOF> odometry_prediction_Q_ =
        process_noise_cov();
    std::mutex odometry_prediction_state_mutex_;
    // Diagnostic only: 1=scheduling, 2=measurement preparation,
    // 3=propagation complete, 4=state outputs updated, 5=publishing/resetting.
    std::atomic<int> processing_stage_{0};
    // Diagnostic only: 2=scan ownership/preprocessing, 3=sonar watermark,
    // 4=no packet tail, 5=tail crosses sonar, 6=aux watermark, 7=empty packet.
    std::atomic<int> scheduling_wait_reason_{0};
    double odometry_prediction_acceleration_scale_ = 1.0;
    double odometry_prediction_time_ = -1.0;
    double odometry_prediction_correction_time_ = -1.0;
    // A queued observation must be applied by the live filter before prediction
    // continues beyond it; callback bursts are not sensor-free time intervals.
    double odometry_prediction_observation_time_ = -1.0;
    double next_odometry_prediction_publish_time_ = -1.0;
    double last_odometry_prediction_published_time_ = -1.0;
    std::chrono::steady_clock::time_point odometry_rate_window_wall_time_{};
    double odometry_rate_window_sensor_time_ = -1.0;
    bool coalesce_odometry_output_ = false;
    bool odometry_prediction_ready_ = false;
    bool loop_visualization_enabled_ = false;
    std::chrono::steady_clock::time_point next_loop_visualization_publish_{};
    bool aux_timeline_started_ = false;
    std::uint64_t active_tree_generation_ = 0;
    std::uint64_t latest_scan_generation_ = 0;
    std::vector<uwfl2::SonarReferencePoint> latest_loop_sonar_points_;
    MappingScanVector pending_mapping_scans_;
    int effect_feat_num = 0;
    double deltaT, deltaR;
    bool flg_EKF_converged, EKF_stop_flg = 0;
    double epsi[state_ikfom::DOF] = {0.001};
};

std::shared_ptr<rclcpp::Node> MakeLaserMappingNode(const rclcpp::NodeOptions &options)
{
    auto node = std::make_shared<LaserMappingNode>(options);
    node->StartSensorIngress();
    return node;
}
