#include "auxiliary_sensor_fusion.hpp"

void AuxiliarySensorFusion::declare_parameters(rclcpp::Node &node)
{
    node.declare_parameter<bool>("dvl.enable", false);
    node.declare_parameter<std::string>("dvl.topic", "/auv/dvl");
    node.declare_parameter<std::vector<double>>("dvl.translation", {-0.079, -0.09691, -0.25938});
    node.declare_parameter<std::vector<double>>("dvl.rotation", {0.0, 0.0, 0.0});
    node.declare_parameter<double>("dvl.frequency", 15.0);
    node.declare_parameter<double>("dvl.max_transport_delay", 0.0);

    node.declare_parameter<bool>("pressure.enable", false);
    node.declare_parameter<std::string>("pressure.topic", "/auv/pressure/scaled2");
    node.declare_parameter<std::vector<double>>("pressure.translation", {-0.24219, -0.03954, 0.01898});
    node.declare_parameter<std::vector<double>>("pressure.rotation", {0.0, 0.0, 0.0});
    node.declare_parameter<double>("pressure.frequency", 4.0);

    node.declare_parameter<double>("dvl.covariance", 4e-4);
    node.declare_parameter<double>("dvl.init_covariance", 1e-8);
    node.declare_parameter<double>("pressure.covariance", 1e4);
    node.declare_parameter<double>("pressure.init_covariance", 1e4);
    node.declare_parameter<double>("pressure.fluid_density", 1025.0);

    node.declare_parameter<int>("primary_compass", 1);
    for (int i = 0; i < 2; ++i)
    {
        const std::string prefix = i == 0 ? "magnetometer." : "magnetometer2.";
        node.declare_parameter<std::string>(prefix + "mode", "alignment_only");
        node.declare_parameter<std::vector<double>>(prefix + "soft_iron_matrix",
            {1.,0.,0.,0.,1.,0.,0.,0.,1.});
        node.declare_parameter<bool>(prefix + "enable", false);
        node.declare_parameter<std::string>(prefix + "topic", i == 0 ? "/auv/imu/magnetic_field" : "/auv/imu/magnetic_field2");
        node.declare_parameter<std::vector<double>>(
            prefix + "rotation", {0.0, 0.0, 0.0});
        node.declare_parameter<std::vector<double>>(
            prefix + "hard_iron_offset", {0.0, 0.0, 0.0});
        node.declare_parameter<double>(prefix + "covariance", 1.849e-11);
        node.declare_parameter<std::vector<double>>(
            prefix + "expected_field_horizontal_down_t", std::vector<double>{});
        node.declare_parameter<double>(prefix + "frequency", 4.0);
    }
}

void AuxiliarySensorFusion::load_parameters(rclcpp::Node &node)
{
    node.get_parameter_or<bool>("dvl.enable", dvl_enable_, false);
    node.get_parameter_or<std::string>("dvl.topic", dvl_topic_, "/auv/dvl");
    node.get_parameter_or<double>("dvl.frequency", dvl_frequency_, 15.0);
    node.get_parameter_or<double>(
        "dvl.max_transport_delay", dvl_max_transport_delay_, 0.0);
    node.get_parameter_or<double>("dvl.covariance", dvl_velocity_cov_, 4e-4);
    node.get_parameter_or<double>("dvl.init_covariance", dvl_b_init_cov_, 1e-8);

    node.get_parameter_or<bool>("pressure.enable", pressure_enable_, false);
    node.get_parameter_or<std::string>("pressure.topic", pressure_topic_, "/auv/pressure/scaled2");
    double pressure_frequency;
    node.get_parameter_or<double>("pressure.frequency", pressure_frequency, 4.0);
    if (!std::isfinite(pressure_frequency) || pressure_frequency <= 0.0)
        RCLCPP_WARN(node.get_logger(), "pressure.frequency must be positive. Using 4 Hz.");
    pressure_timeout_ = uwfl2::timeout_from_frequency(pressure_frequency, 4.0);
    node.get_parameter_or<double>("pressure.covariance", pressure_cov_, 1e4);
    node.get_parameter_or<double>("pressure.init_covariance", pressure_b_init_cov_, 1e4);
    node.get_parameter_or<double>("pressure.fluid_density", pressure_fluid_density_, 1025.0);

    std::vector<double> dvl_T;
    std::vector<double> dvl_R;
    std::vector<double> pressure_T;
    std::vector<double> pressure_R;
    node.get_parameter_or<std::vector<double>>("dvl.translation", dvl_T, {-0.079, -0.09691, -0.25938});
    node.get_parameter_or<std::vector<double>>("dvl.rotation", dvl_R, {0.0, 0.0, 0.0});
    node.get_parameter_or<std::vector<double>>("pressure.translation", pressure_T, {-0.24219, -0.03954, 0.01898});
    node.get_parameter_or<std::vector<double>>("pressure.rotation", pressure_R, {0.0, 0.0, 0.0});

    if (dvl_T.size() == 3)
    {
        dvl_T_ << dvl_T[0], dvl_T[1], dvl_T[2];
    }
    else
    {
        RCLCPP_WARN(node.get_logger(), "dvl.translation must have 3 values. Using zero translation.");
        dvl_T_.setZero();
    }

    dvl_R_ = uwfl2::rotation_from_rpy_degrees(dvl_R);

    if (pressure_T.size() == 3)
    {
        pressure_T_ << pressure_T[0], pressure_T[1], pressure_T[2];
    }
    else
    {
        RCLCPP_WARN(node.get_logger(), "pressure.translation must have 3 values. Using zero translation.");
        pressure_T_.setZero();
    }
    pressure_R_ = uwfl2::rotation_from_rpy_degrees(pressure_R);

    const auto primary = node.get_parameter("primary_compass").as_int();
    if (primary != 1 && primary != 2) throw std::invalid_argument("primary_compass must be 1 or 2");
    preferred_ = primary - 1;
    for (int i = 0; i < 2; ++i)
    {
        auto &sensor = compasses_[i];
        const std::string prefix = i == 0 ? "magnetometer." : "magnetometer2.";
        node.get_parameter_or<bool>(prefix + "enable", sensor.mag_enable_, false);
        node.get_parameter_or<std::string>(prefix + "topic", sensor.mag_topic_, i == 0 ? "/auv/imu/magnetic_field" : "/auv/imu/magnetic_field2");
        node.get_parameter_or<double>(prefix + "covariance", sensor.mag_cov_, 1.849e-11);
        const auto expected = node.get_parameter(prefix + "expected_field_horizontal_down_t").as_double_array();
        const auto hard_iron = node.get_parameter(prefix + "hard_iron_offset").as_double_array();
        if (hard_iron.size() != 3 ||
            !std::all_of(hard_iron.begin(), hard_iron.end(), [](double value) { return std::isfinite(value); }))
            throw std::invalid_argument(prefix + "hard_iron_offset needs three finite components in tesla");
        sensor.mag_hard_iron_ = Eigen::Map<const V3D>(hard_iron.data());
        if (!expected.empty())
        {
            if (expected.size() != 2 || !std::isfinite(expected[0]) ||
                !std::isfinite(expected[1]) || expected[0] <= 0.0)
                throw std::invalid_argument("Expected magnetic field needs positive horizontal and finite down components");
            sensor.mag_expected_field_ << expected[0], expected[1];
        }
        double mag_frequency;
        node.get_parameter_or<double>(prefix + "frequency", mag_frequency, 4.0);
        if (!std::isfinite(mag_frequency) || mag_frequency <= 0.0)
            throw std::invalid_argument(prefix + "frequency must be positive");
        sensor.mag_timeout_ = uwfl2::timeout_from_frequency(mag_frequency, 4.0);

        std::vector<double> mag_rotation;
        node.get_parameter_or<std::vector<double>>(
            prefix + "rotation", mag_rotation, {0.0, 0.0, 0.0});
        const auto mode = node.get_parameter(prefix + "mode").as_string();
        sensor.scalar_ = mode == "scalar";
        if (!sensor.scalar_ && mode != "alignment_only")
            throw std::invalid_argument(prefix + "mode must be alignment_only or scalar");
        const auto soft = node.get_parameter(prefix + "soft_iron_matrix").as_double_array();
        if (soft.size()!=9) throw std::invalid_argument("Expected 9 soft-iron entries");
        const M3D S = Eigen::Map<const Eigen::Matrix<double,3,3,Eigen::RowMajor>>(soft.data());
        if (!S.allFinite() || !S.isApprox(S.transpose()) || S.llt().info()!=Eigen::Success)
            throw std::invalid_argument("Expected a symmetric positive definite soft-iron matrix");
        sensor.mag_sensor_to_body_ = uwfl2::rotation_from_rpy_degrees(mag_rotation)*S;

        if (!(sensor.mag_cov_ > 0.) || !std::isfinite(sensor.mag_cov_) ||
            mag_rotation.size() != 3 || !sensor.mag_sensor_to_body_.allFinite())
            throw std::invalid_argument(prefix + "invalid covariance or rotation");
    }
    if (compasses_[0].mag_enable_ && compasses_[1].mag_enable_ &&
        compasses_[0].mag_topic_ == compasses_[1].mag_topic_)
        throw std::invalid_argument("Enabled compass topics must differ");
    if (!compasses_[preferred_].mag_enable_) preferred_ = 1 - preferred_;

    if (!std::isfinite(dvl_frequency_) || dvl_frequency_ <= 0.0)
    {
        RCLCPP_WARN(node.get_logger(),
                    "dvl.frequency must be positive. Falling back to 15 Hz.");
        dvl_frequency_ = 15.0;
    }
    dvl_timeout_ = uwfl2::timeout_from_frequency(dvl_frequency_, 15.0);
    if (!std::isfinite(dvl_max_transport_delay_) || dvl_max_transport_delay_ < 0.0)
    {
        RCLCPP_WARN(node.get_logger(),
                    "dvl.max_transport_delay must be finite and non-negative. Using 0 s.");
        dvl_max_transport_delay_ = 0.0;
    }
    pressure_timeout_ = std::max(0.0, pressure_timeout_);
    dvl_velocity_cov_ = std::max(1e-12, dvl_velocity_cov_);
    dvl_b_init_cov_ = std::max(1e-12, dvl_b_init_cov_);
    pressure_cov_ = std::max(1e-6, pressure_cov_);
    pressure_b_init_cov_ = std::max(1e-12, pressure_b_init_cov_);
    pressure_fluid_density_ = std::max(1e-6, pressure_fluid_density_);

}

void AuxiliarySensorFusion::create_subscriptions(
    rclcpp::Node &node,
    const rclcpp::CallbackGroup::SharedPtr &dvl_callback_group,
    const rclcpp::CallbackGroup::SharedPtr &pressure_callback_group,
    const rclcpp::CallbackGroup::SharedPtr &mag_callback_group)
{
    auto qos = rclcpp::QoS(rclcpp::KeepLast(200000));
    qos.best_effort();
    // thesis/sup-visual: deterministic replay (ingress hook set) subscribes reliable, so no DVL / pressure / mag
    // sample is lost under load (the player then has to publish them reliable too: run_sup_on_bag.sh --deterministic).
    if (ingress_hook_)
        qos.reliable();

    if (dvl_enable_)
    {
        rclcpp::SubscriptionOptions options;
        options.callback_group = dvl_callback_group;
        sub_dvl_ = node.create_subscription<DvlMsg>(
            dvl_topic_, qos, [this](DvlMsg::ConstSharedPtr msg) {
                if (ingress_hook_)
                    ingress_hook_(get_time_sec(msg->header.stamp), 1,
                                  [this, msg]() { dvl_callback(msg); });
                else
                    dvl_callback(msg);
            },
            options);
    }
    if (pressure_enable_)
    {
        rclcpp::SubscriptionOptions options;
        options.callback_group = pressure_callback_group;
        sub_pressure_ = node.create_subscription<PressureMsg>(
            pressure_topic_, qos, [this](PressureMsg::ConstSharedPtr msg) {
                if (ingress_hook_)
                    ingress_hook_(get_time_sec(msg->header.stamp), 2,
                                  [this, msg]() { pressure_callback(msg); });
                else
                    pressure_callback(msg);
            },
            options);
    }
    for (size_t i = 0; i < 2; ++i)
    {
        auto &sensor = compasses_[i];
        if (!sensor.mag_enable_) continue;
        rclcpp::SubscriptionOptions options;
        options.callback_group = mag_callback_group;
        sensor.sub_mag_ = node.create_subscription<MagMsg>(
            sensor.mag_topic_, qos, [this, i](MagMsg::ConstSharedPtr msg) {
                if (ingress_hook_)
                    ingress_hook_(get_time_sec(msg->header.stamp), 3 + static_cast<int>(i),
                                  [this, i, msg]() { mag_callback(i, msg); });
                else
                    mag_callback(i, msg);
            }, options);
    }
}

std::vector<AuxiliarySensorFusion::TimedMeasurement> AuxiliarySensorFusion::take_timed_measurements(double begin_time,
                                                      double end_time)
{
    // Queue windows use the same 1 ns tolerance as ImuProcess's event timeline.
    // Taking a future event early would consume it without invoking its update.
    std::vector<TimedMeasurement> measurements;
    if (dvl_enable_)
    {
        const auto messages = take_dvl_measurements(begin_time, end_time);
        measurements.reserve(measurements.size() + messages.size());
        for (const auto &msg : messages)
        {
            measurements.push_back(
                {get_time_sec(msg->header.stamp), MeasurementKind::Dvl, msg, nullptr, nullptr});
        }
    }
    if (pressure_enable_)
    {
        const auto messages = take_pressure_measurements(begin_time, end_time);
        measurements.reserve(measurements.size() + messages.size());
        for (const auto &msg : messages)
        {
            measurements.push_back(
                {get_time_sec(msg->header.stamp), MeasurementKind::Pressure, nullptr, msg, nullptr});
        }
    }
    for (size_t i = 0; i < 2; ++i)
    {
        if (!compasses_[i].mag_enable_) continue;
        const auto messages = take_mag_measurements(compasses_[i], begin_time, end_time);
        measurements.reserve(measurements.size() + messages.size());
        for (const auto &msg : messages)
        {
            measurements.push_back(
                {get_time_sec(msg->header.stamp), MeasurementKind::Magnetometer, nullptr, nullptr, msg, 0., i});
        }
    }

    std::stable_sort(measurements.begin(), measurements.end(),
                     [](const TimedMeasurement &a, const TimedMeasurement &b) {
                         return a.timestamp < b.timestamp;
                     });
    return measurements;
}

bool AuxiliarySensorFusion::apply_timed_measurement(
    const TimedMeasurement &measurement,
    const std::deque<sensor_msgs::msg::Imu::ConstSharedPtr> &imu_msgs,
    Ekf &kf)
{
    const ImuAngularSample imu_sample =
        imu_angular_sample_at_time(measurement.timestamp, imu_msgs);

    switch (measurement.kind)
    {
        case MeasurementKind::Dvl:
            return measurement.dvl &&
                   apply_dvl_update(*measurement.dvl, imu_sample, kf);
        case MeasurementKind::Pressure:
            return measurement.pressure &&
                   apply_pressure_update(*measurement.pressure, kf);
        case MeasurementKind::Magnetometer:
        {
            if (measurement.compass >= 2 || !compasses_[measurement.compass].mag_enable_ || !measurement.magnetometer || measurement.lag > .020 ||
                (measurement.lag > 0 && !imu_sample.valid)) return false;
            const V3D delta = -measurement.lag * (imu_sample.raw_gyro - kf.get_x().bg);
            return apply_mag_update(measurement.compass, *measurement.magnetometer, kf,
                                    delta.norm() > 0 ? M3D(Eigen::AngleAxisd(delta.norm(),delta.normalized())) : M3D::Identity());
        }
    }
    return false;
}

AuxiliarySensorFusion::LateMeasurementCounts AuxiliarySensorFusion::take_late_measurement_counts()
{
    std::lock_guard<std::mutex> lock(mutex_);
    const LateMeasurementCounts counts = late_measurement_counts_;
    late_measurement_counts_ = {};
    return counts;
}

AuxiliarySensorFusion::Availability AuxiliarySensorFusion::availability() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    const auto &sensor = compasses_[compasses_[1].last_timestamp_mag_ > compasses_[0].last_timestamp_mag_];
    return {last_timestamp_dvl_, last_timestamp_pressure_, sensor.last_timestamp_mag_,
            dvl_timeout_, pressure_timeout_, sensor.mag_timeout_};
}

AuxiliarySensorFusion::WatermarkStatus
AuxiliarySensorFusion::correction_watermark(
    double latest_imu_time, double first_imu_time,
    bool draining) const
{
    std::lock_guard<std::mutex> lock(mutex_);
    WatermarkStatus result;
    result.safe_time = latest_imu_time;
    if (draining || !std::isfinite(latest_imu_time) || latest_imu_time < 0.0)
    {
        return result;
    }
    const auto apply = [&](bool enabled, double stamp, double period,
                           double maximum_transport_delay,
                           bool &holding, bool &missing) {
        if (!enabled)
        {
            return;
        }
        const double reference = stamp >= 0.0 ? stamp : first_imu_time;
        if (!std::isfinite(reference) || reference < 0.0)
        {
            return;
        }
        const double age = std::max(0.0, latest_imu_time - reference);
        if (age <= uwfl2::reorder_hold_time(
                std::max(period, 1.0e-6), maximum_transport_delay))
        {
            result.safe_time = std::min(result.safe_time, reference);
            holding = reference < latest_imu_time;
        }
        else
        {
            missing = true;
        }
    };
    apply(dvl_enable_, last_timestamp_dvl_, dvl_timeout_,
          dvl_max_transport_delay_,
          result.dvl_holding, result.dvl_missing);
    apply(pressure_enable_, last_timestamp_pressure_, pressure_timeout_, 0.0,
          result.pressure_holding, result.pressure_missing);
    for (auto &sensor : compasses_)
    {
        bool holding = false, missing = false;
        apply(sensor.mag_enable_, sensor.last_timestamp_mag_, sensor.mag_timeout_, 0.0,
              holding, missing);
        result.magnetometer_holding |= holding;
        result.magnetometer_missing |= missing;
    }
    return result;
}

void AuxiliarySensorFusion::warn_timeouts(rclcpp::Node &node, double end_time) const
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (dvl_enable_ && last_timestamp_dvl_ > 0.0 && end_time - last_timestamp_dvl_ > dvl_timeout_)
    {
        RCLCPP_WARN_THROTTLE(node.get_logger(), *node.get_clock(), 5000,
                             "No DVL message for %.2f s (timeout %.2f s).",
                             end_time - last_timestamp_dvl_, dvl_timeout_);
    }
    if (pressure_enable_ && last_timestamp_pressure_ > 0.0 && end_time - last_timestamp_pressure_ > pressure_timeout_)
    {
        RCLCPP_WARN_THROTTLE(node.get_logger(), *node.get_clock(), 5000,
                             "No pressure message for %.2f s (timeout %.2f s).",
                             end_time - last_timestamp_pressure_, pressure_timeout_);
    }
    for (auto &sensor : compasses_)
    {
        if (sensor.mag_enable_ && sensor.last_timestamp_mag_ > 0.0 && end_time - sensor.last_timestamp_mag_ > sensor.mag_timeout_)
        {
            RCLCPP_WARN_THROTTLE(node.get_logger(), *node.get_clock(), 5000,
                                 "No %s message for %.2f s (timeout %.2f s).",
                                 sensor.mag_topic_.c_str(), end_time - sensor.last_timestamp_mag_, sensor.mag_timeout_);
        }
    }

}

bool AuxiliarySensorFusion::dvl_enabled() const
{ return dvl_enable_; }

bool AuxiliarySensorFusion::pressure_enabled() const
{ return pressure_enable_; }

bool AuxiliarySensorFusion::mag_enabled() const
{ return compasses_[0].mag_enable_ || compasses_[1].mag_enable_; }

bool AuxiliarySensorFusion::scalar_aiding() const
{
    for (const auto &sensor : compasses_)
        if (sensor.mag_enable_ && sensor.scalar_) return true;
    return false;
}

void AuxiliarySensorFusion::age_compasses(double timestamp)
{
    for (auto &sensor : compasses_)
        sensor.reference.age(timestamp, sensor.period());
    if (active_ >= 0 && !compasses_[active_].reference.available)
        active_ = -1;
    if (!compasses_[0].mag_enable_ || !compasses_[1].mag_enable_)
        reference = compasses_[preferred_].reference;
}

double AuxiliarySensorFusion::dvl_b_init_cov() const
{ return dvl_b_init_cov_; }

double AuxiliarySensorFusion::pressure_b_init_cov() const
{ return pressure_b_init_cov_; }

void AuxiliarySensorFusion::initialize_pressure_reference_pose(const state_ikfom &state)
{
    if (!pressure_enable_)
    {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (!pressure_reference_pose_ready_)
    {
        const V3D gravity(state.grav[0], state.grav[1], state.grav[2]);
        pressure_up_local_ = -gravity.normalized();
        pressure_reference_height_ = pressure_sensor_height(state);
        pressure_reference_pose_ready_ = true;
    }
}

bool AuxiliarySensorFusion::finite_vector(const Eigen::VectorXd &v)
{
    return v.allFinite();
}

double AuxiliarySensorFusion::pressure_scale(const state_ikfom &state) const
{
    const V3D gravity(state.grav[0], state.grav[1], state.grav[2]);
    return pressure_fluid_density_ * std::max(1e-6, gravity.norm());
}

double AuxiliarySensorFusion::covariance_or_fallback(double value, double fallback) const
{
    if (!std::isfinite(value) || value <= 1e-12)
    {
        return fallback;
    }
    return std::max(value, fallback);
}

AuxiliarySensorFusion::ImuAngularSample AuxiliarySensorFusion::imu_angular_sample(const sensor_msgs::msg::Imu &msg) const
{
    ImuAngularSample sample;
    const auto &gyro = msg.angular_velocity;
    sample.raw_gyro = V3D(gyro.x, gyro.y, gyro.z);
    sample.valid = sample.raw_gyro.allFinite();

    if (msg.angular_velocity_covariance[0] < 0.0)
    {
        return sample;
    }
    M3D covariance;
    covariance << msg.angular_velocity_covariance[0],
                  msg.angular_velocity_covariance[1],
                  msg.angular_velocity_covariance[2],
                  msg.angular_velocity_covariance[3],
                  msg.angular_velocity_covariance[4],
                  msg.angular_velocity_covariance[5],
                  msg.angular_velocity_covariance[6],
                  msg.angular_velocity_covariance[7],
                  msg.angular_velocity_covariance[8];
    covariance = 0.5 * (covariance + covariance.transpose()).eval();
    if (!covariance.allFinite() || covariance.cwiseAbs().maxCoeff() <= 1e-18)
    {
        return sample;
    }
    Eigen::SelfAdjointEigenSolver<M3D> solver(covariance);
    if (solver.info() == Eigen::Success && solver.eigenvalues().minCoeff() >= -1e-12)
    {
        sample.covariance = covariance;
        sample.covariance_valid = true;
    }
    return sample;
}

AuxiliarySensorFusion::ImuAngularSample AuxiliarySensorFusion::imu_angular_sample_at_time(
    double target_t,
    const std::deque<sensor_msgs::msg::Imu::ConstSharedPtr> &imu_msgs) const
{
    if (imu_msgs.empty()) return ImuAngularSample{};
    auto best = imu_msgs.begin();
    double best_diff = std::abs(get_time_sec((*best)->header.stamp) - target_t);
    for (auto it = imu_msgs.begin(); it != imu_msgs.end(); ++it)
    {
        const double d = std::abs(get_time_sec((*it)->header.stamp) - target_t);
        if (d < best_diff) { best_diff = d; best = it; }
    }
    return imu_angular_sample(**best);
}

V3D AuxiliarySensorFusion::dvl_measurement(const DvlMsg &msg) const
{
    const auto &linear = msg.twist.twist.linear;
    return V3D(linear.x, linear.y, linear.z);
}

std::optional<V3D> AuxiliarySensorFusion::dvl_velocity_at_imu(
    const DvlMsg &message, const V3D &gyro_bias,
    const std::deque<sensor_msgs::msg::Imu::ConstSharedPtr> &imu_msgs) const
{
    const auto imu = imu_angular_sample_at_time(get_time_sec(message.header.stamp), imu_msgs);
    const V3D velocity = dvl_measurement(message);
    if (!imu.valid || !velocity.allFinite())
        return std::nullopt;
    return dvl_R_ * velocity - (imu.raw_gyro - gyro_bias).cross(dvl_T_);
}

M3D AuxiliarySensorFusion::dvl_measurement_covariance(const DvlMsg &msg) const
{
    M3D covariance;
    covariance << msg.twist.covariance[0], msg.twist.covariance[1], msg.twist.covariance[2],
                  msg.twist.covariance[6], msg.twist.covariance[7], msg.twist.covariance[8],
                  msg.twist.covariance[12], msg.twist.covariance[13], msg.twist.covariance[14];
    covariance = 0.5 * (covariance + covariance.transpose()).eval();

    bool use_message_covariance = covariance.allFinite();
    if (use_message_covariance)
    {
        Eigen::SelfAdjointEigenSolver<M3D> solver(covariance);
        use_message_covariance =
            solver.info() == Eigen::Success &&
            solver.eigenvalues().minCoeff() >= -1e-12 &&
            covariance.diagonal().minCoeff() > 1e-12;
    }
    if (!use_message_covariance)
    {
        covariance = M3D::Identity() * dvl_velocity_cov_;
    }
    else
    {
        for (int i = 0; i < 3; ++i)
        {
            covariance(i, i) = std::max(covariance(i, i), dvl_velocity_cov_);
        }
    }
    return covariance;
}

AuxiliarySensorFusion::DvlObservation AuxiliarySensorFusion::make_dvl_observation(const DvlMsg &msg,
                                    const ImuAngularSample &imu_sample,
                                    const state_ikfom &state) const
{
    DvlObservation observation;
    observation.measurement = dvl_measurement(msg);
    observation.covariance = dvl_measurement_covariance(msg);
    observation.imu = imu_sample;
    observation.valid = observation.measurement.allFinite() &&
                        observation.covariance.allFinite() &&
                        observation.imu.valid;
    return observation;
}

AuxiliarySensorFusion::DvlLinearization AuxiliarySensorFusion::build_dvl_linearization(const DvlObservation &observation,
                                         const state_ikfom &state) const
{
    DvlLinearization result;
    if (!observation.valid)
    {
        return result;
    }

    const auto model = underwater_fastlio::dvl::evaluate(
        state, observation.imu.raw_gyro, dvl_R_, dvl_T_);
    result.measurement = observation.measurement;
    result.prediction = model.prediction_dvl;
    result.residual = result.measurement - result.prediction;
    result.H = model.H;
    result.R = observation.covariance;

    if (observation.imu.covariance_valid && dvl_T_.squaredNorm() > 0.0)
    {
        const M3D C_DV = dvl_R_.transpose();
        const M3D p_cross = underwater_fastlio::dvl::skew(dvl_T_);
        result.R += C_DV * p_cross * observation.imu.covariance *
                    p_cross.transpose() * C_DV.transpose();
    }
    result.R = 0.5 * (result.R + result.R.transpose()).eval();
    Eigen::LLT<M3D> llt(result.R);
    result.valid = result.measurement.allFinite() &&
                   result.prediction.allFinite() &&
                   result.residual.allFinite() &&
                   result.H.allFinite() &&
                   result.R.allFinite() &&
                   llt.info() == Eigen::Success;
    return result;
}

bool AuxiliarySensorFusion::dvl_measurement_is_valid(const DvlLinearization &dvl) const
{
    return dvl.valid;
}

double AuxiliarySensorFusion::pressure_sensor_height(const state_ikfom &state) const
{
    // pressure_T_ is the pressure-sensor origin expressed in the IMU/body
    // frame. Rotate the complete lever arm into camera_init; using only its
    // z component made the configured x/y offsets and vehicle attitude inert.
    const V3D sensor_ci =
        state.pos + state.rot.toRotationMatrix() * pressure_T_;
    return pressure_up_local_.dot(sensor_ci);
}

double AuxiliarySensorFusion::pressure_prediction(const state_ikfom &state) const
{
    const double relative_depth = pressure_reference_height_ - pressure_sensor_height(state);
    return pressure_reference_pa_ + pressure_scale(state) * relative_depth +
           state.b_pressure[0];
}

double AuxiliarySensorFusion::pressure_residual(const PressureMsg &msg, const state_ikfom &state) const
{
    return msg.fluid_pressure - pressure_prediction(state);
}

bool AuxiliarySensorFusion::pressure_reference_ready_or_collect(const PressureMsg &msg,
                                         const state_ikfom &state)
{
    if (pressure_ref_finalized_)
    {
        return true;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (pressure_ref_finalized_)
    {
        return true;
    }
    if (!pressure_reference_pose_ready_)
    {
        return false;
    }

    // The state has been propagated to this pressure timestamp. Express
    // every startup sample at the one stored reference pose before taking
    // the mean, so vehicle motion during initialization cannot create an
    // artificial depth offset.
    const double relative_depth =
        pressure_reference_height_ - pressure_sensor_height(state);
    pressure_init_sum_ +=
        msg.fluid_pressure - pressure_scale(state) * relative_depth;
    ++pressure_init_samples_collected_;
    if (pressure_init_samples_collected_ < kPressureReferenceSamples)
    {
        return false;
    }

    const double mean_pressure =
        pressure_init_sum_ / static_cast<double>(pressure_init_samples_collected_);
    pressure_reference_pa_ = mean_pressure - state.b_pressure[0];
    pressure_ref_finalized_ = true;
    // Reference samples calibrate the local datum and are not reused as
    // independent Kalman measurements. Fusion starts with the next sample.
    return false;
}

bool AuxiliarySensorFusion::apply_dvl_update(const DvlMsg &msg,
                      const ImuAngularSample &imu_sample,
                      Ekf &kf)
{
    const state_ikfom state = kf.get_x();
    const DvlLinearization dvl =
        build_dvl_linearization(make_dvl_observation(msg, imu_sample, state), state);
    if (!dvl_measurement_is_valid(dvl))
    {
        return false;
    }
    return apply_linear_update(dvl.residual, dvl.H, dvl.R, kf);
}

bool AuxiliarySensorFusion::apply_pressure_update(const PressureMsg &msg, Ekf &kf)
{
    const state_ikfom state = kf.get_x();
    if (!pressure_reference_ready_or_collect(msg, state))
    {
        return false;
    }

    Eigen::VectorXd residual(1);
    residual(0) = pressure_residual(msg, state);

    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(1, state_ikfom::DOF);
    // Pressure measures depth along the startup gravity axis in camera_init.
    const double scale = pressure_scale(state);
    const Eigen::RowVector3d up_local = pressure_up_local_.transpose();
    const M3D R_CI_B = state.rot.toRotationMatrix();
    H.block<1, 3>(0, 0) = -scale * up_local;
    // IKFoM uses the right perturbation R_true = R Exp(dtheta^).
    H.block<1, 3>(0, 3) =
        scale * up_local * R_CI_B * underwater_fastlio::dvl::skew(pressure_T_);
    H(0, 26) = 1.0;

    Eigen::MatrixXd R = Eigen::MatrixXd::Zero(1, 1);
    R(0, 0) = covariance_or_fallback(msg.variance, pressure_cov_);

    return apply_pressure_depth_update(residual, H, R, kf);
}

bool AuxiliarySensorFusion::apply_pressure_depth_update(const Eigen::VectorXd &residual,
                                 const Eigen::MatrixXd &H,
                                 const Eigen::MatrixXd &R,
                                 Ekf &kf)
{
    if (residual.size() != 1 || H.rows() != 1 || H.cols() != state_ikfom::DOF ||
        R.rows() != 1 || R.cols() != 1 || !finite_vector(residual) ||
        !H.allFinite() || !R.allFinite())
    {
        return false;
    }

    typename Ekf::cov P = kf.get_P();
    Eigen::MatrixXd S = H * P * H.transpose() + R;
    Eigen::LDLT<Eigen::MatrixXd> ldlt(S);
    if (ldlt.info() != Eigen::Success)
    {
        return false;
    }

    Eigen::MatrixXd K = P * H.transpose() * ldlt.solve(Eigen::MatrixXd::Identity(1, 1));
    const V3D up = pressure_up_local_;
    const double vertical_gain = up.dot(K.block<3, 1>(0, 0));
    K.block<3, 1>(0, 0) = up * vertical_gain;
    K.middleRows(3, 23).setZero();

    const Eigen::VectorXd dx_dyn = K * residual;
    if (!finite_vector(dx_dyn))
    {
        return false;
    }

    typename Ekf::vectorized_state dx = Ekf::vectorized_state::Zero();
    dx = dx_dyn;

    state_ikfom updated_state = kf.get_x();
    updated_state.boxplus(dx);

    const typename Ekf::cov I_state = Ekf::cov::Identity();
    typename Ekf::cov KH = K * H;
    typename Ekf::cov P_new = (I_state - KH) * P * (I_state - KH).transpose() + K * R * K.transpose();
    P_new = 0.5 * (P_new + P_new.transpose()).eval();

    kf.change_x(updated_state);
    kf.change_P(P_new);
    return true;
}

typename AuxiliarySensorFusion::Ekf::cov AuxiliarySensorFusion::transport_covariance_after_boxplus(
    const typename Ekf::cov &P,
    state_ikfom prior_state,
    state_ikfom updated_state,
    const typename Ekf::vectorized_state &dx)
{
    if (prior_state.SO3_state.empty() || prior_state.S2_state.empty())
    {
        prior_state.build_SO3_state();
        prior_state.build_S2_state();
    }
    if (updated_state.SO3_state.empty() || updated_state.S2_state.empty())
    {
        updated_state.build_SO3_state();
        updated_state.build_S2_state();
    }

    typename Ekf::cov transport = Ekf::cov::Identity();
    for (const auto &entry : updated_state.SO3_state)
    {
        const int index = entry.first;
        MTK::vect<3, double> segment;
        segment << dx(index), dx(index + 1), dx(index + 2);
        transport.template block<3, 3>(index, index) =
            MTK::A_matrix(segment).transpose();
    }
    for (const auto &entry : updated_state.S2_state)
    {
        const int index = entry.first;
        MTK::vect<2, double> segment;
        segment << dx(index), dx(index + 1);
        Eigen::Matrix<double, 2, 3> Nx;
        Eigen::Matrix<double, 3, 2> Mx;
        updated_state.S2_Nx_yy(Nx, index);
        prior_state.S2_Mx(Mx, segment, index);
        transport.template block<2, 2>(index, index) = Nx * Mx;
    }

    typename Ekf::cov transported = transport * P * transport.transpose();
    return 0.5 * (transported + transported.transpose()).eval();
}

bool AuxiliarySensorFusion::apply_linear_update(const Eigen::VectorXd &residual,
                         const Eigen::MatrixXd &H,
                         const Eigen::MatrixXd &R,
                         Ekf &kf, int freeze_begin, int freeze_len)
{
    if (residual.size() == 0 || H.rows() != residual.size() || H.cols() != state_ikfom::DOF ||
        R.rows() != residual.size() || R.cols() != residual.size() || !finite_vector(residual) ||
        !H.allFinite() || !R.allFinite())
    {
        return false;
    }

    typename Ekf::cov P = kf.get_P();
    Eigen::MatrixXd S = H * P * H.transpose() + R;
    Eigen::LDLT<Eigen::MatrixXd> ldlt(S);
    if (ldlt.info() != Eigen::Success)
    {
        return false;
    }

    const Eigen::MatrixXd I_meas = Eigen::MatrixXd::Identity(residual.size(), residual.size());
    Eigen::MatrixXd K = P * H.transpose() * ldlt.solve(I_meas);
    if (freeze_begin >= 0 && freeze_len > 0 && freeze_begin + freeze_len <= K.rows())
        K.middleRows(freeze_begin, freeze_len).setZero();
    const Eigen::VectorXd dx_dyn = K * residual;
    if (!finite_vector(dx_dyn))
    {
        return false;
    }

    typename Ekf::vectorized_state dx = Ekf::vectorized_state::Zero();
    dx = dx_dyn;

    const state_ikfom prior_state = kf.get_x();
    state_ikfom updated_state = prior_state;
    updated_state.boxplus(dx);

    const typename Ekf::cov I_state = Ekf::cov::Identity();
    typename Ekf::cov KH = K * H;
    typename Ekf::cov P_new = (I_state - KH) * P * (I_state - KH).transpose() + K * R * K.transpose();
    P_new = 0.5 * (P_new + P_new.transpose()).eval();
    P_new = transport_covariance_after_boxplus(P_new, prior_state, updated_state, dx);

    kf.change_x(updated_state);
    kf.change_P(P_new);
    return true;
}

std::vector<AuxiliarySensorFusion::DvlMsg::ConstSharedPtr> AuxiliarySensorFusion::take_dvl_measurements(double begin_time, double end_time)
{
    std::vector<DvlMsg::ConstSharedPtr> messages;
    std::lock_guard<std::mutex> lock(mutex_);
    while (!dvl_buffer_.empty())
    {
        const double stamp = get_time_sec(dvl_buffer_.front()->header.stamp);
        if (stamp <= begin_time + uwfl2::kAcquisitionTimeTolerance)
        {
            ++late_measurement_counts_.dvl;
            dvl_buffer_.pop_front();
            continue;
        }
        if (stamp > end_time + uwfl2::kAcquisitionTimeTolerance)
        {
            break;
        }
        messages.push_back(dvl_buffer_.front());
        dvl_buffer_.pop_front();
    }
    return messages;
}

std::vector<AuxiliarySensorFusion::PressureMsg::ConstSharedPtr> AuxiliarySensorFusion::take_pressure_measurements(double begin_time, double end_time)
{
    std::vector<PressureMsg::ConstSharedPtr> messages;
    std::lock_guard<std::mutex> lock(mutex_);
    while (!pressure_buffer_.empty())
    {
        const double stamp = get_time_sec(pressure_buffer_.front()->header.stamp);
        if (stamp <= begin_time + uwfl2::kAcquisitionTimeTolerance)
        {
            ++late_measurement_counts_.pressure;
            pressure_buffer_.pop_front();
            continue;
        }
        if (stamp > end_time + uwfl2::kAcquisitionTimeTolerance)
        {
            break;
        }
        messages.push_back(pressure_buffer_.front());
        pressure_buffer_.pop_front();
    }
    return messages;
}

void AuxiliarySensorFusion::dvl_callback(DvlMsg::ConstSharedPtr msg)
{
    const double timestamp = get_time_sec(msg->header.stamp);
    std::lock_guard<std::mutex> lock(mutex_);
    if (last_timestamp_dvl_ >= 0.0 &&
        std::abs(timestamp - last_timestamp_dvl_) <= 1e-9)
    {
        return;
    }
    if (timestamp < last_timestamp_dvl_)
    {
        dvl_buffer_.clear();
    }
    last_timestamp_dvl_ = timestamp;
    dvl_buffer_.push_back(msg);
}

void AuxiliarySensorFusion::pressure_callback(const PressureMsg::ConstSharedPtr msg)
{
    const double timestamp = get_time_sec(msg->header.stamp);
    std::lock_guard<std::mutex> lock(mutex_);
    if (last_timestamp_pressure_ >= 0.0 &&
        std::abs(timestamp - last_timestamp_pressure_) <= 1e-9)
    {
        return;
    }
    if (timestamp < last_timestamp_pressure_)
    {
        // Transport jitter can deliver a stale copy a few milliseconds late.
        // Only a clock rewind should discard the established depth datum.
        constexpr double pressure_rewind_threshold = 0.1;
        if (last_timestamp_pressure_ - timestamp < pressure_rewind_threshold)
            return;
        pressure_buffer_.clear();
        pressure_init_sum_ = 0.0;
        pressure_init_samples_collected_ = 0;
        pressure_ref_finalized_ = false;
        pressure_reference_pose_ready_ = false;
        last_pressure_raw_ = 0.0;
        last_pressure_raw_valid_ = false;
    }
    last_timestamp_pressure_ = timestamp;
    // The pressure driver can republish one hardware reading with fresh
    // ROS timestamps. Do not treat those correlated copies as independent
    // reference samples or Kalman measurements.
    if (last_pressure_raw_valid_ &&
        msg->fluid_pressure == last_pressure_raw_)
    {
        return;
    }
    last_pressure_raw_ = msg->fluid_pressure;
    last_pressure_raw_valid_ = true;
    pressure_buffer_.push_back(msg);
}

void AuxiliarySensorFusion::mag_callback(size_t index, const MagMsg::ConstSharedPtr msg)
{
    auto &sensor = compasses_[index];
    const V3D raw(msg->magnetic_field.x,
                  msg->magnetic_field.y,
                  msg->magnetic_field.z);
    if (!uwfl2::magnetic_field_uses_tesla(raw))
    {
        RCLCPP_WARN_ONCE(
            rclcpp::get_logger("fastlio_mapping"),
            "Rejected magnetic-field sample outside the ROS tesla-unit bounds.");
        return;
    }
    const double timestamp = get_time_sec(msg->header.stamp);
    std::lock_guard<std::mutex> lock(mutex_);
    if (sensor.last_timestamp_mag_ >= 0.0 &&
        std::abs(timestamp - sensor.last_timestamp_mag_) <= 1e-9)
    {
        return;
    }
    if (timestamp < sensor.last_timestamp_mag_)
    {
        sensor.mag_buffer_.clear();
        sensor.last_mag_raw_valid_ = false;

    }
    sensor.last_timestamp_mag_ = timestamp;
    // Some drivers republish one hardware reading at the IMU rate with a
    // fresh ROS timestamp. Treat an identical field vector as the same
    // magnetic sample so it cannot initialize or update the filter twice.
    if (sensor.last_mag_raw_valid_ &&
        (raw.array() == sensor.last_mag_raw_.array()).all())
    {
        return;
    }
    sensor.last_mag_raw_ = raw;
    sensor.last_mag_raw_valid_ = true;
    sensor.mag_buffer_.push_back(msg);
}

V3D AuxiliarySensorFusion::magnetic_field_body(const Compass &sensor, const MagMsg &msg) const
{
    const V3D raw(msg.magnetic_field.x,
                  msg.magnetic_field.y,
                  msg.magnetic_field.z);
    return sensor.mag_sensor_to_body_ * (raw - sensor.mag_hard_iron_);
}

std::vector<AuxiliarySensorFusion::MagMsg::ConstSharedPtr> AuxiliarySensorFusion::take_mag_measurements(Compass &sensor, double begin_time, double end_time)
{
    std::vector<MagMsg::ConstSharedPtr> messages;
    std::lock_guard<std::mutex> lock(mutex_);
    while (!sensor.mag_buffer_.empty())
    {
        const double stamp = get_time_sec(sensor.mag_buffer_.front()->header.stamp);
        if (stamp <= begin_time + uwfl2::kAcquisitionTimeTolerance)
        {
            ++late_measurement_counts_.magnetometer;
            sensor.mag_buffer_.pop_front();
            continue;
        }
        if (stamp > end_time + uwfl2::kAcquisitionTimeTolerance)
            break;
        messages.push_back(sensor.mag_buffer_.front());
        sensor.mag_buffer_.pop_front();
    }
    return messages;
}

bool AuxiliarySensorFusion::apply_mag_update(int index, const MagMsg &msg, Ekf &kf, const M3D &back)
{
    auto &sensor = compasses_[index];
    auto &local_ref = sensor.reference;
    const double timestamp = get_time_sec(msg.header.stamp);
    const V3D body = magnetic_field_body(sensor, msg);
    const bool selected = sensor.cadence.take(timestamp, body, sensor.period());
    if (selected) { ++independent; ++sensor.samples; }
    if (startup_time_ < 0.) startup_time_ = timestamp;
    age_compasses(timestamp);
    const auto &primary = compasses_[preferred_];
    const bool primary_missing = timestamp - startup_time_ > std::max(1., 3 * primary.period()) &&
        primary.reference.last_good < 0.;
    if (!selected && (startup_enu_yaw || !std::isfinite(timestamp))) return false;
    const V3D measured = back * body;
    const auto state = kf.get_x();
    const M3D R = state.rot.toRotationMatrix();
    const V3D up = V3D::UnitZ();
    double field_noise_scale = 1.;
    if (sensor.mag_expected_field_.x() > 0.) {
        field_noise_scale = underwater_fastlio::magnetometer::field_variance_scale(
            measured, R.transpose()*up, sensor.mag_expected_field_);
        if (field_noise_scale <= 0.) return selected ? local_ref.reject() : false;
    }
    const V3D local = R * measured;
    // The cadence seed can supply a provisional transform without counting
    // as an independent observation or affecting the qualification window.
    if (!startup_enu_yaw && (index == preferred_ || primary_missing) && uwfl2::CompassReference::valid_field(local))
        startup_enu_yaw = std::atan2(local.x(), local.y());
    if (!selected) return false;
    // IMU propagation supplies the gyro rotation from startup to this
    // boundary. back compensates the sub-sample gyro rotation to the stamp.
    const M3D field_covariance = sensor.mag_cov_ * back * sensor.mag_sensor_to_body_ *
                                 sensor.mag_sensor_to_body_.transpose() * back.transpose();
    if (!uwfl2::CompassReference::valid_field(local)) return local_ref.reject();
    const V3D jac = R.transpose() * V3D(local.y(), -local.x(), 0.) / local.head<2>().squaredNorm();
    const double variance = jac.dot(field_covariance * jac) * field_noise_scale;
    const int prior_version = local_ref.version;
    if (!local_ref.observe(timestamp, local, sensor.period(), variance)) return false;

    const auto &other = compasses_[1-index];
    const bool dual = other.mag_enable_;
    if (!reference.available) {
        if (dual && other.reference.available) {
            reference = primary.reference;
            reference.north = joint_.combine(primary.reference, compasses_[1-preferred_].reference);
            joint_used_ = !joint_.ambiguous;
            if (joint_.ambiguous)
                RCLCPP_WARN(rclcpp::get_logger("fastlio_mapping"),
                            "Ambiguous magnetic ENU: heading gap %.1f deg, dip gap %.1f deg. Using compass %d.",
                            joint_.separation*180./M_PI, joint_.inclination_gap*180./M_PI, preferred_+1);
        } else {
            // Allow a complete window for the slower compass before fallback.
            if (dual && timestamp-startup_time_ < 25.*std::max(sensor.period(), other.period()))
                return false;
            reference = local_ref;
        }
        active_ = primary.reference.available ? preferred_ : index;
        previous_ = active_;
        return false;
    }
    if (active_ < 0) {
        if (previous_ >= 0 && previous_ != index) ++switches_;
        previous_ = active_ = index;
    }
    // Each sensor observes changes about its own gyro-compensated north.
    // Never inject a fixed inter-sensor offset as a yaw correction.
    if (!sensor.scalar_ || local_ref.version != prior_version) return false;
    if (dual) {
        field_noise_scale *= local_ref.disturbance(local);
        if (other.scalar_) {
            const double window = std::max(sensor.period(),other.period());
            const double weight = sensor.budget.take(timestamp,sensor.period(),window,startup_time_);
            if (weight < 1e-9) return false;
            field_noise_scale /= weight;
            if (other.reference.available && timestamp-other.reference.last_good <= 2.*window) {
                const double gap = local_ref.last_residual - other.reference.last_residual;
                field_noise_scale *= 1. + std::pow(gap/(7.5*M_PI/180.),2);
            }
        }
    }
    sensor.noise_scale = field_noise_scale;
    const V3D &horizontal_reference = local_ref.north;
    const auto observation = underwater_fastlio::magnetometer::evaluate(
        R, measured, horizontal_reference, up);
    if (!observation.valid)
    {
        return false;
    }

    double heading_covariance =
        (observation.magnetic_jacobian * field_covariance *
         observation.magnetic_jacobian.transpose())(0, 0) * field_noise_scale;
    heading_covariance = std::max(1e-12, heading_covariance);

    Eigen::RowVectorXd H = Eigen::RowVectorXd::Zero(state_ikfom::DOF);
    H.segment<3>(3) = observation.g.transpose();
    const typename Ekf::cov P = kf.get_P();
    const auto yaw = underwater_fastlio::magnetometer::yaw_update(
        P.block<3, 3>(3, 3), observation.observation_jacobian,
        observation.g, heading_covariance);
    if (!P.allFinite() || !yaw.valid)
        return false;

    // A local magnetic heading directly observes attitude, not gyro bias.
    // Keep its constrained gain attitude-only so transient disagreement
    // cannot be stored as a persistent bias and integrated into yaw.
    Eigen::VectorXd K = Eigen::VectorXd::Zero(state_ikfom::DOF);
    K.segment<3>(3) = observation.g * yaw.gain;
    const Eigen::VectorXd dx_dyn = K * observation.innovation;
    if (!finite_vector(dx_dyn))
    {
        return false;
    }

    typename Ekf::vectorized_state dx = Ekf::vectorized_state::Zero();
    dx = dx_dyn;
    state_ikfom updated_state = state;
    updated_state.boxplus(dx);

    const V3D g_after =
        updated_state.rot.toRotationMatrix().transpose() * up;
    const double tilt_axis_change = (g_after - observation.g).norm();
    Eigen::VectorXd protected_dx = dx_dyn;
    protected_dx.segment<3>(3).setZero();
    protected_dx.segment<3>(15).setZero();
    const double protected_state_change = protected_dx.cwiseAbs().maxCoeff();
    if (tilt_axis_change > 1e-10 || protected_state_change > 1e-14)
    {
        return false;
    }

    Eigen::MatrixXd P_new = underwater_fastlio::magnetometer::joseph_covariance(
        P, H, K, yaw.measurement_variance);
    P_new = underwater_fastlio::magnetometer::transport_attitude_covariance(
        P_new, dx_dyn.segment<3>(3), 3);
    if (!underwater_fastlio::magnetometer::covariance_is_psd(P_new, 1e-9))
    {
        return false;
    }

    kf.change_x(updated_state);
    typename Ekf::cov fixed_P = P_new;
    kf.change_P(fixed_P);
    ++sensor.updates;
    return true;
}
