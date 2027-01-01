#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <thread>
#include <numbers>
#include <opencv2/calib3d.hpp>
#include <opencv2/core/hal/intrin.hpp>
#include <opencv2/imgproc.hpp>
#include <vector>
#include "TalosIpc.hpp"
#include <string>
#include <unistd.h>
using namespace cv;
using namespace std;

// 参数设置
// 颜色筛选使用 OpenCV 的 8 位 HSV 范围。
static int hueMin = 90, hueMax = 130;  // 蓝色灯条的色相下限和上限，均含端点（OpenCV 8 位 HSV，H 范围 0～179）
constexpr int saturationMin = 90, valueMin = 130;  // 饱和度 S 和亮度 V 的下限（0～255），分别排除灰白和过暗像素

// 1. 运动预测与模型切换。位置用 cm，时间用 s，角度用 rad。
constexpr double plateJerkPsd = 4.8e6;  // 单板各轴加加速度噪声功率谱密度（cm²/s⁵）
constexpr double accelDecayS = 0.50;  // 单板加速度的指数衰减时间常数（s），越大则外推时保留加速度越久
constexpr double accelLeadScale = 1.35;  // 单板短时加速和制动时的加速度补偿倍数
constexpr double distantLeadScale = 1.08;  // 单板沿运动方向持续加速时，远期预测采用的补偿倍数
constexpr double spinEnterRadS = 2.5;  // 角速度绝对值超过此值时开始累计起转时间（rad/s）
constexpr double spinEnterS = 0.10;  // 连续超过起转阈值多久才允许切入整车模式（s）
constexpr double spinExitRadS = 1.5;  // 角速度绝对值低于此值时开始累计停转时间（rad/s）
constexpr double spinExitS = 0.20;  // 连续低于停转阈值多久才允许切回单板模式（s）
constexpr double centerJerkPsd = 6.0e5;  // 车心水平平移的基础加加速度噪声功率谱密度（cm²/s⁵）
constexpr double maneuverJerkPsd = 2.0e6;  // 横向新息持续同向时，车心平移噪声功率谱密度的上限（cm²/s⁵）
constexpr double spinJerkPsd = 500.0;  // 单板朝向和整车相位的角加速度变化率的噪声功率谱密度（rad²/s⁵）
constexpr double heightJerkPsd = 3500.0;  // 车心高度方向的加加速度噪声功率谱密度（cm²/s⁵）

// Task.md 公开的场地和底盘约束，单位为 cm、s。只用于预测整车的可达位置。
constexpr double chassisSpeedLimit = 500.0;  // 底盘合速度上限（cm/s）
constexpr double chassisAccelLimit = 981.0;  // 底盘合加速度上限（cm/s²）
constexpr double arenaNear = 200.0, arenaFar = 600.0;  // 世界系前向边界（cm）
constexpr double arenaHalfWidth = 400.0;  // 世界系横向半宽（cm）

// 2. 观测、锁板与丢失恢复
constexpr double azimuthStdRad = 0.00085;  // 正视时板心方位角的量测标准差（rad）
constexpr double elevationStdRad = 0.00095;  // 正视时板心俯仰角的量测标准差（rad）
constexpr double rangeStdAt3mCm = 2.1;  // 距相机 3 m 且正视时的测距标准差（cm）
constexpr double yawStdRad = 0.12;  // 单板法向偏航角的量测标准差，也用于两种模型的朝向初始化（rad）
constexpr double maxInnovationSq = 81.0;  // 稳定跟踪时允许的归一化新息平方上限，超过则拒绝该观测
constexpr int switchConfirmFrames = 8;  // 切换单板前，新候选板必须连续匹配的帧数
constexpr int resetAfterMisses = 10;  // 连续漏检达到此帧数后清空两套滤波器
constexpr int warmupFrames = 15;  // 允许开火所需的有效观测帧数，也用于启用严格的关联门限
constexpr double facingMargin = 0.09;  // 候选板相对当前板需要超过的评分差，防止两板得分接近时频繁切换
constexpr double lateralDeadbandCmS = 35.0;  // 横向速度绝对值不超过此值时，选板不考虑运动方向（cm/s）
constexpr double trailingBonus = 0.18;  // 优先选择运动后侧板时的评分加减量
constexpr double plateGateCm = 45.0;  // 单板关联允许的最大三维位置偏差（cm）
constexpr double plateGateRad = 0.45;  // 单板关联允许的最大法向偏航角偏差（rad）
constexpr double vehicleGateCm = 60.0;  // 整车关联时实测板心与预测板心的最大距离（cm）
constexpr double vehicleGateRad = 0.52;  // 整车关联时实测板与对应预测板的最大朝向差（rad）
constexpr double adjacentYawTolRad = 0.44;  // 判断邻板时，两板朝向差偏离 90° 的容许量（rad）
constexpr double adjacentDistanceCm = 70.0;  // 判断同车相邻装甲板时允许的最大板心间距（cm）
constexpr double radiusToleranceCm = 4.0;  // 双板反解半径时，在物理上下限外额外容许的误差（cm）
constexpr double duplicateDistanceCm = 25.0;  // 同帧去重的位置距离阈值（cm），与朝向差条件同时使用
constexpr double duplicateYawRad = 0.35;  // 同帧去重的朝向差阈值（rad），重复观测保留重投影误差较小者

// 3. 指令约束及仿真时序
constexpr double maxPlateSpeedCmS = 520.0;  // 单板水平速度上限（cm/s），用于限制提前位移和判断换板时能否继承速度
constexpr double maxAccelCmS2 = 1200.0;  // 单板各轴及车心水平各轴的加速度绝对值上限（cm/s²）
constexpr double maxYawLeadDeg = 13.5;  // 瞄准方向相对参考目标方向的最大水平偏角（°）
constexpr double maxPitchLeadDeg = 9.5;  // 瞄准方向相对参考目标方向的最大竖直偏角（°）
constexpr double maxYawRateDegS = 300.0;  // 偏航目标角的最大变化速率（°/s）
constexpr double maxPitchRateDegS = 150.0;  // 俯仰目标角的最大变化速率（°/s）
constexpr double aimToleranceDeg = 1.5;  // 允许开火时，偏航和俯仰各自的最大对准误差（°）
constexpr double maxFacingDeg = 51.0;  // 单板模式下允许开火的最大侧视角（°），整车模式另按板宽计算
constexpr double maxRangeM = 8.0;  // 允许发出开火请求的最大目标距离（m）
constexpr double minShotIntervalS = 1.0 / 19.0;  // 相邻两次开火请求之间的最短时间（s）
constexpr double maxLeadS = 0.35;  // 弹道解算返回的飞行时间上限（s）
constexpr double maxCommandStepS = 0.020;  // 计算单帧指令限幅时采用的最大时间步长（s），超过时重置 MPC 热启动
constexpr double trackTimeoutS = 0.25;  // 跟踪超时时间（s），用于拒绝过期预测及判定控制指令是否连续
constexpr double framePeriodS = 1.0 / 250.0;  // 250 Hz 下的标称帧周期（s），也是 MPC 的预测步长
constexpr double launchDelayS = 0.030;  // 仿真器接收发射请求到弹丸出膛的等待时间（s）
constexpr double gimbalResponseS = 0.003;  // 云台执行指令的附加响应延迟（s），只用于连续跟随
constexpr double initialLinkDelayS = 0.009;  // 图像到发射请求的初始链路延迟（s），由出膛回执在线校准

// 旋转平移叠加时，预测越远越容易错过板面。把一部分热量留给更短的预测窗口。
constexpr double reserveStartS = 0.18;  // 预测时长开始影响预留热量的下限（s）
constexpr double reserveFullS = 0.32;   // 预测时长风险饱和点（s）
constexpr double maxHeatReserve = 0.50; // 最多保留热量池的一半，仍允许远处目标持续参与
constexpr int forecastHistoryFrames = 4;         // 跨多少次状态推进比较同一到达时刻的预测
constexpr double forecastHistoryTimeoutS = 0.03;  // 超过此时间不使用历史预测（s）
constexpr double forecastDriftWeight = 0.35; // 热量预留中预测分歧的权重，其余分配给预测时长
constexpr double movingSpeedStart = 35.0;   // 开始考虑整车平移的速度（cm/s）
constexpr double movingSpeedFull = 90.0;    // 按完全平移计算的速度（cm/s）
constexpr double shotHeat = 10.0;       // 仿真器每次发射消耗的热量

// 4. 车体几何、初始标准差与弹道常数
constexpr double meanPlateDropCm = 23.8;  // 仿真相机光心到两组板心平均高度的竖直落差（cm）
constexpr double plateHeightOffsetCm = 0.7;  // 相邻板分居平均高度上、下两侧的偏移（cm）
constexpr double nominalRadiusCm = 20.9;  // 车心到板心的标称水平半径（cm），用于初始化及近侧瞄准点计算
constexpr double halfPlateWidthCm = 6.75;  // 装甲板有效宽度的一半（cm），用于计算旋转模式的开火角度窗口
constexpr double plateTiltRad = std::numbers::pi / 12.0;  // 装甲板平面偏离竖直方向的角度（rad），用于估算法向和校验 PnP 候选姿态
constexpr double minRadiusCm = 2.0;  // 整车模型允许的最小装甲板旋转半径（cm）
constexpr double maxRadiusCm = 30.0;  // 整车模型允许的最大装甲板旋转半径（cm）
constexpr double radiusNoiseCm2S = 0.02;  // 两组装甲板半径的随机游走方差增长率（cm²/s）
constexpr double radiusStdCm = 0.75;  // 两组装甲板半径的初始标准差（cm）
constexpr double centerStdCm = 8.0;  // 车心位置各轴的初始标准差（cm）
constexpr double initialSpeedStdCmS = 200.0;  // 平移速度各轴的初始标准差（cm/s）
constexpr double initialAccelStdCmS2 = 400.0;  // 单板各轴及车心水平各轴的初始加速度标准差（cm/s²）
constexpr double initialYawRateStdRadS = 6.0;  // 单板及整车的初始偏航角速度标准差（rad/s）
constexpr double bulletSpeedMps = 22.0;  // 弹丸出膛初速度（m/s）
constexpr double dragPerM = 0.0200;  // 二次空气阻力系数（1/m），阻力加速度大小为该系数乘速率平方
constexpr double gravityMps2 = 9.81;  // 重力加速度大小（m/s²）
constexpr double degToRad = std::numbers::pi / 180.0;  // 角度转弧度的乘数（rad/°）
constexpr double radToDeg = 180.0 / std::numbers::pi;  // 弧度转角度的乘数（°/rad）

// 5. 灯条筛选与图像处理
constexpr double minLightLengthPx = 5.0;  // 灯条最小外接矩形长边的长度下限（px）
constexpr double minLengthRatio = 0.5;  // 较短灯条与较长灯条的长度比下限
constexpr double maxAngleSin = 0.6;  // 两根灯条长轴夹角的正弦绝对值上限，限制不平行程度
constexpr double maxSkewCos = 0.6;  // 灯条中心连线与各灯条长轴夹角的余弦绝对值上限，限制配对倾斜
constexpr double minSpacingRatio = 0.8;  // 两灯条中心间距与较长灯条长度之比的下限（不含）
constexpr double maxSpacingRatio = 4.0;  // 两灯条中心间距与较长灯条长度之比的上限（不含）
constexpr double minContourAreaPx2 = 8.0;  // 参与灯条筛选的最小轮廓面积（px²）
constexpr int maxContours = 1000;  // 每帧最多保留的候选轮廓数
constexpr int maxArmorPairs = 100000;  // 每帧通过几何筛选后，最多送入数字验证的灯条组合数
constexpr int roiMarginPx = 8;  // 颜色候选区向外扩展的边距（px），也决定压缩空行列时的保留宽度
constexpr int roiStrips = 8;  // 并行筛色时图像沿高度方向最多划分的条带数

static Eigen::Quaterniond gReferenceCameraOrientation = Eigen::Quaterniond::Identity();  // 首帧相机 FLU 坐标系到世界系的旋转，作为跟踪参考姿态
static Eigen::Quaterniond gCurrentCameraOrientation = Eigen::Quaterniond::Identity();  // 当前帧相机 FLU 坐标系到世界系的旋转，用于消除云台转动的影响
static bool gReferenceCameraOrientationReady = false;  // 是否已记录首帧参考姿态
static bool gCurrentCameraOrientationReady = false;  // 当前帧相机姿态是否可用于坐标变换及指令输出

// 将光学坐标（右、下、前）转换为机体 FLU 坐标（前、左、上）。
static Eigen::Vector3d opticalToFlu(const Eigen::Vector3d &p) {
  return Eigen::Vector3d(p.z(), -p.x(), -p.y());
}

// 将机体 FLU 坐标（前、左、上）转换为相机光学坐标（右、下、前）。
static Eigen::Vector3d fluToOptical(const Eigen::Vector3d &p) {
  return Eigen::Vector3d(-p.y(), -p.z(), p.x());
}

// 用当前姿态和首帧姿态将光学向量旋转到首帧参考系。姿态未就绪时返回原向量。
static Vec3d currentOpticalToReference(const Vec3d &p) {
  if (!gReferenceCameraOrientationReady ||
      !gCurrentCameraOrientationReady) {
    return p;
  }
  const Eigen::Vector3d opt(p[0], p[1], p[2]);
  const Eigen::Vector3d world =
      gCurrentCameraOrientation * opticalToFlu(opt);
  const Eigen::Vector3d refFlu =
      gReferenceCameraOrientation.inverse() * world;
  const Eigen::Vector3d ref = fluToOptical(refFlu);
  return Vec3d(ref.x(), ref.y(), ref.z());
}

// 从参考系中的板面外法向计算水平偏航角（rad），朝向相机时以负 Z 轴为零方向。
static double referenceYawFromNormal(const Vec3d &normal) {
  // 法向在当前相机系已做朝向校验。转入首帧坐标后不能再按 z 翻面。
  return atan2(normal[0], -normal[2]);
}

// 检查三维向量的所有分量，排除 NaN 和无穷值。
static bool finiteVec3(const Vec3d &v) {
  return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}

// 连续白噪声加加速度对应的离散过程噪声。p、v、a 是对应轴的状态下标。
template <typename Matrix>
static void setJerkNoise(Matrix &Q, int p, int v, int a, double dt, double q) {
  const double dt2 = dt * dt;
  const double dt3 = dt2 * dt;
  Q(p,p) = q * dt3 * dt2 / 20.0;
  Q(p,v) = Q(v,p) = q * dt2 * dt2 / 8.0;
  Q(p,a) = Q(a,p) = q * dt3 / 6.0;
  Q(v,v) = q * dt3 / 3.0;
  Q(v,a) = Q(a,v) = q * dt2 / 2.0;
  Q(a,a) = q * dt;
}

// 将角度归一化到 ±π 范围，避免跨越角度边界时出现整圈误差。
static double wrapAngleToPi(double angle) {
  return std::atan2(std::sin(angle), std::cos(angle));
}

// 保存一块装甲板的位姿、距离和重投影误差，供观测去重与滤波关联使用。
struct ArmorObservation {
  Vec3d position = Vec3d(0.0, 0.0, 0.0); // 首帧参考系装甲板中心 (cm)
  Vec3d normal{}; // 朝外单位法向，同一参考系
  double yaw = 0.0;                       // 水平法向 yaw (rad)
  double reprojectionError = 0.0;  // 四个角点的重投影误差平方和（px²）
  double distance = 0.0;  // 板心到相机的空间距离（cm）
  bool heightCorrected = false;  // 是否已用仿真板心高度约束测距
};

// 平地仿真中相邻板高低交替。由多帧 PnP 估计板组，再用视线与板心高度平面的交点测距。
class PlateHeight {
public:
  // 在世界系中判断高低板。换到邻板时反转历史证据，隔板或跨越 ±π 时保留。
  bool correct(Eigen::Vector3d &world, double yaw, double time) {
    const double drop = -world.z();
    if (!world.allFinite() || !std::isfinite(yaw) || !std::isfinite(time) ||
        drop < 20 || drop > 28) return false;
    if (time < lastTime_ || time - lastTime_ > resetAfterMisses * framePeriodS)
      score_ = 0;
    const int quarterTurns = std::lround(wrapAngleToPi(yaw - lastYaw_) / (std::numbers::pi / 2));
    if (quarterTurns % 2) score_ = -score_;
    lastTime_ = time;
    lastYaw_ = yaw;
    // 灯条端点的像素取整使近距离落差偏小、远距离偏大。仅修正分组判据。
    const double bias = 0.0027 * (world.norm() - 490.0);
    const double evidence = std::clamp(drop - meanPlateDropCm - bias, -1.0, 1.0);
    score_ = std::lerp(score_, evidence, 0.12);
    if (std::abs(score_) < 0.10) return false;
    const double plane = meanPlateDropCm + std::copysign(plateHeightOffsetCm, score_);
    const double scale = plane / drop;
    if (std::abs(scale - 1.0) > 0.075) return false;
    world.x() *= scale;
    world.y() *= scale;
    world.z() = -meanPlateDropCm;  // 两组板共用同一车心高度，避免换板产生虚假升降。
    return true;
  }

private:
  double lastTime_ = -1.0, lastYaw_ = 0, score_ = 0;
};

// 板面法向与“板心指向相机”的射线同向时得分最高。背向板得负分。
static double facingScore(const Vec3d &position, double yaw,
                          const Vec3d &normal = Vec3d()) {
  const double tilt = plateTiltRad;
  const Vec3d n = normal.dot(normal) > 0.0
      ? normal
      : Vec3d(sin(yaw) * cos(tilt), -sin(tilt), -cos(yaw) * cos(tilt));
  const double denom = std::sqrt(n.dot(n) * position.dot(position));
  return denom > 1e-6 ? -n.dot(position) / denom : -1.0;
}

// 在球坐标中标定量测标准差，按 J R Jᵀ 投影到首帧参考系，保持位置观测线性。
// J 的三列分别是方位、俯仰、距离的单位方向乘以水平距离、斜距、1。
static Eigen::Matrix3d positionNoise(const ArmorObservation &obs) {
  const auto &p = obs.position;
  const double range = std::sqrt(p.dot(p));
  const double horizontal = std::sqrt(p[0]*p[0] + p[2]*p[2]);
  Eigen::Vector3d ray = Eigen::Vector3d::UnitZ();
  Eigen::Vector3d az = Eigen::Vector3d::UnitX();
  if (range > 1e-6) ray = Eigen::Vector3d(p[0], p[1], p[2]) / range;
  if (horizontal > 1e-6) az = Eigen::Vector3d(p[2], 0, -p[0]) / horizontal;
  const Eigen::Vector3d el = ray.cross(az);

  // 侧视时投影宽度变小，测距比角度更不可靠。sin⁴ 在正视附近平缓，掠视时有界。
  const double facing = std::clamp(facingScore(p, obs.yaw, obs.normal), 0.0, 1.0);
  const double sin2 = 1.0 - facing * facing;
  const double side = sin2 * sin2;
  const double angularScale = 1.0 + 0.75 * side;
  const double scale = range / 300.0;
  const double sa = obs.heightCorrected
      ? std::clamp(horizontal * 0.0004 * angularScale, 0.16, 3.0)
      : std::clamp(horizontal * azimuthStdRad * angularScale, 0.20, 3.0);
  const double se = std::clamp(range * elevationStdRad * angularScale, 0.20, 3.0);
  // 先限制正视测距误差，再乘侧视系数，近距离也保留视角差异。
  const double front = std::max(rangeStdAt3mCm * scale * scale, 1.0);
  // 高度平面测距主要受俯仰角像素误差影响，随距离平方增长，侧视时仍适当降权。
  const double sr = obs.heightCorrected
      ? std::min(std::max(0.55 * scale * scale, 1.0) * (1.0 + 0.8 * side), 25.0)
      : std::min(front * (1.0 + 3.8 * side), 25.0);
  return (sa*sa) * (az * az.transpose()) + (se*se) * (el * el.transpose()) +
         (sr*sr) * (ray * ray.transpose());
}

// 单装甲板跟踪器分别估计平移和朝向。
// 直接观测板心，以 Singer 模型描述加速度衰减，避免将法向抖动换算成板心速度。
// 平移状态依次为三个轴的位置、速度和加速度。
// 朝向状态包含偏航角、角速度和角加速度，角度残差在 ±π 处归一化。
class ArmorEKF {
public:
  using Vec9 = Eigen::Matrix<double, 9, 1>;   // [x, y, z, vx, vy, vz, ax, ay, az]
  using Mat9 = Eigen::Matrix<double, 9, 9>;
  using Vec3 = Eigen::Matrix<double, 3, 1>;
  using Mat3 = Eigen::Matrix<double, 3, 3>;
  using Mat39 = Eigen::Matrix<double, 3, 9>;
  using Mat93 = Eigen::Matrix<double, 9, 3>;

  // 判断单板的位置和朝向滤波器是否已完成初始化。
  bool initialized() const { return initialized_; }

  // 返回当前板面外法向的水平偏航角（rad）。
  double yaw() const { return y_(0); }

  // 返回单板法向的估计偏航角速度（rad/s）。
  double yawRate() const { return y_(1); }

  // 按当前角速度和角加速度外推 dt 秒后的板面朝向，并处理角度回绕。
  double predictedYawAt(double dt) const {
    return wrapAngleToPi(y_(0) + dt * (y_(1) + 0.5 * y_(2) * dt));
  }

  // 只读访问单板位置、速度和加速度的九维状态。
  const Vec9 &state() const { return x_; }

  // 位置与朝向分开滤波，匹配时用各自的新息方差统一量纲。
  double matchCost(const ArmorObservation &obs) const {
    const auto &position = obs.position;
    const Vec3 z(position[0], position[1], position[2]);
    const Vec3 d = z - x_.head<3>();
    const Mat3 S = P_.topLeftCorner<3,3>() + positionNoise(obs);
    const double angle = wrapAngleToPi(obs.yaw - yaw());
    return d.dot(S.ldlt().solve(d)) +
           angle * angle / (Py_(0, 0) + yawStdRad * yawStdRad);
  }

  // 用首个板心和法向建立两套独立状态，换板时可传入水平速度先验。
  void init(const ArmorObservation &obs, const Vec3d &velocity = {}) {
    const auto &armorPos = obs.position;
    x_.setZero();
    x_(0) = armorPos[0];
    x_(1) = armorPos[1];
    x_(2) = armorPos[2];
    x_(3) = velocity[0];
    x_(5) = velocity[2];

    const double varV = initialSpeedStdCmS * initialSpeedStdCmS;
    const double varA = initialAccelStdCmS2 * initialAccelStdCmS2;
    P_.setZero();
    P_.topLeftCorner<3, 3>() = positionNoise(obs);
    P_(3, 3) = P_(4, 4) = P_(5, 5) = varV;
    P_(6, 6) = P_(7, 7) = P_(8, 8) = varA;

    y_ << wrapAngleToPi(obs.yaw), 0.0, 0.0;
    Py_.setZero();
    Py_(0, 0) = yawStdRad * yawStdRad;
    Py_(1, 1) = initialYawRateStdRadS * initialYawRateStdRadS;
    Py_(2, 2) = 100.0;

    initialized_ = true;
  }

  // 按实际帧间隔推进单板位置、朝向及其协方差，漏检时也可单独执行。
  void predict(double dt) {
    if (!initialized_ || !(dt > 0.0)) {
      return;
    }
    if (!x_.allFinite() || !P_.allFinite() || !y_.allFinite() ||
        !Py_.allFinite()) {
      initialized_ = false;
      return;
    }

    // 位置 Singer/CA 状态转移（每步对加速度做指数衰减，避免长时间丢检时过冲）
    const double alpha = std::exp(-dt / accelDecayS);
    const double dt2 = dt * dt;
    const Mat9 F = transitionMatrix(dt, alpha);
    x_ = F * x_;
    clampAccel(x_);
    P_ = F * P_ * F.transpose() + processNoise(dt);
    P_ = 0.5 * (P_ + P_.transpose());

    Mat3 Fy = Mat3::Identity();
    Fy(0, 1) = Fy(1, 2) = dt;
    Fy(0, 2) = 0.5 * dt2;
    y_ = Fy * y_;
    y_(0) = wrapAngleToPi(y_(0));
    Mat3 Qy = Mat3::Zero();
    setJerkNoise(Qy, 0, 1, 2, dt, spinJerkPsd);
    Py_ = Fy * Py_ * Fy.transpose() + Qy;
    Py_ = 0.5 * (Py_ + Py_.transpose());

    if (!x_.allFinite() || !P_.allFinite() || !y_.allFinite() ||
        !Py_.allFinite()) {
      initialized_ = false;
    }
  }

  // 用匹配到的板心和偏航角分别修正平移与旋转状态，避免朝向抖动直接影响板心位置。
  void update(const ArmorObservation &obs) {
    const auto &armorPos = obs.position;
    const double yawMeas = obs.yaw;
    if (!initialized_ || !finiteVec3(armorPos) || !std::isfinite(yawMeas)) {
      return;
    }
    // 位置量测更新（线性观测 H = [I3, 0, 0]）
    const Vec3 z(armorPos[0], armorPos[1], armorPos[2]);
    Mat39 H = Mat39::Zero();
    H(0, 0) = 1.0;
    H(1, 1) = 1.0;
    H(2, 2) = 1.0;

    const Mat3 Rm = positionNoise(obs);

    const Vec3 innov = z - x_.head<3>();
    const Mat3 S = H * P_ * H.transpose() + Rm;
    const Mat93 K = S.ldlt().solve(H * P_).transpose();
    x_ += K * innov;
    clampAccel(x_);
    const Mat9 I_KH = Mat9::Identity() - K * H;
    P_ = I_KH * P_ * I_KH.transpose() + K * Rm * K.transpose();
    P_ = 0.5 * (P_ + P_.transpose());

    // 独立 yaw 量测更新（H_y = [1, 0, 0]）
    const double yInnov = wrapAngleToPi(yawMeas - y_(0));
    const double rYaw = yawStdRad * yawStdRad;
    const double sYaw = Py_(0, 0) + rYaw;
    const Vec3 kYaw = Py_.col(0) / sYaw;
    y_ += kYaw * yInnov;
    y_(0) = wrapAngleToPi(y_(0));
    y_(2) = std::clamp(y_(2), -20.0, 20.0);
    Mat3 Iy = Mat3::Identity();
    Iy.col(0) -= kYaw;
    Py_ = Iy * Py_ * Iy.transpose() + kYaw * rYaw * kYaw.transpose();
    Py_ = 0.5 * (Py_ + Py_.transpose());

    if (!x_.allFinite() || !P_.allFinite() || !y_.allFinite() ||
        !Py_.allFinite()) {
      initialized_ = false;
    }
  }

  // Singer 模型解析外推：p(t) = p0 + v0*t + a0*tau^2*(exp(-t/tau) - 1 + t/tau)
  Vec3d predictedArmorPositionAt(double aheadSeconds, double accelScale = 1.0) const {
    if (!(aheadSeconds > 0.0)) {
      return Vec3d(x_(0), x_(1), x_(2));
    }
    const double tau = accelDecayS;
    const double cA =
        accelScale * tau * tau * (std::exp(-aheadSeconds / tau) - 1.0 + aheadSeconds / tau);
    return Vec3d(x_(0) + x_(3) * aheadSeconds + x_(6) * cA,
                 x_(1) + x_(4) * aheadSeconds + x_(7) * cA,
                 x_(2) + x_(5) * aheadSeconds + x_(8) * cA);
  }

private:
  // 逐轴限制单板加速度，防止异常量测造成过大的预测位移。
  static void clampAccel(Vec9 &x) {
    for (int i = 6; i < 9; ++i) {
      x(i) = std::max(-maxAccelCmS2,
                      std::min(maxAccelCmS2, x(i)));
    }
  }

  // 构造九维状态转移矩阵，将指数衰减的加速度积分到各轴速度和位置。
  static Mat9 transitionMatrix(double dt, double alpha) {
    const double tau = accelDecayS;
    const double cVA = tau * (1.0 - alpha);
    const double cPA = tau * tau * (alpha - 1.0 + dt / tau);
    Mat9 F = Mat9::Identity();
    for (int i = 0; i < 3; ++i) {
      F(i, i + 3) = dt;
      F(i, i + 6) = cPA;
      F(i + 3, i + 6) = cVA;
      F(i + 6, i + 6) = alpha;
    }
    return F;
  }

  // 连续白噪声加加速度（jerk）离散化过程噪声
  // 为单板三个平移轴分别生成离散过程噪声协方差。
  static Mat9 processNoise(double dt) {
    Mat9 Q = Mat9::Zero();
    for (int i = 0; i < 3; ++i)
      setJerkNoise(Q, i, i+3, i+6, dt, plateJerkPsd);
    return Q;
  }

  Vec9 x_ = Vec9::Zero();
  Mat9 P_ = Mat9::Identity();
  Vec3 y_ = Vec3::Zero();
  Mat3 Py_ = Mat3::Identity();
  bool initialized_ = false;
};
// =====================  整车中心 EKF =======================================================================
// 四个装甲板法向相差 90 度，所以只用 yaw mod 90 做连续相位跟踪时，
// 最近装甲板在四块板之间切换也不会产生 90 度跳变。
static double wrapAngleToHalfPi(double angle) {
  constexpr double period = std::numbers::pi / 2;
  double value = std::fmod(angle + period * 0.5, period);
  if (value < 0.0) {
    value += period;
  }
  return value - period * 0.5;
}

// 保存双板几何解得到的车心和基准板朝向，用于初始化整车模型。
struct VehicleGeometryInit {
  Vec3d center{};
  double yaw = 0.0;
};

// 用时间戳拟合连续相位。只采纳已校正的后验，每帧至多一次，跨 ±π 时展开角度。
class PhaseTrend {
public:
  // 降采样并展开连续相位，拟合角速度，用残差评估匀速假设的可信度。
  void observe(double time, double yaw) {
    if (count_ && time - samples_[0].time < 0.015) return;
    if (count_ && time - samples_[0].time > 0.08) count_ = 0;
    const double phase = count_ ? samples_[0].phase + wrapAngleToPi(yaw - samples_[0].phase) : yaw;
    count_ = std::min(count_ + 1, int(samples_.size()));
    std::move_backward(samples_.begin(), samples_.begin() + count_ - 1, samples_.begin() + count_);
    samples_[0] = {time, phase};
    confidence_ = 0;
    if (count_ < 24) return;

    // 对时间和相位去均值，最小二乘斜率为匀速估计，拟合残差用于识别变速。
    double t = 0, p = 0;
    for (int i = 0; i < count_; ++i) {
      t += samples_[i].time;
      p += samples_[i].phase;
    }
    t /= count_;
    p /= count_;
    double tt = 0, tp = 0, pp = 0;
    for (int i = 0; i < count_; ++i) {
      const double dt = samples_[i].time - t, dp = samples_[i].phase - p;
      tt += dt * dt;
      tp += dt * dp;
      pp += dp * dp;
    }
    rate_ = tp / tt;
    const double rms = std::sqrt(std::max(0.0, (pp - rate_ * tp) / count_));
    confidence_ = std::clamp((0.06 - rms) / 0.025, 0.0, 1.0) * (count_ - 23) / 9.0;
  }

  // 根据拟合质量及两种角速度的一致性，融合匀速和变速模型的相位增量（rad）。
  double advance(double dt, double omega, double dynamicAdvance) const {
    const double agreement = std::clamp((1.8 - std::abs(omega - rate_)) / 1.0, 0.0, 1.0);
    return std::lerp(dynamicAdvance, dt * rate_, confidence_ * agreement);
  }

private:
  // 保存一次采样的时间（s）和展开后的相位（rad）。
  struct Sample { double time, phase; };
  std::array<Sample, 32> samples_{};
  int count_ = 0;
  double rate_ = 0, confidence_ = 0;
};

// 状态向量：[x, y, z, vx, vy, vz, yaw, vyaw, a, b, ax, az, ayaw, ay]
// xc,yc,zc 为车体旋转中心；yaw 为 0 号装甲板法向的车辆系基准角；
// 四块装甲板的法向角为 yaw + k*90°；偶数号板半径 a，奇数号板半径 b。
class VehicleEKF {
public:
  using Vec14 = Eigen::Matrix<double, 14, 1>;
  using Mat14 = Eigen::Matrix<double, 14, 14>;
  using Vec4 = Eigen::Matrix<double, 4, 1>;
  using Mat4 = Eigen::Matrix<double, 4, 4>;
  using Mat414 = Eigen::Matrix<double, 4, 14>;
  using Mat144 = Eigen::Matrix<double, 14, 4>;

  // 表示指定编号装甲板在首帧参考系中的中心（cm）和偏航角（rad）。
  struct ArmorPose {
    Vec3d center = Vec3d(0.0, 0.0, 0.0);
    double yaw = 0.0;
  };

  // 判断整车滤波器是否已有可用的车心和旋转状态。
  bool initialized() const { return initialized_; }

  // 只读访问整车的十四维状态，包含车心运动、基准相位和两组半径。
  const Vec14 &state() const { return x_; }

  // 返回整车模型中 0 号板的当前相位（rad）。
  double yaw() const { return x_(6); }

  // 根据车心、平移速度、基准相位、角速度和两组半径建轨，重置协方差与历史统计。
  void init(const Vec3d &center, const Vec3d &velocity, double yawMeas,
            double yawRate, double a, double b) {
    x_.setZero();
    x_(0) = center[0];
    x_(1) = center[1];
    x_(2) = center[2];
    x_(3) = velocity[0];
    x_(4) = velocity[1];
    x_(5) = velocity[2];
    meanVelocity_ = Eigen::Vector2d(velocity[0], velocity[2]);
    trend_ = {};
    history_ = {};
    nextHistory_ = 0;
    motionAge_ = 0.0;
    lateralBias_ = 0.0;
    residualSum_ = 0.0;
    residualCount_ = 0;
    x_(6) = wrapAngleToPi(yawMeas);
    x_(7) = yawRate;
    x_(8) = std::clamp(a, minRadiusCm, maxRadiusCm);
    x_(9) = std::clamp(b, minRadiusCm, maxRadiusCm);

    P_.setZero();
    const double centerVar =
        centerStdCm * centerStdCm;
    const double velVar =
        initialSpeedStdCmS * initialSpeedStdCmS;
    const double yawVar =
        yawStdRad * yawStdRad;
    const double yawRateVar =
        initialYawRateStdRadS * initialYawRateStdRadS;
    const double axisVar =
        radiusStdCm * radiusStdCm;
    P_(0, 0) = P_(1, 1) = P_(2, 2) = centerVar;
    P_(3, 3) = P_(4, 4) = P_(5, 5) = velVar;
    P_(6, 6) = yawVar;
    P_(7, 7) = yawRateVar;
    P_(8, 8) = P_(9, 9) = axisVar;
    P_(10, 10) = P_(11, 11) = initialAccelStdCmS2 * initialAccelStdCmS2;
    P_(12, 12) = 100.0;
    P_(13, 13) = 40.0 * 40.0;

    initialized_ = true;
  }

  // 记录上一帧的运动趋势，按实际时间推进整车状态和协方差，同帧多板只统计一次。
  void predict(double dt) {
    if (!initialized_ || !(dt > 0.0)) {
      return;
    }
    // 环形队列按时间推进一次，同一帧多块装甲板不会重复入队。
    history_[nextHistory_] = {x_, motionAge_, 1.0 - stationaryConfidence(), residualCount_ > 0};
    nextHistory_ = (nextHistory_ + 1) % history_.size();
    // 每个图像周期只计一次速度，避免同帧多块装甲板重复加权。
    const Eigen::Vector2d velocity(x_(3), x_(5));
    const double blend = -std::expm1(-dt / 0.080);
    meanVelocity_ += blend * (velocity - meanVelocity_);
    if (residualCount_) trend_.observe(motionAge_, x_(6));
    // 每帧只纳入一次后验值。双板先取平均，漏检时让机动证据自然衰减。
    const double residual = residualCount_ ? residualSum_ / residualCount_ : 0.0;
    lateralBias_ += -std::expm1(-dt / 0.032) * (residual - lateralBias_);
    residualSum_ = 0.0;
    residualCount_ = 0;
    motionAge_ += dt;
    const Mat14 F = transitionJacobian(dt);
    x_ = F * x_;
    x_(6) = wrapAngleToPi(x_(6));
    clampGeometryAndAcceleration();
    P_ = F * P_ * F.transpose() + processNoise(dt);
    P_ = 0.5 * (P_ + P_.transpose());
  }

  // 计算观测与指定编号装甲板之间的马氏距离平方，供同一先验下的候选匹配使用。
  double matchCost(const ArmorObservation &obs, int id) const {
    const auto H = observationJacobian(x_, id);
    const Vec4 z(obs.position[0], obs.position[1], obs.position[2], obs.yaw);
    Vec4 d = z - observation(x_, id);
    d(3) = wrapAngleToPi(d(3));
    const Mat4 S = H * P_ * H.transpose() + measurementNoise(obs);
    return d.dot(S.ldlt().solve(d));
  }

  // 用指定编号的板心和偏航角修正整车状态，并累计横向新息以识别机动。
  bool update(const ArmorObservation &obs, int armorIndex) {
    if (!initialized_ || armorIndex < 0 || armorIndex > 3) {
      return false;
    }
    Vec4 z;
    z << obs.position[0], obs.position[1], obs.position[2], obs.yaw;
    const Vec4 h = observation(x_, armorIndex);
    Vec4 y = z - h;
    y(3) = wrapAngleToPi(y(3));

    const Mat414 H = observationJacobian(x_, armorIndex);
    const Mat4 R = measurementNoise(obs);
    const Mat4 S = H * P_ * H.transpose() + R;
    // 对视线横向的新息做标准化，保留符号。孤立异常值不能直接拉高过程噪声。
    const Eigen::Vector4d tangent(h(2), 0, -h(0), 0);
    const double variance = tangent.dot(S * tangent);
    if (variance > 1e-9) {
      residualSum_ += std::clamp(tangent.dot(y) / std::sqrt(variance), -2.0, 2.0);
      ++residualCount_;
    }
    const Mat144 K = S.ldlt().solve(H * P_).transpose();
    x_ += K * y;
    x_(6) = wrapAngleToPi(x_(6));
    clampGeometryAndAcceleration();

    const Mat14 I_KH = Mat14::Identity() - K * H;
    P_ = I_KH * P_ * I_KH.transpose() + K * R * K.transpose();
    P_ = 0.5 * (P_ + P_.transpose());
    return true;
  }

  // 从当前整车状态还原指定编号装甲板的位姿。
  ArmorPose armorPose(int armorIndex) const {
    return armorPoseFromState(x_, armorIndex);
  }

  // 外推整车运动后还原指定板的位姿，保留当前滤波状态。
  ArmorPose armorPoseAt(int armorIndex, double aheadSeconds) const {
    return armorPoseFromState(transition(x_, clampAhead(aheadSeconds)),
                              armorIndex);
  }

  // 高速旋转时保持在车体近侧的中心线上，由相位决定发射窗口，
  // 避免云台在相邻两块装甲板中心之间来回跳跃。
  Vec3d nearSideAt(double aheadSeconds) const {
    const Vec14 future = aimStateAt(aheadSeconds);
    const double r = std::hypot(future(0), future(2));
    const double scale = 1.0 - nominalRadiusCm / std::max(r, nominalRadiusCm);
    // 车心高度用加速度模型推进，限制高低板交替产生的假升降。
    const double height = x_(1) + std::clamp(future(1) - x_(1), -1.4, 1.4);
    return Vec3d(scale * future(0), height, scale * future(2));
  }

  // 在预测时刻的四块装甲板中，返回最正对相机的板号。
  int targetArmorIndexAt(double aheadSeconds) const {
    if (!initialized_) {
      return 0;
    }
    return selectTargetArmorIndex(transition(x_, clampAhead(aheadSeconds)));
  }

  // 融合连续相位拟合与角加速度外推，预测开火窗口使用的基准相位，不改写 EKF 状态。
  double aimPhaseAt(double aheadSeconds) const {
    const double dt = clampAhead(aheadSeconds);
    // 匀速时交给长窗拟合；变速时保留当前角加速度，避免两次低通带来的滞后。
    const double advance = dt * (x_(7) + 0.5 * dt * x_(12));
    return wrapAngleToPi(x_(6) + trend_.advance(dt, x_(7), advance));
  }

  // 两次外推对齐到同一时刻，再沿视线切向叠加车心位移差和相位引起的板心位移差（cm）。
  double forecastDrift(double ahead) const {
    const auto &prev = history_[nextHistory_];
    const double lag = motionAge_ - prev.time;
    if (!prev.valid || lag <= 0.0 || lag > forecastHistoryTimeoutS) return 0.0;
    const auto p = projectCenter(x_, ahead, 1.0 - stationaryConfidence(), x_(1));
    const auto q = projectCenter(prev.state, ahead + lag, prev.weight, prev.state(1));
    const double lateral = (p.x() * q.z() - p.z() * q.x()) /
                           std::max(1.0, std::hypot(p.x(), p.z()));
    const auto phase = [](const Vec14 &x, double h) { return x(6) + h * (x(7) + 0.5 * h * x(12)); };
    // 比较短窗动态预测。相邻装甲板相差 90°，换板本身不算预测跳变。
    const double change = wrapAngleToHalfPi(phase(x_, ahead) - phase(prev.state, ahead + lag));
    return std::abs(lateral + nominalRadiusCm * std::sin(change));
  }

  // 预测到达时刻的板面朝向，并按相位不确定度收窄允许开火的角度窗口。
  bool targetArmorRecognizableAt(double aheadSeconds,
                                 double maxAngleRad) const {
    if (!initialized_) {
      return false;
    }
    Vec14 future = aimStateAt(aheadSeconds);
    future(6) = aimPhaseAt(aheadSeconds);
    const int k = selectTargetArmorIndex(future);
    const ArmorPose pose = armorPoseFromState(future, k);
    // 水平命中窗口按板宽与半径计算，竖直倾角不应缩小水平窗口。
    const double range = std::hypot(pose.center[0], pose.center[2]);
    const double cosView = (pose.center[2] * std::cos(pose.yaw) -
                            pose.center[0] * std::sin(pose.yaw)) / std::max(range, 1.0);
    // 用整车原始预测协方差保守估计相位不确定度，最多收窄四成窗口。
    const Vec14 phaseRow = transitionJacobian(clampAhead(aheadSeconds)).row(6).transpose();
    const double sigma = std::sqrt(std::max(0.0, phaseRow.dot(P_ * phaseRow)));
    const double margin = std::min(0.4 * maxAngleRad, 0.25 * sigma);
    return cosView >= std::cos(maxAngleRad - margin);
  }

private:
  // 将平滑后的车心水平速率映射为 0～1 的平移权重，抑制原地旋转时的虚假位移。
  // 此权重只参与瞄准预测和噪声调节，时间更新仍保留完整运动状态。
  double motionWeight() const {
    const double u = std::clamp((meanVelocity_.norm() - movingSpeedStart) /
                                (movingSpeedFull - movingSpeedStart), 0.0, 1.0);
    return u * u * (3.0 - 2.0 * u);
  }

  // 根据跟踪时长和平移权重估计车心静止置信度，避免刚建轨时误判为静止。
  double stationaryConfidence() const {
    const double mature = std::clamp((motionAge_ - 0.12) / 0.12, 0.0, 1.0);
    return mature * (1.0 - motionWeight());
  }

  // 只在外推时投影到速度圆盘和场地边界，观测关联仍沿用未裁剪的 EKF 先验。
  Vec14 aimStateAt(double aheadSeconds) const {
    const double dt = clampAhead(aheadSeconds);
    Vec14 future = transition(x_, dt);
    if (dt == 0) return future;
    future.head<3>() = projectCenter(x_, dt, 1.0 - stationaryConfidence(), future(1));
    return future;
  }

  // 当前后验和历史后验使用相同的速度及场地约束，按各自的时间差外推。
  static Eigen::Vector3d projectCenter(const Vec14 &state, double dt, double weight, double height) {
    const auto bounded = [](Eigen::Vector2d value, double limit) {
      const double speed = value.norm();
      if (speed > limit) value *= limit / speed;
      return value;
    };
    const Eigen::Vector2d v = bounded({state(3), state(5)}, chassisSpeedLimit);
    const Eigen::Vector2d a = bounded({state(10), state(11)}, chassisAccelLimit);
    const Eigen::Vector2d end = bounded(v + dt * a, chassisSpeedLimit);
    // 梯形积分保留转弯方向，避免简单截断位移后仍沿旧速度冲出边界。
    const Eigen::Vector2d delta = 0.5 * dt * weight * (v + end);
    const Eigen::Vector3d point(state(0) + delta.x(), height, state(2) + delta.y());
    Eigen::Vector3d world = gReferenceCameraOrientation * opticalToFlu(point);
    world.x() = std::clamp(world.x(), arenaNear, arenaFar);
    world.y() = std::clamp(world.y(), -arenaHalfWidth, arenaHalfWidth);
    return fluToOptical(gReferenceCameraOrientation.inverse() * world);
  }

  // 将非正预测时间视为当前时刻，避免向过去外推。
  static double clampAhead(double aheadSeconds) {
    return aheadSeconds > 0.0 ? aheadSeconds : 0.0;
  }

  // 按板号奇偶选取对应半径，同一对相对装甲板共用半径。
  static double radiusForIndex(const Vec14 &x, int armorIndex) {
    return (armorIndex % 2 == 0) ? x(8) : x(9);
  }

  // 用车心、基准相位、板号和半径计算该板的中心位置与朝向。
  static ArmorPose armorPoseFromState(const Vec14 &x, int armorIndex) {
    const double angle =
        x(6) + armorIndex * (std::numbers::pi / 2);
    const double radius = radiusForIndex(x, armorIndex);
    ArmorPose pose;
    pose.yaw = wrapAngleToPi(angle);
    pose.center = Vec3d(x(0) + radius * std::sin(angle), x(1),
                        x(2) - radius * std::cos(angle));
    return pose;
  }

  // 比较四块装甲板的法向与视线，选出朝向评分最高的板号。
  static int selectTargetArmorIndex(const Vec14 &x) {
    int best = 0;
    double bestFacing = -2.0;
    for (int k = 0; k < 4; ++k) {
      const ArmorPose pose = armorPoseFromState(x, k);
      const double facing = facingScore(pose.center, pose.yaw);
      if (facing > bestFacing) {
        best = k;
        bestFacing = facing;
      }
    }
    return best;
  }

  // 将给定整车状态向前推进 dt 秒，不修改滤波器内部状态。
  Vec14 transition(const Vec14 &x, double dt) const {
    return transitionJacobian(dt) * x;
  }

  // 水平平移和旋转都允许连续变速。加速度指数衰减，避免长提前量时过冲。
  static Mat14 transitionJacobian(double dt) {
    Mat14 F = Mat14::Identity();
    F(1, 4) = F(4, 13) = dt;
    F(1, 13) = 0.5 * dt * dt;
    for (int i = 0; i < 3; ++i) {
      const int p = i == 2 ? 6 : 2*i;
      const int v = i == 2 ? 7 : p+3;
      const int a = 10+i;
      const double tau = i == 2 ? 0.75 : 0.50;
      const double decay = -std::expm1(-dt/tau);
      F(p, v) = dt;
      F(p, a) = tau * (dt - tau*decay);
      F(v, a) = tau * decay;
      F(a, a) = 1.0 - decay;
    }
    return F;
  }

  // 将整车状态映射为指定装甲板的预测量测，即三维板心和水平偏航角。
  static Vec4 observation(const Vec14 &x, int armorIndex) {
    const double angle =
        x(6) + armorIndex * (std::numbers::pi / 2);
    const double radius = radiusForIndex(x, armorIndex);
    Vec4 h;
    h(0) = x(0) + radius * std::sin(angle);
    h(1) = x(1);
    h(2) = x(2) - radius * std::cos(angle);
    h(3) = wrapAngleToPi(angle);
    return h;
  }

  // 计算板心及朝向对整车状态的雅可比矩阵，供 EKF 线性化观测模型使用。
  static Mat414 observationJacobian(const Vec14 &x, int armorIndex) {
    const double angle =
        x(6) + armorIndex * (std::numbers::pi / 2);
    const double radius = radiusForIndex(x, armorIndex);
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    Mat414 H = Mat414::Zero();
    H(0, 0) = 1.0;
    H(0, 6) = radius * c;
    H(1, 1) = 1.0;
    H(2, 2) = 1.0;
    H(2, 6) = radius * s;
    H(3, 6) = 1.0;
    if (armorIndex % 2 == 0) {
      H(0, 8) = s;
      H(2, 8) = -c;
    } else {
      H(0, 9) = s;
      H(2, 9) = -c;
    }
    return H;
  }

  // 依据静止置信度和横向新息调整车心过程噪声，并分别设置相位、高度和半径噪声。
  Mat14 processNoise(double dt) const {
    Mat14 Q = Mat14::Zero();
    const double maneuver = std::clamp((std::abs(lateralBias_) - 0.12) / 0.55, 0.0, 1.0);
    const double centerJerk = std::lerp(centerJerkPsd * (1.0 - 0.98 * stationaryConfidence()),
                                        maneuverJerkPsd, maneuver * maneuver);
    setJerkNoise(Q, 0, 3, 10, dt, centerJerk);
    setJerkNoise(Q, 2, 5, 11, dt, centerJerk);
    // 车心与相位由板心位置联合约束，降低法向噪声引入的角加速度波动。
    setJerkNoise(Q, 6, 7, 12, dt, 0.36 * spinJerkPsd);
    setJerkNoise(Q, 1, 4, 13, dt, heightJerkPsd);
    Q(8, 8) = radiusNoiseCm2S * dt;
    Q(9, 9) = radiusNoiseCm2S * dt;
    return Q;
  }

  // 构造整车观测协方差，计入侧视测距误差、高低板交替及法向不确定性。
  Mat4 measurementNoise(const ArmorObservation &obs) const {
    Mat4 R = Mat4::Zero();
    // 车体离开光轴后，深度噪声在参考系 x 和 z 上相关。交替出现的
    // 高低板还会引入约 1.4 cm 高度差，不应把它当成车心竖直运动。
    R.topLeftCorner<3,3>() = positionNoise(obs);
    R(1, 1) += 0.7 * 0.7;
    // 静止车心使板心横向位移能约束相位，减小近正视时 IPPE 法向跳变的影响。
    const double yawStd = obs.heightCorrected ? yawStdRad : 0.054 + 0.066 * stationaryConfidence();
    R(3, 3) = yawStd * yawStd;
    return R;
  }

  // 对两组半径、各轴平移加速度和角加速度施加物理范围约束。
  void clampGeometryAndAcceleration() {
    x_(8) = std::clamp(x_(8), minRadiusCm, maxRadiusCm);
    x_(9) = std::clamp(x_(9), minRadiusCm, maxRadiusCm);
    x_(10) = std::clamp(x_(10), -maxAccelCmS2, maxAccelCmS2);
    x_(11) = std::clamp(x_(11), -maxAccelCmS2, maxAccelCmS2);
    x_(12) = std::clamp(x_(12), -20.0, 20.0);
    x_(13) = std::clamp(x_(13), -100.0, 100.0);
  }

  // 一帧后验的快照。仅比较真正接纳过观测的历史帧。
  struct Forecast {
    Vec14 state = Vec14::Zero();
    double time = 0, weight = 0;
    bool valid = false;
  };
  std::array<Forecast, forecastHistoryFrames> history_{};
  size_t nextHistory_ = 0;
  double lateralBias_ = 0.0;
  double residualSum_ = 0.0;
  int residualCount_ = 0;
  PhaseTrend trend_;
  Eigen::Vector2d meanVelocity_ = Eigen::Vector2d::Zero();
  double motionAge_ = 0.0;
  Vec14 x_ = Vec14::Zero();
  Mat14 P_ = Mat14::Identity();
  bool initialized_ = false;
};

// 在单装甲板 EKF 与整车中心 EKF 之间切换：
// 平移跟板心，持续旋转跟车心。双板几何可以改善初始化，不作为切换前提。
class TargetEstimator {
public:
  // 开始处理新帧，清除本帧更新标志，上一帧未见候选板时中断换板计数。
  void beginFrame() {
    if (!candidateSeen_) switchFrames_ = 0;
    candidateSeen_ = false;
    updatedThisFrame_ = false;
  }

  // 检查当前负责输出的模型是否已初始化。
  bool initialized() const {
    return vehicleMode_ ? vehicle_.initialized() : single_.initialized();
  }

  // 在每帧的检测流程结束后调用一次，覆盖没有灯条、PnP 失败及关联被拒等出口。
  // 补帧只走时间更新。用自己的预测做观测会错误地缩小协方差。
  void finishFrame(double timestamp) {
    if (!initialized() || updatedThisFrame_ || !std::isfinite(timestamp) ||
        timestamp <= lastTimestamp_) return;
    const double dt = timestamp - lastTimestamp_;
    // 邻板仍可见时保留换板候选，但不把它作为旧板的观测。
    missedFrames_ = candidateSeen_ ? 0 : missedFrames_ + 1;
    // 断续邻板可能反复清零丢帧计数。一次换板确认加一个丢帧窗口之后，
    // 仍然没有任何真实更新就清轨，避免沿着过期速度无限外推。
    const double maxCoastS = (switchConfirmFrames + resetAfterMisses) * framePeriodS;
    if (missedFrames_ >= resetAfterMisses || dt > trackTimeoutS ||
        (switchFrames_ > 0 && timestamp - lastMeasurementTime_ > maxCoastS)) {
      *this = TargetEstimator{};
      return;
    }
    // 备用模型可能已匹配邻板，本帧不能再预测第二次。
    if (warmCount_ && timestamp > warmTime_) {
      if (vehicleMode_) single_.predict(timestamp - warmTime_);
      else vehicle_.predict(timestamp - warmTime_);
      warmTime_ = timestamp;
    }
    if (vehicleMode_) vehicle_.predict(dt);
    else single_.predict(dt);
    lastTimestamp_ = timestamp;
  }
/////////////////////////////////////////////////读取函数，方便读取滤波器内部值保证不改动/////////////////////
  // 返回连续漏检帧数，仍在确认邻板时不计为完全丢失。
  int missedFrames() const { return missedFrames_; }
  // 返回最近一次真实量测被接纳的仿真时间（s），补帧不改变该值。
  double lastMeasurementTime() const { return lastMeasurementTime_; }
  // 返回最近一次量测更新后的跟踪参考点（cm），用于漏检时限制视野偏移。
  const Vec3d &lastMeasuredPosition() const { return lastMeasuredPosition_; }
  // 判断当前是否由整车模型输出预测。
  bool isVehicleMode() const { return vehicleMode_; }
  // 判断整车模型是否已建轨，包括作为备用模型运行的情况。
  bool vehicleInitialized() const { return vehicle_.initialized(); }
  // 只读访问整车滤波器，便于检查车心状态和旋转预测。
  const VehicleEKF &vehicle() const { return vehicle_; }
  // 返回主模型已推进到的仿真时间（s），包含仅预测的帧。
  double lastTimestamp() const { return lastTimestamp_; }
  // 返回当前模型累计接纳的有效观测帧数，切换时随模型一起继承。
  int observationCount() const { return observationCount_; }
  // 判断主模型本帧是否接纳了真实量测，区分量测更新与纯预测。
  bool updatedThisFrame() const { return updatedThisFrame_; }
  // 返回当前模式的参考朝向，单板取板面偏航角，整车取基准相位。
  double yaw() const {
    if (vehicleMode_ && vehicle_.initialized()) {
      return vehicle_.yaw();
    }
    return single_.initialized() ? single_.yaw() : 0.0;
  }

  // 根据当前模式检查未来时刻是否有朝向合适的装甲板。
  bool targetArmorRecognizableAt(double aheadSeconds,
                                 double maxAngleRad) const {
    if (vehicleMode_ && vehicle_.initialized()) {
      return vehicle_.targetArmorRecognizableAt(aheadSeconds, maxAngleRad);
    }
    if (!single_.initialized()) return false;
    // 外推到达时的视线。运动到大侧角时等待更正对相机的板。
    return facingScore(aimPositionAt(aheadSeconds), single_.predictedYawAt(aheadSeconds)) >=
           std::cos(maxAngleRad);
  }

  // 按当前模式预测单板中心或车体近侧中心线上的参考点（cm）。
  Vec3d predictedArmorPositionAt(double aheadSeconds) const {
    if (vehicleMode_ && vehicle_.initialized()) {
      // 变向过零期间沿用同一参考点，等低速持续达到退出阈值再回到单板。
      return vehicle_.nearSideAt(aheadSeconds);
    }
    return single_.predictedArmorPositionAt(aheadSeconds);
  }

  // 计算弹道解算所用的目标位置。单板模式额外补偿加速度，并限制水平提前位移。
  Vec3d aimPositionAt(double aheadSeconds) const {
    if (vehicleMode_ || aheadSeconds <= 0.0)
      return predictedArmorPositionAt(aheadSeconds);
    const Vec3d origin = single_.predictedArmorPositionAt(0.0);
    // 只在沿视线切向加速时收回远期的额外补偿。制动时保留响应，避免拖过头。
    const auto &x = single_.state();
    const double v = x(2) * x(3) - x(0) * x(5);
    const double a = x(2) * x(6) - x(0) * x(8);
    const double taper = v * a > 0.0
        ? std::clamp((aheadSeconds - 0.20) / 0.10, 0.0, 1.0) : 0.0;
    const double scale = std::lerp(accelLeadScale, distantLeadScale, taper);
    Vec3d delta = single_.predictedArmorPositionAt(aheadSeconds, scale) - origin;
    const double horizontal = std::hypot(delta[0], delta[2]);
    const double limit = maxPlateSpeedCmS * aheadSeconds;
    if (horizontal > limit) {
      delta[0] *= limit / horizontal;
      delta[2] *= limit / horizontal;
    }
    return origin + delta;
  }

  // 筛选有效观测、同步更新备用模型并判定模式切换，再按主模型完成关联与换板。
  void onObservations(const vector<ArmorObservation> &observations,
                      double timestamp) {
    if (observations.empty() || !std::isfinite(timestamp) ||
        (initialized() && timestamp <= lastTimestamp_) ||
        (spinPhaseValid_ && timestamp <= lastSpinTimestamp_)) {
      return;
    }

    size_t preferred = observations.size();
    double bestFacing = 0.0;
    for (size_t i = 0; i < observations.size(); ++i) {
      const auto &obs = observations[i];
      if (!finiteVec3(obs.position) || !std::isfinite(obs.yaw) ||
          !std::isfinite(obs.distance)) {
        continue;
      }
      const double score = facingScore(obs.position, obs.yaw, obs.normal);
      if (score > bestFacing) {
        preferred = i;
        bestFacing = score;
      }
    }
    if (preferred == observations.size()) {
      return;
    }
    const auto &selected = observations[preferred];
    if (!initialized() || timestamp - lastTimestamp_ > trackTimeoutS) {
      *this = TargetEstimator{};
      updateSpin(selected.yaw, timestamp);
      single_.init(selected);
      updateStandby(observations, preferred, timestamp);
      observationCount_ = 1;
      recordMeasurement(timestamp);
      return;
    }

    // 两套模型独立关联同一帧。模式判定只决定哪一套状态对外输出。
    updateSpin(selected.yaw, timestamp);
    updateStandby(observations, preferred, timestamp);
    const bool confirmed = vehicleMode_ ? spinLowDuration_ >= spinExitS
                                        : spinHighDuration_ >= spinEnterS;
    if (confirmed && warmCount_ >= 3) {
      // 原主模型留在上一帧，下一次更新从它自己的时间戳推进。
      std::swap(observationCount_, warmCount_);
      warmTime_ = lastTimestamp_;
      vehicleMode_ = !vehicleMode_;
      switchFrames_ = 0;
      spinHighDuration_ = spinLowDuration_ = 0.0;
      recordMeasurement(timestamp);
      return;
    }
    const double dt = timestamp - lastTimestamp_;
    if (vehicleMode_) {
      if (correctVehicle(observations, dt)) {
        ++observationCount_;
        recordMeasurement(timestamp);
      }
      return;
    }

    ArmorEKF predicted = single_;
    predicted.predict(dt);
    const Vec3d predictedPos = predicted.predictedArmorPositionAt(0);
    const double predictedYaw = predicted.yaw();
    const bool strict = observationCount_ >= warmupFrames && spinHighDuration_ == 0.0;
    const auto *match = matchPlate(predicted, observations, strict);
    if (!match) {
      if (isAdjacent(selected, predictedPos, predictedYaw)) bufferPlate(selected, timestamp);
      else switchFrames_ = 0;
      return;
    }
    const auto &current = *match;
    const double currentFacing = facingScore(current.position, current.yaw, current.normal);
    double bestGain = facingMargin;
    const ArmorObservation *next = nullptr;
    // 参考系 x 向右。投影到视线的水平切向，排除纯远近变化和云台自转。
    const auto &x = single_.state();
    const double lateral = (x(2)*x(3) - x(0)*x(5)) /
                           std::max(1.0, std::hypot(x(0), x(2)));
    for (const auto &other : observations) {
      if (&other == &current || !isAdjacent(other, current.position, current.yaw))
        continue;
      const double facing = facingScore(other.position, other.yaw, other.normal);
      if (!(facing > 0.0)) continue;
      double gain = facing - currentFacing;
      if (std::abs(lateral) > lateralDeadbandCmS && observationCount_ >= 8) {
        const double right = other.position[0]*current.position[2] -
                             current.position[0]*other.position[2];
        // 向左运动时选右板，反之选左板。大角度侧视时正视程度优先。
        gain += lateral*right < 0 ? trailingBonus : -trailingBonus;
      }
      if (gain > bestGain) {
        next = &other;
        bestGain = gain;
      }
    }
    if (next) {
      if (bufferPlate(*next, timestamp)) return;
    } else {
      switchFrames_ = 0;
    }
    predicted.update(current);
    single_ = predicted;
    ++observationCount_;
    recordMeasurement(timestamp);
  }

private:
  // 方位和距离先做粗筛。稳定跟踪时拒绝异常新息，起转时放宽动态误差。
  static const ArmorObservation *matchPlate(const ArmorEKF &prior,
                                             const vector<ArmorObservation> &observations,
                                             bool strict) {
    const auto pos = prior.predictedArmorPositionAt(0);
    const ArmorObservation *match = nullptr;
    double best = std::numeric_limits<double>::infinity();
    for (const auto &obs : observations) {
      if (!finiteVec3(obs.position) || !std::isfinite(obs.yaw) || !std::isfinite(obs.distance) ||
          vecDistance(obs.position, pos) > plateGateCm ||
          std::abs(wrapAngleToPi(obs.yaw - prior.yaw())) > plateGateRad) continue;
      const double cost = prior.matchCost(obs);
      if (cost < best && (!strict || cost <= maxInnovationSq)) {
        best = cost;
        match = &obs;
      }
    }
    return match;
  }

  // 记录本次真实更新的时间和参考点，结束连续漏检计数。
  void recordMeasurement(double timestamp) {
    lastTimestamp_ = lastMeasurementTime_ = timestamp;
    lastMeasuredPosition_ = predictedArmorPositionAt(0.0);
    missedFrames_ = 0;
    updatedThisFrame_ = true;
  }

  // 计算两个三维位置之间的欧氏距离，单位与输入一致。
  static double vecDistance(const Vec3d &a, const Vec3d &b) {
    const Vec3d d = a - b;
    return std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
  }

  // 由两块相邻（法向相差约 90°）的装甲板解出：
  // p_i = center + r_i*n_i, p_j = center + r_j*n_j
  // 在水平面 x-z 中解 [n_i, -n_j] * [r_i, r_j]^T = p_i - p_j。
  // 半径解仅用于中心初始化，两个半轴仍从标称值开始。
  static bool inferPair(const ArmorObservation &aObs,
                        const ArmorObservation &bObs,
                        VehicleGeometryInit &out) {
    if (!finiteVec3(aObs.position) || !finiteVec3(bObs.position)) {
      return false;
    }
    const double diff = wrapAngleToPi(bObs.yaw - aObs.yaw);
    if (std::fabs(std::fabs(diff) - std::numbers::pi / 2) >
        adjacentYawTolRad) {
      return false;
    }
    if (vecDistance(aObs.position, bObs.position) >
        adjacentDistanceCm) {
      return false;
    }
    // 题设要求车辆中心与装甲板中心等高，这里对两板 y 做一致性约束，
    // 避免把不同高度/不同车辆的装甲板误配成同一辆车。
    if (std::fabs(aObs.position[1] - bObs.position[1]) > 40.0) {
      return false;
    }

    const Eigen::Vector2d nA(std::sin(aObs.yaw), -std::cos(aObs.yaw));
    const Eigen::Vector2d nB(std::sin(bObs.yaw), -std::cos(bObs.yaw));
    const Eigen::Vector2d pA(aObs.position[0], aObs.position[2]);
    const Eigen::Vector2d pB(bObs.position[0], bObs.position[2]);
    Eigen::Matrix2d matrix;
    matrix.col(0) = nA;
    matrix.col(1) = -nB;
    if (std::fabs(matrix.determinant()) < 0.2) {
      return false;
    }
    const Eigen::Vector2d radii = matrix.fullPivLu().solve(pA - pB);
    const double rawA = radii(0);
    const double rawB = radii(1);
    const double tol = radiusToleranceCm;
    if (!(rawA > 0.0) || !(rawB > 0.0) ||
        rawA > maxRadiusCm + tol || rawB > maxRadiusCm + tol ||
        rawA < minRadiusCm - tol || rawB < minRadiusCm - tol) {
      return false;
    }
    const double a = std::clamp(rawA, minRadiusCm, maxRadiusCm);
    const double cx = aObs.position[0] - a * nA(0);
    const double cz = aObs.position[2] - a * nA(1);
    const double cy = 0.5 * (aObs.position[1] + bObs.position[1]);
    if (!std::isfinite(cx) || !std::isfinite(cy) ||
        !std::isfinite(cz) || cz <= 0.0) {
      return false;
    }
    out.center = Vec3d(cx, cy, cz);
    out.yaw = wrapAngleToPi(aObs.yaw);
    return true;
  }

  // 以选中的装甲板为种子，找同一辆车的一块合法邻板；取两板中心最近的一对。
  static bool findVehiclePair(const vector<ArmorObservation> &observations,
                              size_t seed,
                              VehicleGeometryInit &out) {
    bool found = false;
    double bestDistance = std::numeric_limits<double>::max();
    for (size_t i = 0; i < observations.size(); ++i) {
      if (i == seed) {
        continue;
      }
      VehicleGeometryInit candidate;
      if (!inferPair(observations[seed], observations[i], candidate)) {
        continue;
      }
      const double distance =
          vecDistance(observations[seed].position, observations[i].position);
      if (!found || distance < bestDistance) {
        found = true;
        bestDistance = distance;
        out = candidate;
      }
    }
    return found;
  }

  // 检查板面朝向差是否接近 90° 且板心间距合理，判断是否为相邻板。
  static bool isAdjacent(const ArmorObservation &obs, const Vec3d &pos, double yaw) {
    const double gap = std::abs(wrapAngleToPi(obs.yaw - yaw));
    return std::abs(gap - std::numbers::pi / 2) < adjacentYawTolRad &&
           vecDistance(obs.position, pos) < adjacentDistanceCm;
  }

  // 候选板独立逐帧更新。确认时直接接管，等价于按时间顺序回放全部候选量测。
  bool bufferPlate(const ArmorObservation &obs, double timestamp) {
    const double dt = timestamp - pendingTime_;
    if (switchFrames_ == 0 || dt > 0.025 ||
        std::abs(wrapAngleToPi(obs.yaw - pendingYaw_)) > plateGateRad ||
        vecDistance(obs.position, pendingPosition_) > plateGateCm) {
      // 同车平移时两板共享水平速度。起转、旧轨迹过期或速度异常时独立起步。
      const auto &x = single_.state();
      const bool steady = observationCount_ >= warmupFrames && std::abs(spinRate_) < spinExitRadS &&
                          timestamp - lastMeasurementTime_ <= resetAfterMisses * framePeriodS &&
                          std::hypot(x(3), x(5)) <= maxPlateSpeedCmS;
      pending_.init(obs, steady ? Vec3d(x(3), 0, x(5)) : Vec3d());
      switchFrames_ = 0;
    } else {
      pending_.predict(dt);
      pending_.update(obs);
    }
    candidateSeen_ = pending_.initialized();
    if (!candidateSeen_) {
      switchFrames_ = 0;
      return false;
    }
    pendingTime_ = timestamp;
    pendingPosition_ = obs.position;
    pendingYaw_ = obs.yaw;
    if (++switchFrames_ < switchConfirmFrames) return false;
    switchFrames_ = 0;
    single_ = pending_;
    observationCount_ = switchConfirmFrames;
    recordMeasurement(timestamp);
    return true;
  }

  // 更新备用模型的先验和观测计数。原板失配时按车体运动估计新板速度。
  void updateStandby(const vector<ArmorObservation> &observations,
                     size_t preferred, double timestamp) {
    const auto &plate = observations[preferred];
    const double dt = timestamp - warmTime_;
    const bool resume = warmCount_ > 0 && dt > 0.0 && dt <= 0.04;
    if (!vehicleMode_) {
      if (!resume || !correctVehicle(observations, dt)) {
        VehicleGeometryInit geometry;
        if (!findVehiclePair(observations, preferred, geometry)) {
          geometry.yaw = plate.yaw;
          geometry.center = plate.position - nominalRadiusCm *
              Vec3d(sin(plate.yaw), 0, -cos(plate.yaw));
        }
        vehicle_.init(geometry.center, {}, geometry.yaw, spinRate_, nominalRadiusCm, nominalRadiusCm);
        warmCount_ = 0;
      }
    } else {
      // 原板仍在视野内时保持身份，邻板重新建轨，避免混用两板量测。
      const ArmorObservation *match = nullptr;
      if (resume) {
        single_.predict(dt);
        match = matchPlate(single_, observations, true);
      }
      if (match) {
        single_.update(*match);
      } else {
        // 按刚体运动从车心推到板心，避免高速换板时从零速起步。
        const auto &x = vehicle_.state();
        const double tangential = nominalRadiusCm * x(7);
        const Vec3d velocity(x(3) + tangential * std::cos(plate.yaw), 0,
                             x(5) + tangential * std::sin(plate.yaw));
        single_.init(plate, velocity);
        warmCount_ = 0;
      }
    }
    warmTime_ = timestamp;
    ++warmCount_;
  }

  // 将朝向差按 90° 周期归一化，平滑估计角速度并分别累计起转与停转时间。
  void updateSpin(double yawMeas, double timestamp) {
    const double phase = wrapAngleToHalfPi(yawMeas);
    if (!spinPhaseValid_) {
      lastSpinPhase_ = phase;
      lastSpinTimestamp_ = timestamp;
      spinPhaseValid_ = true;
      return;
    }
    const double oldPhase = lastSpinPhase_;
    lastSpinPhase_ = phase;
    const double dt = timestamp - lastSpinTimestamp_;
    lastSpinTimestamp_ = timestamp;
    if (dt <= 1e-4) {
      return;
    }
    if (dt > 0.04) {
      spinRate_ = 0.0;
      spinHighDuration_ = 0.0;
      spinLowDuration_ = 0.0;
      return;
    }
    const double delta = wrapAngleToHalfPi(phase - oldPhase);
    // 按时间平滑相位差，不能让单帧 IPPE 跳解决定是否进入整车模式。
    const double instantaneousRate = std::clamp(delta / dt, -30.0, 30.0);
    spinRate_ += -std::expm1(-dt / 0.045) * (instantaneousRate - spinRate_);
    if (std::fabs(spinRate_) > spinEnterRadS) {
      spinHighDuration_ += dt;
    } else {
      spinHighDuration_ = 0.0;
    }
    if (std::fabs(spinRate_) < spinExitRadS) {
      spinLowDuration_ += dt;
    } else {
      spinLowDuration_ = 0.0;
    }
  }

  // 先在同一个先验上匹配，最后按板号更新。航向门限小于 45°，
  // 四个 90° 扇区互斥，每个观测至多归属一块板，每块板只取最优观测。
  bool correctVehicle(const vector<ArmorObservation> &observations, double dt) {
    VehicleEKF predicted = vehicle_;
    predicted.predict(dt);
    std::array<const ArmorObservation *, 4> matched{};
    std::array<double, 4> costs;
    const bool strict = (vehicleMode_ ? observationCount_ : warmCount_) >= warmupFrames;
    costs.fill(strict ? maxInnovationSq : std::numeric_limits<double>::infinity());
    for (const auto &obs : observations) {
      if (!finiteVec3(obs.position) || !std::isfinite(obs.yaw)) continue;
      const double phase = wrapAngleToPi(obs.yaw - predicted.yaw());
      const int sector = std::lround(phase / (std::numbers::pi / 2));
      const int id = (sector + 4) % 4;
      const auto pose = predicted.armorPose(id);
      if (std::abs(wrapAngleToPi(obs.yaw - pose.yaw)) > vehicleGateRad ||
          vecDistance(obs.position, pose.center) > vehicleGateCm) continue;
      const double cost = predicted.matchCost(obs, id);
      if (cost < costs[id]) {
        costs[id] = cost;
        matched[id] = &obs;
      }
    }
    bool updated = false;
    for (int id = 0; id < 4; ++id) {
      if (matched[id]) updated |= predicted.update(*matched[id], id);
    }
    if (updated) vehicle_ = predicted;
    return updated;
  }

  int warmCount_ = 0;
  double warmTime_ = 0.0;
  ArmorEKF single_;
  VehicleEKF vehicle_;
  bool vehicleMode_ = false;
  double lastTimestamp_ = 0.0;
  int observationCount_ = 0;
  bool updatedThisFrame_ = false;

  bool spinPhaseValid_ = false;
  double lastSpinPhase_ = 0.0;
  double lastSpinTimestamp_ = 0.0;
  double spinRate_ = 0.0;
  double spinHighDuration_ = 0.0;
  double spinLowDuration_ = 0.0;
  int missedFrames_ = 0;
  double lastMeasurementTime_ = 0.0;
  Vec3d lastMeasuredPosition_{};
  ArmorEKF pending_;
  Vec3d pendingPosition_{};
  double pendingTime_ = 0.0, pendingYaw_ = 0.0;
  bool candidateSeen_ = false;
  int switchFrames_ = 0;
};

// 保存一帧控制结果，包括指令有效性、开火建议、绝对目标角和角速度前馈。
struct MpcControl {
  bool valid = false;
  bool fire = false;
  double yawWorldDeg = 0.0;     // 绝对世界偏航角（向左为正，deg）
  double pitchWorldDeg = 0.0;   // 绝对世界俯仰角（低头为正，deg）
  double yawVelWorldRadps = 0.0;   // 世界偏航角速度前馈（向左为正，rad/s）
  double pitchVelWorldRadps = 0.0; // 世界俯仰角速度前馈（低头为正，rad/s）
};

// 单轴线性 MPC。角度指令沿限速参考轨迹移动，优化量是叠加到仿真 PID 的角速度。
// 位置误差以 rad / framePeriodS 表示，和前馈同量纲。仅执行首项，下一帧重新求解。
class AxisMpc {
  static constexpr int horizon = 10;  // 每轴预测步数，按标称 4 ms 步长覆盖 40 ms
  static constexpr double kp = 50.0, kd = 0.1;  // 仿真云台的比例和微分增益，与 simulator/config.toml 一致，积分增益为 0
  using Sequence = std::array<double, horizon>;
  Sequence rates_{};
  double lastRate_ = 0.0;

  // 单位前馈对随后各步角度的影响。PD 产生二阶递推，两轴共用。
  static constexpr Sequence impulse() {
    Sequence h{1.0};
    for (int i = 1; i < horizon; ++i)
      h[i] = (1.0 - kp * framePeriodS - kd) * h[i-1] + kd * (i > 1 ? h[i-2] : 0.0);
    return h;
  }

public:
  // 用限速参考轨迹预测单轴响应，通过有界坐标下降求解前馈序列，返回首步角速度（rad/s）。
  double solve(double measured, double first, double goal,
               double velocity, double delay, double slew, double bound, bool reset) {
    if (reset) {
      rates_.fill(velocity);
      lastRate_ = velocity;
    }
    // 图像姿态滞后于指令接收时刻，用上一指令下的一阶闭环响应外推。
    const double predicted = measured + (-measured + lastRate_ / kp) *
        (-std::expm1(-kp * delay));
    double x = predicted / framePeriodS;
    double error = -x;
    double setpoint = first;
    Sequence residual{};
    for (int i = 0; i < horizon; ++i) {
      const double ref = goal + i * framePeriodS * velocity;
      if (i) setpoint += std::clamp(ref - setpoint, -slew * framePeriodS, slew * framePeriodS);
      rates_[i] = rates_[std::min(i + 1, horizon - 1)];
      const double nextError = setpoint / framePeriodS - x;
      x += kp * framePeriodS * nextError + kd * (nextError - error) + rates_[i];
      error = nextError;
      residual[i] = x - (ref / framePeriodS + velocity);
    }

    // min Σ(跟踪误差² + effort*(u-v)² + smooth*Δu²)，约束 |u| <= bound。
    // 移位热启动，固定三轮坐标下降，每次更新后同步修正未来残差。
    static constexpr auto h = impulse();
    constexpr double effort = 2.0, smooth = 1.0;  // effort 惩罚前馈偏离参考角速度，smooth 惩罚相邻步前馈跳变
    for (int pass = 0; pass < 3; ++pass) {
      for (int i = 0; i < horizon; ++i) {
        const double u = rates_[i];
        double gradient = effort * (u - velocity) + smooth * (u - (i ? rates_[i-1] : lastRate_));
        double diagonal = effort + smooth;
        if (i + 1 < horizon) {
          gradient += smooth * (u - rates_[i+1]);
          diagonal += smooth;
        }
        for (int j = i; j < horizon; ++j) {
          gradient += h[j-i] * residual[j];
          diagonal += h[j-i] * h[j-i];
        }
        rates_[i] = std::clamp(u - gradient / diagonal, -bound, bound);
        for (int j = i; j < horizon; ++j)
          residual[j] += h[j-i] * (rates_[i] - u);
      }
    }
    lastRate_ = rates_[0];
    return lastRate_;
  }
};


// 结合目标预测、弹道解算和双轴 MPC，生成绝对角指令与开火建议。
class ArmorMpc {
public:
  // 加速度估计偏差引起的位移误差与时间平方成正比。运动越明显、预测越远，
  // 留给后续机会的热量越多。没有运行状态时保留原有判定，不影响跟踪输出。
  static bool heatAvailable(double horizon, double speed, double drift,
                            const TalosIpc::RuntimeState &runtime) {
    if (!runtime.launcher_enabled || runtime.heat_limit == 0.0f) return true;
    if (!std::isfinite(horizon) || !std::isfinite(speed) || !std::isfinite(drift) ||
        !std::isfinite(runtime.current_heat) || !std::isfinite(runtime.heat_limit)) return false;
    const double risk = std::clamp((horizon * horizon - reserveStartS * reserveStartS) /
        (reserveFullS * reserveFullS - reserveStartS * reserveStartS), 0.0, 1.0);
    const double moving = std::clamp((speed - movingSpeedStart) /
                                     (movingSpeedFull - movingSpeedStart), 0.0, 1.0);
    // 预测分歧用半个板宽归一化，超过半宽且车心正在移动时暂缓一帧。
    const double unstable = std::clamp(drift / halfPlateWidthCm, 0.0, 1.0);
    const double reserve = maxHeatReserve * std::lerp(risk, unstable, forecastDriftWeight) *
                           moving * runtime.heat_limit;
    if (moving > 0.5 && drift > halfPlateWidthCm) return false;
    return runtime.current_heat + shotHeat + reserve < runtime.heat_limit;
  }

  // 计算本帧瞄准点和参考角速度，限制云台指令变化，再检查开火条件。
  MpcControl plan(const TargetEstimator &target, double targetAgeS,
                  double frameTimestamp, bool freshObservation,
                  const TalosIpc::RuntimeState &runtime = {}) {
    MpcControl command;
    if (!target.initialized() || !(targetAgeS >= 0.0) ||
        targetAgeS > trackTimeoutS) {
      return command;
    }

    // 图像到接收指令与接收到云台转动之间存在两个延迟。发射请求只经历前者。
    const double aimAhead = targetAgeS + gimbalResponseS;
    // 当前击打点（精确 RK4 空气阻力 + 重力弹道求解）
    Vec3d hitRefNow;
    double yawWorldNow = 0.0;
    double pitchWorldNow = 0.0;
    double flightTimeNow = 0.0;
    if (!solveWorldAimAt(target, aimAhead, hitRefNow, yawWorldNow,
                         pitchWorldNow, flightTimeNow)) {
      return command;
    }

    // 漏检时以最后一次实际更新的位置限制视野，不能让护栏跟着失控的外推一起移动。
    const double stale = std::max(0.0, frameTimestamp - target.lastMeasurementTime());
    if (stale > trackTimeoutS) {
      return command;
    }
    const double leadWeight = std::clamp(1.0 - (stale - 0.024) / 0.080, 0.0, 1.0);
    // 限制瞄准点相对参考方向的偏角，漏检时间越长，保留的提前量越小。
    const auto guardView = [&](double ahead, double &yaw, double &pitch) {
      const Vec3d ref = freshObservation ? target.predictedArmorPositionAt(ahead)
                                         : target.lastMeasuredPosition();
      const Eigen::Vector3d world = gReferenceCameraOrientation *
          opticalToFlu(Eigen::Vector3d(ref[0], ref[1], ref[2]));
      const double horiz = std::hypot(world.x(), world.y());
      if (!world.allFinite() || horiz <= 1.0) {
        return false;
      }
      const double centerYaw = std::atan2(world.y(), world.x());
      const double centerPitch = -std::atan2(world.z(), horiz);
      const double yawLimit = maxYawLeadDeg * degToRad;
      const double pitchLimit = maxPitchLeadDeg * degToRad;
      yaw = wrapAngleToPi(centerYaw + leadWeight *
          std::clamp(wrapAngleToPi(yaw - centerYaw), -yawLimit, yawLimit));
      pitch = centerPitch + leadWeight *
          std::clamp(pitch - centerPitch, -pitchLimit, pitchLimit);
      return true;
    };
    if (!guardView(aimAhead, yawWorldNow, pitchWorldNow)) {
      return command;
    }

    // 两次求解用同一套视野约束，防止前馈在边界处产生尖峰。
    double yawWorldNext = yawWorldNow;
    double pitchWorldNext = pitchWorldNow;
    double flightTimeNext = flightTimeNow;
    Vec3d hitRefNext = hitRefNow;
    const double ffDt = 0.010;
    const bool nextValid =
        solveWorldAimAt(target, aimAhead + ffDt, hitRefNext, yawWorldNext,
                        pitchWorldNext, flightTimeNext) &&
        guardView(aimAhead + ffDt, yawWorldNext, pitchWorldNext);

    // 相邻两次求解可能选中了不同的板。跨板位置差不代表角速度。
    const bool suppressFF = !nextValid || cv::norm(hitRefNext - hitRefNow) > 15.0;
    const double yawVelWorld = suppressFF ? 0.0 : std::clamp(
        wrapAngleToPi(yawWorldNext - yawWorldNow) / ffDt, -3.5, 3.5);
    const double pitchVelWorld = suppressFF ? 0.0 : std::clamp(
        (pitchWorldNext - pitchWorldNow) / ffDt, -1.2, 1.2);

    // 计算当前相机系下的瞄准误差（用于开火判定）
    const Eigen::Vector3d aimWorldDir(
        std::cos(pitchWorldNow) * std::cos(yawWorldNow),
        std::cos(pitchWorldNow) * std::sin(yawWorldNow),
        -std::sin(pitchWorldNow));
    const Eigen::Vector3d aimCurFlu =
        gCurrentCameraOrientationReady
            ? (gCurrentCameraOrientation.inverse() * aimWorldDir)
            : aimWorldDir;
    const Eigen::Vector3d aimCurOpt = fluToOptical(aimCurFlu);
    double leadYaw = 0.0;
    double leadPitch = 0.0;
    if (!anglesFromPosition(Vec3d(aimCurOpt.x() * 100.0, aimCurOpt.y() * 100.0,
                                  aimCurOpt.z() * 100.0),
                            leadYaw, leadPitch)) {
      return command;
    }

    const double distanceM = cv::norm(hitRefNow) * 0.01;

    command.valid = true;
    // 桥接器发送绝对角，必须在这条实际输出路径上限速。短时重捕获保留上次指令。
    const double elapsed = frameTimestamp - lastCommandTime_;
    const bool continuous = elapsed > 0.0 && elapsed <= trackTimeoutS;
    const double step = continuous ? std::min(elapsed, maxCommandStepS) : framePeriodS;
    const Eigen::Vector3d forward = gCurrentCameraOrientation * Eigen::Vector3d::UnitX();
    const double yaw = std::atan2(forward.y(), forward.x());
    const double pitch = -std::atan2(forward.z(), std::hypot(forward.x(), forward.y()));
    const double prevYaw = continuous ? lastCommandYaw_ : yaw;
    const double prevPitch = continuous ? lastCommandPitch_ : pitch;
    const double dy = wrapAngleToPi(yawWorldNow - prevYaw);
    const double dp = pitchWorldNow - prevPitch;
    const double maxYawStep = maxYawRateDegS * degToRad * step;
    const double maxPitchStep = maxPitchRateDegS * degToRad * step;
    const bool limited = std::abs(dy) > maxYawStep || std::abs(dp) > maxPitchStep;
    lastCommandYaw_ = wrapAngleToPi(prevYaw + std::clamp(dy, -maxYawStep, maxYawStep));
    lastCommandPitch_ = std::clamp(prevPitch + std::clamp(dp, -maxPitchStep, maxPitchStep),
                                   -44.0 * degToRad, 44.0 * degToRad);
    lastCommandTime_ = frameTimestamp;
    command.yawWorldDeg = lastCommandYaw_ * radToDeg;
    command.pitchWorldDeg = lastCommandPitch_ * radToDeg;
    // 以上一指令为局部原点，避免 yaw 跨 ±π 时误判为整圈转动。
    const bool reset = !continuous || elapsed > maxCommandStepS ||
                       vehicleMode_ != target.isVehicleMode() || resetMpc_;
    vehicleMode_ = target.isVehicleMode();
    resetMpc_ = suppressFF || !freshObservation;
    if (!resetMpc_) {
      const double delay = std::clamp(targetAgeS - stale, 0.0, maxCommandStepS);
      command.yawVelWorldRadps = yawMpc_.solve(wrapAngleToPi(yaw - prevYaw),
          wrapAngleToPi(lastCommandYaw_ - prevYaw), dy, yawVelWorld, delay,
          maxYawRateDegS * degToRad, 3.5, reset);
      command.pitchVelWorldRadps = pitchMpc_.solve(pitch - prevPitch,
          lastCommandPitch_ - prevPitch, dp, pitchVelWorld, delay,
          maxPitchRateDegS * degToRad, 1.2, reset);
    }

    // 开火判定：当前瞄准点误差、距离、预热和射频硬约束。
    const double tolRad = aimToleranceDeg * degToRad;
    const bool inRange = distanceM <= maxRangeM;
    const bool aimOk = !limited && std::fabs(leadYaw) <= tolRad &&
                       std::fabs(leadPitch) <= tolRad;
    // 云台连续跟随当前解。只有满足发射前提时才求出膛后的拦截时刻。
    if (!freshObservation || target.observationCount() < warmupFrames ||
        !inRange || !aimOk || frameTimestamp - lastFireTime_ < minShotIntervalS)
      return command;

    const double launchAhead = targetAgeS + launchDelayS;
    double arrival = launchAhead + flightTimeNow;
    double window = maxFacingDeg * degToRad;
    if (target.isVehicleMode()) {
      arrival = arrivalAtLaunch(target, launchAhead, flightTimeNow);
      if (!std::isfinite(arrival)) return command;
      const auto &state = target.vehicle().state();
      const double drift = target.vehicle().forecastDrift(arrival);
      if (!heatAvailable(arrival, std::hypot(state(3), state(5)), drift, runtime)) return command;
      // 收紧窗口的前沿，避开一进入相位窗口就发射造成的系统性偏早。
      window = std::atan2(halfPlateWidthCm * 0.42, nominalRadiusCm);
    }
    if (std::isfinite(arrival) && target.targetArmorRecognizableAt(arrival, window)) {
      command.fire = true;
      lastFireTime_ = frameTimestamp;
    }
    return command;
  }

  // 沿用本帧 RK4 解，只迭代等待出膛引起的飞行时间差，避免第三次完整弹道求解。
  static double arrivalAtLaunch(const TargetEstimator &target, double launchAhead,
                                double flightTime) {
    const double initial = launchAhead + flightTime;
    const double aimAhead = initial - launchDelayS + gimbalResponseS;
    const double base = bulletFlightTime(cv::norm(target.aimPositionAt(aimAhead)) * .01);
    double arrival = initial;
    for (int i = 0; i < 4; ++i) {
      const double range = cv::norm(target.aimPositionAt(arrival)) * .01;
      if (!std::isfinite(range) || range > maxRangeM) return std::numeric_limits<double>::quiet_NaN();
      const double next = initial + (bulletFlightTime(range) - base);
      if (std::abs(next - arrival) < 0.0001) return next;
      arrival = next;
    }
    return arrival;
  }

private:
  // 在二次空气阻力 + 重力下用 RK4 精确模拟弹丸到达水平距离 horizM 时的高度与飞行时间
  static void simulateBallisticRK4(double horizM, double pitchUpRad,
                                   double &outZ, double &outTime) {
    double x = 0.0;
    double z = 0.0;
    double vx = bulletSpeedMps * std::cos(pitchUpRad);
    double vz = bulletSpeedMps * std::sin(pitchUpRad);
    const double k = dragPerM;
    const double g = gravityMps2;
    const double dt = 0.002;
    double t = 0.0;

    for (int step = 0; step < 300; ++step) {
      // 按当前水平和竖直速度计算空气阻力与重力产生的加速度（m/s²）。
      auto accel = [k, g](double cvx, double cvz, double &ax, double &az) {
        // 速度受初速与积分区间约束，平方和远小于 double 上限。
        const double spd = std::sqrt(cvx * cvx + cvz * cvz);
        ax = -k * spd * cvx;
        az = -g - k * spd * cvz;
      };
      double ax1, az1, ax2, az2, ax3, az3, ax4, az4;
      accel(vx, vz, ax1, az1);
      accel(vx + 0.5 * dt * ax1, vz + 0.5 * dt * az1, ax2, az2);
      accel(vx + 0.5 * dt * ax2, vz + 0.5 * dt * az2, ax3, az3);
      accel(vx + dt * ax3, vz + dt * az3, ax4, az4);
      const double nx = x + vx * dt;
      const double nz = z + vz * dt;
      vx += (dt / 6.0) * (ax1 + 2.0 * ax2 + 2.0 * ax3 + ax4);
      vz += (dt / 6.0) * (az1 + 2.0 * az2 + 2.0 * az3 + az4);
      t += dt;
      if (nx >= horizM || vx <= 1e-3) {
        const double dx = nx - x;
        const double alpha = (dx > 1e-9) ? std::clamp((horizM - x) / dx, 0.0, 1.0) : 0.0;
        outZ = z + alpha * (nz - z);
        outTime = t - (1.0 - alpha) * dt;
        return;
      }
      x = nx;
      z = nz;
    }
    outZ = z;
    outTime = t;
  }

  // 求解仰角与飞行时间。快速迭代不收敛时，仍在原区间执行二分。
  static bool solveBallisticPitchAndTime(double horizM, double dzM,
                                         double &pitchUpRad,
                                         double &flightTimeS) {
    if (!(horizM > 0.05) || !std::isfinite(horizM) || !std::isfinite(dzM)) {
      return false;
    }
    const double direct = std::atan2(dzM, horizM);
    double lo = std::max(-0.78, direct - 0.10);
    double hi = std::min(0.78, direct + 0.35);
    double zOut = 0.0, tOut = 0.0;

    // 无阻力近似提供初值，首步用几何斜率，后续由割线更新。
    double pitch = direct + 0.5 * gravityMps2 * horizM /
                                (bulletSpeedMps * bulletSpeedMps);
    double slope = horizM + dzM * dzM / horizM;
    double previousPitch = 0.0, previousError = 0.0;
    for (int k = 0; k < 4 && pitch > lo && pitch < hi; ++k) {
      simulateBallisticRK4(horizM, pitch, zOut, tOut);
      const double error = zOut - dzM;
      if (std::abs(error) <= 1e-6 * horizM && std::isfinite(tOut)) {
        pitchUpRad = pitch;
        flightTimeS = std::clamp(tOut, 0.0, maxLeadS);
        return true;
      }
      if (k > 0 && std::abs(pitch - previousPitch) > 1e-10) {
        slope = (error - previousError) / (pitch - previousPitch);
      }
      if (!(slope > 0.0) || !std::isfinite(slope)) break;
      previousPitch = pitch;
      previousError = error;
      pitch -= error / slope;
    }
    for (int iter = 0; iter < 16; ++iter) {
      const double mid = 0.5 * (lo + hi);
      simulateBallisticRK4(horizM, mid, zOut, tOut);
      if (zOut < dzM) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    pitchUpRad = 0.5 * (lo + hi);
    flightTimeS = std::clamp(tOut, 0.0, maxLeadS);
    return std::isfinite(pitchUpRad) && std::isfinite(flightTimeS);
  }

  // 在世界 FLU 系下迭代求解：target(fireAhead + t_f) 与 RK4 弹道相交的绝对 yaw/pitch
  static bool solveWorldAimAt(const TargetEstimator &target, double fireAheadS,
                              Vec3d &hitRef, double &yawWorldRad,
                              double &pitchWorldRad, double &flightTimeS) {
    if (!gReferenceCameraOrientationReady) {
      return false;
    }
    const Vec3d firstRef = target.aimPositionAt(fireAheadS);
    if (!finiteVec3(firstRef)) {
      return false;
    }
    // 用相邻解作为前馈初值，保留相同的 RK4 迭代和收敛条件。
    double flightTime = flightTimeS > 0.0 ? flightTimeS : bulletFlightTime(cv::norm(firstRef) * 0.01);
    double pitchUp = 0.0;
    Vec3d predRef = firstRef;
    for (int iter = 0; iter < 6; ++iter) {
      predRef = target.aimPositionAt(fireAheadS + flightTime);
      if (!finiteVec3(predRef)) {
        return false;
      }
      const Eigen::Vector3d worldCm =
          gReferenceCameraOrientation *
          opticalToFlu(Eigen::Vector3d(predRef[0], predRef[1], predRef[2]));
      const double horizM = std::hypot(worldCm.x(), worldCm.y()) * 0.01;
      const double dzM = worldCm.z() * 0.01;
      double nextFlightTime = flightTime;
      if (!solveBallisticPitchAndTime(horizM, dzM, pitchUp, nextFlightTime)) {
        return false;
      }
      if (std::fabs(nextFlightTime - flightTime) < 2e-4) {
        flightTime = nextFlightTime;
        break;
      }
      flightTime = nextFlightTime;
    }
    hitRef = predRef;
    const Eigen::Vector3d worldCm =
        gReferenceCameraOrientation *
        opticalToFlu(Eigen::Vector3d(hitRef[0], hitRef[1], hitRef[2]));
    yawWorldRad = std::atan2(worldCm.y(), worldCm.x());
    pitchWorldRad = -pitchUp; // Task.md 约定：抬头为负，低头为正
    flightTimeS = flightTime;
    return std::isfinite(yawWorldRad) && std::isfinite(pitchWorldRad);
  }
  // 相机系 +x 向右、+y 向下、+z 向前；返回目标相对当前视轴的 yaw/pitch 角。
  static bool anglesFromPosition(const Vec3d &p, double &yaw, double &pitch) {
    if (!finiteVec3(p) || !(p[2] > 1.0)) {
      return false;
    }
    yaw = std::atan2(p[0], p[2]);
    pitch = std::atan2(p[1], std::hypot(p[0], p[2]));
    return true;
  }

  // 二次空气阻力模型下，弹丸飞行距离 distanceM 所需的飞行时间。
  static double bulletFlightTime(double distanceM) {
    if (!(distanceM > 0.0) ||
        !(bulletSpeedMps > 0.0)) {
      return 0.0;
    }
    double time = 0.0;
    if (dragPerM > 1e-12) {
      const double kd = dragPerM * distanceM;
      if (kd > 40.0) {
        return maxLeadS;
      }
      // dv/dt = -k v^2 -> s(t) = ln(1 + k v0 t) / k
      time = std::expm1(kd) /
             (dragPerM * bulletSpeedMps);
    } else {
      time = distanceM / bulletSpeedMps;
    }
    return std::clamp(time, 0.0, maxLeadS);
  }

  AxisMpc yawMpc_, pitchMpc_;
  bool resetMpc_ = true, vehicleMode_ = false;
  double lastCommandTime_ = -1.0e9;
  double lastCommandYaw_ = 0.0;
  double lastCommandPitch_ = 0.0;
  double lastFireTime_ = -1.0e9;
};

static TargetEstimator target;
static ArmorMpc mpc;
static PlateHeight plateHeight;

// 将旋转矩形四个顶点归一化为：0左上 1左下 2右下 3右上
// 先按 y 分出上下两对，再各自按 x 分出左右，避免灯条略微右倾时左下角被误判为左上角
static void normalizeRectPoints(const RotatedRect &r, Point2f pt[4]) {
  Point2f q[4];
  r.points(q);
  // 先按纵坐标、再按横坐标排序，确定上下两组顶点。
  sort(q, q + 4, [](const Point2f &a, const Point2f &b) {
    return a.y < b.y || (a.y == b.y && a.x < b.x);
  });
  if (q[0].x > q[1].x) {
    swap(q[0], q[1]);
  }
  if (q[2].x > q[3].x) {
    swap(q[2], q[3]);
  }
  pt[0] = q[0]; // 左上
  pt[1] = q[2]; // 左下
  pt[2] = q[3]; // 右下
  pt[3] = q[1]; // 右上
}

// 判断两个灯条是否满足配对条件，满足则返回中心间距与较长灯条长度之比
static double lightBarPairRatio(const Point2f a[4], const Point2f b[4]) {
  Point2f ea(0, 0), eb(0, 0);
  double la = 0.0, lb = 0.0;
  for (int k = 0; k < 4; ++k) {
    const Point2f v = a[(k + 1) % 4] - a[k];
    const double len = norm(v);
    if (len > la) {
      la = len;
      ea = v;
    }
  }
  for (int k = 0; k < 4; ++k) {
    const Point2f v = b[(k + 1) % 4] - b[k];
    const double len = norm(v);
    if (len > lb) {
      lb = len;
      eb = v;
    }
  }
  if (la < minLightLengthPx || lb < minLightLengthPx) {
    return -1.0;
  }
  if (min(la, lb) / max(la, lb) < minLengthRatio) {
    return -1.0;
  }
  ea *= static_cast<float>(1.0 / la);
  eb *= static_cast<float>(1.0 / lb);
  if (fabs(ea.x * eb.y - ea.y * eb.x) > maxAngleSin) {
    return -1.0;
  }

  const Point2f ca = (a[0] + a[1] + a[2] + a[3]) * 0.25f;
  const Point2f cb = (b[0] + b[1] + b[2] + b[3]) * 0.25f;
  const Point2f cd = cb - ca;
  const double cl = norm(cd);
  if (cl < 1e-6) {
    return -1.0;
  }
  const double c1 = fabs((cd.x * ea.x + cd.y * ea.y) / cl);
  const double c2 = fabs((cd.x * eb.x + cd.y * eb.y) / cl);
  if (max(c1, c2) > maxSkewCos) {
    return -1.0;
  }
  return cl / max(la, lb);
}

// 装甲板内部应有白/灰色数字。把候选装甲板透视展开到固定小图后，统计
// 中央区域低饱和度亮像素；只靠灯条几何会把不同板的灯条误配成近目标。
static bool looksLikeArmorDigit(const Mat &img, const Point2f corners[4]) {
  if (img.empty() || img.type() != CV_8UC3) {
    return false;
  }
  const Point2f src[4] = {corners[0], corners[2], corners[3], corners[1]};
  const Point2f dst[4] = {Point2f(0.0f, 0.0f), Point2f(63.0f, 0.0f),
                          Point2f(63.0f, 31.0f), Point2f(0.0f, 31.0f)};
  const Mat transform = getPerspectiveTransform(src, dst);
  // 保留原变换和采样原点，仅生成统计窗口所需的行列。
  static thread_local Mat patch, hsv;
  warpPerspective(img, patch, transform, Size(56, 27), INTER_LINEAR,
                  BORDER_REPLICATE);
  cvtColor(patch(Rect(8, 5, 48, 22)), hsv, COLOR_RGB2HSV);
  double sumV = 0.0;
  int brightCount = 0;
  const int pixelCount = hsv.rows * hsv.cols;
  for (int y = 0; y < hsv.rows; ++y) {
    const uchar *row = hsv.ptr<uchar>(y);
    for (int x = 0; x < hsv.cols; ++x) {
      const int v = row[x * 3 + 2];
      const int s = row[x * 3 + 1];
      sumV += v;
      if (v > 30 && s < 80) {
        ++brightCount;
      }
    }
  }
  const double meanV = sumV / pixelCount;
  const double brightFraction =
      static_cast<double>(brightCount) / static_cast<double>(pixelCount);
  return meanV > 8.0 && brightFraction > 0.01;
}
// 只压缩全空的行列。保留两侧各 8 像素，超过 5×5 闭运算的影响范围。
// 后续配对、数字识别、PnP 始终使用原图坐标。
struct MaskAxes {
  vector<int> xs, ys;

  // 压缩连续空白行或列，同时建立压缩索引到原图坐标的映射。
  static void pack(vector<int> &index, vector<int> &back, int origin) {
    int gap = 0;
    for (int i = 0; i < static_cast<int>(index.size()); ++i) {
      gap = index[i] ? 0 : gap + 1;
      if (gap > 2 * roiMarginPx) continue;
      index[i] = static_cast<int>(back.size());
      back.push_back(i + origin);
    }
  }

  // 将轮廓点从压缩掩膜或普通 ROI 坐标还原到原图坐标。
  Point restore(Point p, const Rect &roi) const {
    return xs.empty() ? p + roi.tl() : Point(xs[p.x], ys[p.y]);
  }
};

// 为一个水平图像条带保存筛色候选点和可复用的 HSV 缓存。
struct ColorStrip {
  vector<Point> points;
  vector<Vec3b> pixels;
  Mat hsv, keep;
  bool dense = false;

  // 扫描第 y0 行到第 y1 行之前的像素，先按 RGB 粗筛，再用 HSV 确认灯条颜色。
  void scan(const Mat &img, int y0, int y1) {
    points.clear();
    pixels.clear();
    dense = false;
    // 限制候选缓存。大块蓝色直接回退到整图 HSV，避免逐像素扩容。
    constexpr size_t maxCandidates = 16384;
    for (int y = y0; y < y1; ++y) {
      const Vec3b *row = img.ptr<Vec3b>(y);
      int x = 0;
#if CV_SIMD128
      // 仅用于默认蓝色范围的必要条件，最终仍由 OpenCV 的 HSV 阈值裁决。
      const auto minBlue = cv::v_setall_u8(124);
      const auto margin = cv::v_setall_u8(6);
      const auto minDiff = cv::v_setall_u8(24);
      for (; x + 16 <= img.cols; x += 16) {
        cv::v_uint8x16 r, g, b;
        cv::v_load_deinterleave(img.ptr<uchar>(y) + x * 3, r, g, b);
        unsigned bits = cv::v_signmask((b >= minBlue) & ((b - r) >= minDiff) &
                                       (g <= (b + margin)));
        while (bits) {
          const int i = x + std::countr_zero(bits);
          bits &= bits - 1;
          points.emplace_back(i, y);
          pixels.push_back(row[i]);
        }
      }
#endif
      for (; x < img.cols; ++x) {
        const auto &rgb = row[x];
        if (rgb[2] < 124 || rgb[2] - rgb[0] < 24 || rgb[1] > rgb[2] + 6) continue;
        points.emplace_back(x, y);
        pixels.push_back(rgb);
      }
      if (pixels.size() >= maxCandidates) {
        dense = true;
        return;
      }
    }
    if (pixels.empty()) return;
    cvtColor(Mat(pixels).reshape(3, 1), hsv, COLOR_RGB2HSV);
    inRange(hsv, Scalar(hueMin, saturationMin, valueMin), Scalar(hueMax, 255, 255), keep);
    size_t n = 0;
    for (size_t i = 0; i < pixels.size(); ++i) {
      if (keep.data[i]) points[n++] = points[i];
    }
    points.resize(n);
  }
};

// 并行筛选目标颜色，生成二值掩膜与坐标映射，返回原图中的候选区域。
static Rect findColorRoi(const Mat &img, Mat &mask, MaskAxes &axes) {
  axes = {};
  mask.release();
  if (img.empty() || img.type() != CV_8UC3) return {};
  const Rect bounds(0, 0, img.cols, img.rows);
  // 当颜色阈值不适合快速筛选或候选过密时，改用全图 HSV 阈值处理。
  auto fullMask = [&]() {
    Mat hsv;
    cvtColor(img, hsv, COLOR_RGB2HSV);
    inRange(hsv, Scalar(hueMin, saturationMin, valueMin), Scalar(hueMax, 255, 255), mask);
    return bounds;
  };
  if (hueMin != 90 || hueMax != 130 || saturationMin < 90 || valueMin < 130) return fullMask();

  // 由调用线程持有缓存，每个并行任务只写自己的分条。
  static thread_local array<ColorStrip, roiStrips> cache;
  const int count = min(roiStrips, img.rows);
  ColorStrip *strips = cache.data();
  // 每个任务只扫描分配到的条带，并写入对应的独立缓存。
  parallel_for_(Range(0, count), [&, strips](const Range &range) {
    for (int i = range.start; i < range.end; ++i) {
      strips[i].scan(img, i * img.rows / count, (i + 1) * img.rows / count);
    }
  });

  Rect roi;
  for (int i = 0; i < count; ++i) {
    if (strips[i].dense) return fullMask();
    if (!strips[i].points.empty()) roi |= boundingRect(strips[i].points);
  }
  if (roi.empty()) return {};
  roi = (roi + Size(2 * roiMarginPx, 2 * roiMarginPx) -
         Point(roiMarginPx, roiMarginPx)) & bounds;
  vector<int> dx(roi.width), dy(roi.height);
  for (int i = 0; i < count; ++i) {
    for (Point p : strips[i].points) {
      dx[p.x - roi.x] = 1;
      dy[p.y - roi.y] = 1;
    }
  }
  MaskAxes::pack(dx, axes.xs, roi.x);
  MaskAxes::pack(dy, axes.ys, roi.y);
  mask = Mat::zeros(static_cast<int>(axes.ys.size()),
                    static_cast<int>(axes.xs.size()), CV_8UC1);
  for (int i = 0; i < count; ++i) {
    for (Point p : strips[i].points) {
      mask.at<uchar>(dy[p.y - roi.y], dx[p.x - roi.x]) = 255;
    }
  }
  return roi;
}

// 记录单帧各处理阶段的时间戳，用于统计本地处理耗时。
struct FrameProfile {
  using Clock = std::chrono::steady_clock;
  std::array<Clock::time_point, 9> ticks{};
  // 标记指定处理阶段的结束时刻，使用单调时钟避免系统时间调整的影响。
  void mark(int i) { ticks[i] = Clock::now(); }

  // 补齐跳过的阶段并写出 CSV，分段和总耗时用微秒，链路延迟用毫秒。
  void write(FILE *fp, const TalosIpc::ImageMeta &frame, double delay, double feedback, int fire) {
    for (int i=2; i<=5; ++i)
      if (ticks[i] == Clock::time_point{}) ticks[i] = ticks[i-1];
    std::fprintf(fp, "%llu,%llu", (unsigned long long)frame.seq, (unsigned long long)frame.timestamp_ns);
    for (size_t i=1; i<ticks.size(); ++i)
      std::fprintf(fp, ",%.2f", std::chrono::duration<double,std::micro>(ticks[i]-ticks[i-1]).count());
    const double total = std::chrono::duration<double,std::micro>(ticks.back()-ticks.front()).count();
    std::fprintf(fp, ",%.2f,%.4f,%.4f,%d\n",total,delay*1000,feedback*1000,fire);
    std::fflush(fp);
  }
};

// 从 RGB8 图像提取灯条并配对，用 IPPE 解算板面位姿，去重后将有效观测交给跟踪器。
static void processFrame(const Mat &img, const Matx33d &cameraMatrix,
                         double frameTimestamp, FrameProfile *timing = nullptr) {
  Mat roiMask;
  MaskAxes axes;
  const Rect roi = findColorRoi(img, roiMask, axes);
  if (timing) timing->mark(2);
  if (roi.empty()) return;

  // 闭运算连接灯条边缘缺口。RETR_EXTERNAL 已忽略内部孔洞，无需填充后重复提取。
  // 避免开运算打断细灯条，噪声仍由面积、几何和数字校验过滤。
  static const Mat closeKernel =
      getStructuringElement(MORPH_ELLIPSE, Size(5, 5));

  morphologyEx(roiMask, roiMask, MORPH_CLOSE, closeKernel);
  vector<vector<Point>> rawContours;
  findContours(roiMask, rawContours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
  Point2f contourPts[maxContours][4];
  int cntNum = 0;
  for (auto &contour : rawContours) {
    if (contourArea(contour) < minContourAreaPx2) continue;
    for (Point &p : contour) p = axes.restore(p, roi);
    normalizeRectPoints(minAreaRect(contour), contourPts[cntNum++]);
    if (cntNum == maxContours) break;
  }

  // 按原顺序处理配对，只有数字验证通过的四角点才需要保留。
  if (timing) timing->mark(3);
  vector<array<Point2f, 4>> twoDimPoints;
  int pairCount = 0;
  for (int i = 0; i < cntNum && pairCount < maxArmorPairs; ++i) {
    for (int j = i + 1; j < cntNum && pairCount < maxArmorPairs; ++j) {
      const Point2f *left = contourPts[i];
      const Point2f *right = contourPts[j];
      const double ratio = lightBarPairRatio(left, right);
      if (!(ratio > minSpacingRatio && ratio < maxSpacingRatio)) continue;
      ++pairCount;
      if (left[0].x > right[0].x) swap(left, right);
      const array<Point2f, 4> corners = {
          (left[0] + left[3]) * 0.5f, (left[1] + left[2]) * 0.5f,
          (right[0] + right[3]) * 0.5f, (right[1] + right[2]) * 0.5f};
      if (looksLikeArmorDigit(img, corners.data())) twoDimPoints.push_back(corners);
    }
  }
  if (timing) timing->mark(4);
  if (twoDimPoints.empty()) return;

  // 灯条中心线对应的有效板面尺寸（由仿真真值标定：标称核心区 13.5x5.6 cm，
  // 检测角点在灯条中心时等效约 13.05x5.4 cm），顺序与 PnP 角点一致。
  static const array<Point3f, 4> objectPoints = {
      Point3f(-6.525f, 2.7f, 0.0f),
      Point3f(-6.525f, -2.7f, 0.0f),
      Point3f(6.525f, 2.7f, 0.0f),
      Point3f(6.525f, -2.7f, 0.0f),
  };
  // PnP：对每个候选装甲板单独求解，保留法向朝向相机的解
  vector<ArmorObservation> observations;
  observations.reserve(twoDimPoints.size());

  vector<Vec3d> rvecs, tvecs;
  vector<Point2f> projected;
  for (const auto &corners : twoDimPoints) {
    const int solutionCount =
        solvePnPGeneric(objectPoints, corners, cameraMatrix, noArray(), rvecs,
                        tvecs, false, SOLVEPNP_IPPE);

    // 平面 IPPE 至多给出两个候选。两个解都保留法向和重投影检验。
    array<ArmorObservation, 2> poses{};
    size_t count = 0;
    for (int i = 0;
         i < solutionCount && count < poses.size() && static_cast<size_t>(i) < rvecs.size() &&
         static_cast<size_t>(i) < tvecs.size();
         ++i) {
      // IPPE 的镜像解偶尔会给出相机后方的 tvec，必须丢弃；否则近距离
      // 伪观测会抢走“最近目标”，把云台和 EKF 状态整体带飞。
      if (!std::isfinite(tvecs[i][0]) || !std::isfinite(tvecs[i][1]) ||
          !std::isfinite(tvecs[i][2]) || tvecs[i][2] <= 50.0 ||
          tvecs[i][2] > 1000.0) {
        continue;
      }
      Matx33d rot;
      Rodrigues(rvecs[i], rot);
      const Vec3d nCam(rot(0, 2), rot(1, 2), rot(2, 2));
      if (tvecs[i].dot(nCam) >= 0.0) {
        continue;
      }
      // 仅靠重投影误差容易选到 IPPE 镜像解。仿真板的外法向上仰约 15°，
      // 在世界系校验它的竖直分量，避免云台俯仰影响判断。
      const Eigen::Vector3d nWorld = gCurrentCameraOrientation *
          opticalToFlu(Eigen::Vector3d(nCam[0], nCam[1], nCam[2]));
      const double tiltError = nWorld.z() - std::sin(plateTiltRad);
      // 旋转模式由板心和相位联合关联，避免正视时因法向歧义连续漏检。
      if (!target.isVehicleMode() && std::abs(tiltError) > 0.21) continue;
      projectPoints(objectPoints, rvecs[i], tvecs[i], cameraMatrix, noArray(),
                    projected);
      double error = 0.0;
      for (size_t j = 0; j < projected.size() && j < corners.size(); ++j) {
        const Point2f d = projected[j] - corners[j];
        error += d.dot(d);
      }
      auto &pose = poses[count++];
      pose.normal = currentOpticalToReference(nCam);
      pose.position = currentOpticalToReference(tvecs[i]);
      pose.yaw = referenceYawFromNormal(pose.normal);
      pose.reprojectionError = error;
    }
    if (!count) continue;
    size_t selected = 0;
    if (count == 2) {
      const double e0 = poses[0].reprojectionError, e1 = poses[1].reprojectionError;
      const double slack = std::max(0.25, 0.20 * std::min(e0, e1));
      if (target.initialized() && std::max(e0, e1) <= std::min(e0, e1) + slack) {
        // 比较候选姿态与跟踪朝向的差值，整车模式下将相差 90° 的板视作等价相位。
        const auto diff = [](double yaw) {
          const double d = yaw - target.yaw();
          return std::abs(target.isVehicleMode() ? wrapAngleToHalfPi(d) : wrapAngleToPi(d));
        };
        selected = diff(poses[1].yaw) < diff(poses[0].yaw);
      } else {
        selected = e1 < e0;
      }
    }
    ArmorObservation obs = poses[selected];
    obs.distance = std::sqrt(obs.position.dot(obs.position));
    // 仿真板心在相机下方约 23～25 cm。排除跨板灯条构成的虚假近/远解。
    const Eigen::Vector3d world = gReferenceCameraOrientation *
        opticalToFlu(Eigen::Vector3d(obs.position[0], obs.position[1], obs.position[2]));
    if (world.z() > -20.0 || world.z() < -28.0 || obs.distance > 820.0) {
      continue;
    }
    bool duplicate = false;
    for (ArmorObservation &existing : observations) {
      const Vec3d delta = obs.position - existing.position;
      const double positionError = std::sqrt(
          delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]);
      if (fabs(wrapAngleToPi(obs.yaw - existing.yaw)) <
              duplicateYawRad &&
          positionError < duplicateDistanceCm) {
        if (obs.reprojectionError < existing.reprojectionError) {
          existing = obs;
        }
        duplicate = true;
        break;
      }
    }
    if (!duplicate) {
      observations.push_back(obs);
    }
  }

  if (timing) timing->mark(5);
  if (observations.empty()) {
    return;
  }

  // 只对整车跟踪应用平地约束。按渲染像素中心补半像素，原始 PnP 留作低置信度回退。
  if (target.isVehicleMode()) {
    for (auto &obs : observations) {
      const Eigen::Vector3d ref(obs.position[0], obs.position[1], obs.position[2]);
      Eigen::Vector3d world = gReferenceCameraOrientation * opticalToFlu(ref);
      const double depth = (gCurrentCameraOrientation.inverse() * world).x();
      world += gCurrentCameraOrientation * Eigen::Vector3d(
          0, -0.5 * depth / cameraMatrix(0,0), -0.5 * depth / cameraMatrix(1,1));
      if (!plateHeight.correct(world, obs.yaw, frameTimestamp)) continue;
      const auto point = fluToOptical(gReferenceCameraOrientation.inverse() * world);
      obs.position = Vec3d(point.x(), point.y(), point.z());
      obs.distance = world.norm();
      obs.heightCorrected = true;
    }
  } else {
    plateHeight = {};
  }
  target.onObservations(observations, frameTimestamp);
}

// 仿真时钟与主机时钟分开。两次请求至少相隔 52 ms，出膛等待为 30 ms，
// 因此只需关联最近一次请求。拒发、重复回执和过期记录不参与校准。
struct LinkDelay {
  double estimate = initialLinkDelayS;
  uint64_t pendingFrame = 0, lastFire = 0;

  // 用新出膛回执估计图像到请求的延迟（s），无有效样本时返回 0 并保留原估计。
  double observe(uint64_t fireNs) {
    if (!fireNs || fireNs <= lastFire) return 0;
    lastFire = fireNs;
    if (!pendingFrame || fireNs <= pendingFrame) return 0;
    const double sample = (fireNs - pendingFrame) * 1e-9 - launchDelayS;
    if (sample < 0.0005 || sample > 0.020) return 0;
    pendingFrame = 0;
    estimate += 0.20 * std::clamp(sample - estimate, -framePeriodS, framePeriodS);
    return sample;
  }
};

// 校验图像尺寸、格式和姿态帧号，双方时间戳均有效时还要求时间戳一致。
static bool frameValid(const TalosIpc::ImageMeta &frame, const TalosIpc::PoseMeta &imu) {
  return frame.width && frame.height && frame.width <= TalosIpc::IMAGE_WIDTH &&
         frame.height <= TalosIpc::IMAGE_HEIGHT && frame.format == 0 &&
         imu.frame_seq == frame.seq && (!imu.timestamp_ns || !frame.timestamp_ns ||
                                       imu.timestamp_ns == frame.timestamp_ns);
}

// 归一化 IMU 四元数，模长无效时返回单位旋转。
static Eigen::Quaterniond quaternionFromImu(const TalosIpc::PoseMeta &imu) {
  const auto &v = imu.quaternion;
  Eigen::Quaternionf q(v[0], v[1], v[2], v[3]);
  const float n = std::sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]+v[3]*v[3]);
  if (!(n > 1e-6f) || !std::isfinite(n)) return Eigen::Quaterniond::Identity();
  q.coeffs() /= n;
  return q.cast<double>().normalized();
}

// 校验规划结果并填入 Talos 云台指令，姿态未就绪或指令含非有限值时返回失败。
static bool setAbsoluteCommand(const MpcControl &control,
                        TalosIpc::GimbalCmd &command) {
  if (!control.valid || !gCurrentCameraOrientationReady) {
    return false;
  }
  if (!std::isfinite(control.yawWorldDeg) ||
      !std::isfinite(control.pitchWorldDeg) ||
      !std::isfinite(control.yawVelWorldRadps) ||
      !std::isfinite(control.pitchVelWorldRadps)) {
    return false;
  }
  command.yaw_deg = static_cast<float>(control.yawWorldDeg);
  command.pitch_deg = static_cast<float>(control.pitchWorldDeg);
  command.tracking = true;
  command.fire_advice = control.fire ? 1U : 0U;
  command.yaw_vel_radps = static_cast<float>(control.yawVelWorldRadps);
  command.pitch_vel_radps = static_cast<float>(control.pitchVelWorldRadps);
  return std::isfinite(command.yaw_deg) && std::isfinite(command.pitch_deg) &&
         std::isfinite(command.yaw_vel_radps) &&
         std::isfinite(command.pitch_vel_radps);
}


// 运行仿真主循环，读取同步图像和姿态，更新跟踪与控制，再通过共享内存发布指令。
int RunCmEkfSim() {
  TalosIpc::TalosShmClient client;
  TalosIpc::CameraInfo cal{};
  LinkDelay delay;
  uint64_t lastFrameNs = 0;
  // 仅在显式指定日志前缀时记录分段时间，写盘位于指令发布之后。
  FILE *log = nullptr;
  if (const char *prefix = std::getenv("CMEKF_PROFILE")) {
    const auto path = std::string(prefix) + "-" + std::to_string(getpid()) + ".csv";
    log = std::fopen(path.c_str(), "w");
    if (log) std::fputs("seq,frame_ns,read_us,mask_us,contour_us,pair_us,pnp_us,track_us,plan_us,publish_us,total_us,delay_ms,feedback_ms,fire\n", log);
  }
  while (true) {
    if (!client.IsConnected()) {
      if (!client.TryConnect()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        continue;
      }
      cal = {};
      lastFrameNs = 0;
      std::fputs("cmEKF: connected to Bevy simulator shared memory\n", stderr);
    }

    FrameProfile timing;
    if (log) timing.mark(0);
    TalosIpc::ImageMeta frame{};
    TalosIpc::PoseMeta poses[4]{};
    const uint8_t *pixels = nullptr;
    if (!client.TryReadSynchronizedFrame(frame, poses, pixels)) {
      if (!client.IsAlive()) client.Disconnect();
      std::this_thread::sleep_for(std::chrono::microseconds(80));
      continue;
    }
    const auto &imu = poses[static_cast<size_t>(TalosIpc::PoseIndex::Gimbal)];
    if (!pixels || !frameValid(frame, imu)) continue;
    if (cal.width != frame.width || cal.height != frame.height || !(cal.fx > 0 && cal.fy > 0)) {
      if (!client.ReadCameraInfo(cal) || cal.width != frame.width || cal.height != frame.height ||
          !(cal.fx > 0 && cal.fy > 0)) continue;
    }
    if (!lastFrameNs || (frame.timestamp_ns && frame.timestamp_ns < lastFrameNs)) {
      target = TargetEstimator{};
      mpc = ArmorMpc{};
      plateHeight = {};
      delay = {};
      gReferenceCameraOrientationReady = false;
    }
    lastFrameNs = frame.timestamp_ns ? frame.timestamp_ns :
                  (frame.seq + 1) * static_cast<uint64_t>(framePeriodS * 1e9);
    gCurrentCameraOrientation = quaternionFromImu(imu);
    gCurrentCameraOrientationReady = true;
    if (!gReferenceCameraOrientationReady) {
      gReferenceCameraOrientation = gCurrentCameraOrientation;
      gReferenceCameraOrientationReady = true;
    }
    TalosIpc::RuntimeState runtime{};
    client.ReadRuntimeState(runtime);
    const double feedback = delay.observe(runtime.last_fire_time_ns);
    const Matx33d cameraMatrix(cal.fx, 0.0, cal.cx, 0.0, cal.fy, cal.cy, 0.0, 0.0, 1.0);
    // 单消费者同步借用 RGB。发布者轮换三个槽，下一帧被消费前不能再发布，
    // 本轮全部读取均在下次 TryReadSynchronizedFrame 之前结束，不向外保存指针。
    const Mat rgb(frame.height, frame.width, CV_8UC3, const_cast<uint8_t *>(pixels));
    const double frameTimestamp = lastFrameNs * 1e-9;
    if (log) timing.mark(1);
    target.beginFrame();
    processFrame(rgb, cameraMatrix, frameTimestamp, log ? &timing : nullptr);
    target.finishFrame(frameTimestamp);
    if (log) timing.mark(6);
    MpcControl control;
    if (target.initialized()) {
      const double age = std::max(0.0, frameTimestamp - target.lastTimestamp());
      control = mpc.plan(target, age + delay.estimate, frameTimestamp, target.updatedThisFrame(), runtime);
    }
    TalosIpc::GimbalCmd cmd{};
    if (!setAbsoluteCommand(control, cmd)) cmd = {};
    cmd.timestamp_ns = TalosIpc::SystemNowNs();
    if (log) timing.mark(7);
    if (client.PublishGimbalCmd(cmd) && cmd.fire_advice) delay.pendingFrame = frame.timestamp_ns;
    if (log) {
      timing.mark(8);
      timing.write(log,frame,delay.estimate,feedback,cmd.fire_advice);
    }
  }
}
