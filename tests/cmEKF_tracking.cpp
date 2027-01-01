#include <iostream>
#include "../User/cmEKF.cpp"
int main() {
  int errors = 0;
  auto check = [&](bool ok, const char* description) {
    std::cout << (ok ? "PASS " : "FAIL ") << description << std::endl;
    errors += !ok;
  };
  {
    Mat rgb(40, 67, CV_8UC3, Scalar(255, 0, 0));
    Mat mask;
    MaskAxes axes;
    check(findColorRoi(rgb, mask, axes).empty() && mask.empty(),
          "RGB red is rejected by the blue filter");
  }
  {
    TalosIpc::ImageMeta image{};
    image.width=1440; image.height=1080; image.seq=17; image.timestamp_ns=68000000;
    TalosIpc::PoseMeta pose{};
    pose.frame_seq=image.seq; pose.timestamp_ns=image.timestamp_ns;
    check(frameValid(image,pose), "accept a synchronized full RGB frame");
    pose.frame_seq++;
    check(!frameValid(image,pose), "reject an IMU sample from another frame");
    pose.frame_seq--; pose.timestamp_ns++;
    check(!frameValid(image,pose), "reject stale IMU time even if frame numbers agree");
    pose.timestamp_ns--; image.width++;
    check(!frameValid(image,pose), "reject RGB dimensions beyond the shared slot");
    image.width--; image.format=1;
    check(!frameValid(image,pose), "do not interpret non-RGB images as RGB");
    pose.quaternion[0]=1; pose.quaternion[3]=1;
    check(std::abs(quaternionFromImu(pose).w()-std::sqrt(.5))<1e-9,
          "normalize the synchronized wxyz pose");
  }
  {
    LinkDelay d;
    d.pendingFrame=100000000;
    check(std::abs(d.observe(139000000)-.009)<1e-9 && std::abs(d.estimate-.009)<1e-9,
          "subtract the launch wait exactly once from a simulated shot receipt");
    d.pendingFrame=180000000;
    check(d.observe(139000000)==0 && d.pendingFrame==180000000,
          "a repeated receipt cannot consume a newer request");
    for (uint64_t i=0;i<35;++i) {
      d.pendingFrame=180000000+i*80000000;
      d.observe(d.pendingFrame+35000000);
    }
    const double stable=d.estimate;
    check(std::abs(stable-.005)<.00001,"link delay tracks a change from 9 ms to 5 ms");
    d.pendingFrame=4000000000ULL;
    check(d.observe(4100000000ULL)==0 && d.estimate==stable,
          "do not learn from stale or unmatched requests");
  }
  {
    auto matchesFullImage = [](const Mat &rgb) {
      Mat hsv, expected, packed;
      cvtColor(rgb, hsv, COLOR_RGB2HSV);
      inRange(hsv, Scalar(hueMin, saturationMin, valueMin), Scalar(hueMax, 255, 255), expected);
      MaskAxes axes;
      const Rect region = findColorRoi(rgb, packed, axes);
      Mat recovered = Mat::zeros(rgb.size(), CV_8UC1);
      if (!region.empty()) {
        vector<Point> points;
        findNonZero(packed, points);
        for (Point p : points) {
          recovered.at<uchar>(axes.restore(p, region)) = 255;
        }
      }
      return countNonZero(expected != recovered) == 0;
    };
    Mat storage(150, 275, CV_8UC3, Scalar(0, 0, 0));
    Mat rgb = storage(Rect(1, 1, 269, 139));
    check(matchesFullImage(rgb), "empty mask on a non-contiguous RGB frame");
    rectangle(rgb, Rect(0, 0, 5, 25), Scalar(0, 0, 220), FILLED);
    rectangle(rgb, Rect(262, 110, 7, 29), Scalar(0, 80, 255), FILLED);
    rgb.at<Vec3b>(45, 132) = Vec3b(0, 130, 130);
    rgb.at<Vec3b>(35, 45) = Vec3b(255, 0, 0);
    check(matchesFullImage(rgb),
          "packed masks preserve edge, HSV boundary and SIMD tail pixels");
    Mat packed;
    MaskAxes axes;
    findColorRoi(rgb, packed, axes);
    check(packed.cols < rgb.cols && packed.rows < rgb.rows,
          "long empty runs shrink in both axes");
    hueMin = 0;
    hueMax = 15;
    check(matchesFullImage(rgb), "custom hue uses full HSV filtering");
    hueMin = 90;
    hueMax = 130;
    check(matchesFullImage(Mat(480, 640, CV_8UC3, Scalar(0, 0, 255))),
          "dense blue masks preserve all pixels");
    check(matchesFullImage(rgb), "a sparse frame clears dense-frame state");
  }
  {
    ArmorObservation obs{{0,0,300},{0,0,-1}};
    const auto front = positionNoise(obs);
    check(std::abs(std::sqrt(front(0,0)) - 300*azimuthStdRad) < 1e-10 &&
          std::abs(std::sqrt(front(1,1)) - 300*elevationStdRad) < 1e-10 &&
          std::abs(std::sqrt(front(2,2)) - rangeStdAt3mCm) < 1e-10,
          "frontal covariance uses separate bearing, elevation and range units");
    obs.normal = {std::sqrt(3.),0,-1};
    const auto side = positionNoise(obs);
    check(side(0,0)>front(0,0) && side(1,1)>front(1,1) &&
          side(2,2)/front(2,2)>side(0,0)/front(0,0),
          "oblique PnP normal weakens range more than angular measurements");
    ArmorEKF prior;
    prior.init({{0,0,298},{0,0,-1}});
    const double sideCost = prior.matchCost(obs);
    obs.normal = {0,0,-1};
    check(sideCost < prior.matchCost(obs), "matching accounts for observation normal");
    auto oblique = prior;
    prior.update(obs);
    obs.normal = {std::sqrt(3.),0,-1};
    oblique.update(obs);
    check(oblique.state()(2)<prior.state()(2),"side view reduces range correction");
    obs = {{240,300,320},{-240,-300,-320}};
    const auto R = positionNoise(obs);
    const Eigen::Vector3d ray(.48,.6,.64), az(.8,0,-.6), el=ray.cross(az);
    check(R(0,2)>0 && std::abs(std::sqrt(az.dot(R*az))-400*azimuthStdRad)<1e-10 &&
          std::abs(std::sqrt(el.dot(R*el))-500*elevationStdRad)<1e-10 &&
          std::abs(std::sqrt(ray.dot(R*ray))-rangeStdAt3mCm*25/9)<1e-10,
          "spherical Jacobian projects horizontal and slant ranges off axis");
    for (const auto &p : {Vec3d(), Vec3d(0,400,0), Vec3d(0,0,820)}) {
      const auto limit = positionNoise({p,{1,0,0}});
      check(limit.allFinite() && limit.isApprox(limit.transpose()) &&
            limit.llt().info()==Eigen::Success && limit.diagonal().maxCoeff()<=625,
            "bounded positive definite noise at zero, pole and grazing incidence");
    }
  }
  {
    PlateHeight height;
    auto sample = [](double drop, double scale) {
      return Eigen::Vector3d(450*scale, 30*scale, -drop*scale);
    };
    for (int i=0; i<12; ++i) {
      auto low=sample(24.5,1.01);
      height.correct(low,3.13,40+i*.004);
    }
    auto low=sample(24.5,.98), high=sample(23.1,1.025);
    check(height.correct(low,-3.13,40.05) && std::abs(low.x()-450)<1e-6,
          "keep the plane across yaw wrap despite depth bias");
    check(height.correct(high,-3.13+std::numbers::pi/2,40.05) &&
          (high-low).norm()<1e-6, "correct adjacent plate range without an artificial vertical jump");
    auto uncertain=sample(23.8,1);
    check(!height.correct(uncertain,0,41) && uncertain.x()==450,
          "fall back to unmodified PnP after a gap without height evidence");
    auto invalid=sample(10,1);
    check(!height.correct(invalid,0,41.004) && invalid.z()==-10,
          "reject an implausible height without altering the original observation");
  }
  auto plate=[](double x,double z,double a) {
    ArmorObservation o;
    o.position = {x + 20.9*sin(a),24.5,z - 20.9*cos(a)};
    o.distance=cv::norm(o.position); o.yaw=a;
    return o;
  };
  {
    const auto depthStd = [](double angle) {
      const double a = angle * degToRad;
      return std::sqrt(positionNoise({{0,0,300},{sin(a),0,-cos(a)}})(2,2));
    };
    check(depthStd(0) < 2.6 && depthStd(15) < depthStd(45) &&
          depthStd(45) < depthStd(60) && depthStd(60) > 5.53 &&
          depthStd(85) > 7.8, "increase depth trust head-on and reduce it at grazing incidence");
  }
  {
    // 车辆以 3 m/s 匀速运动，随后以 8 m/s² 制动。
    VehicleEKF braking;
    braking.init({-100,24.5,400},{300,0,0},0,0,20.9,20.9);
    for (int i=1;i<=135;++i) {
      const double t=.004*i, b=std::max(0.,t-.4);
      braking.predict(.004);
      braking.update(plate(-100+300*t-400*b*b,400,0),0);
    }
    const Vec3d near=braking.nearSideAt(.20);
    const double error=near[0]*400/near[2]-75.76;
    std::cout << "Braking center error at 200 ms (cm) " << error << std::endl;
    check(std::abs(error)<6.75, "vehicle braking prediction stays within half a plate at 200 ms");
  }
  {
    // 匀速旋转叠加小幅周期性姿态误差。比较相同后验状态的两种未来相位。
    VehicleEKF steady;
    steady.init({0,24.5,400},{180,0,0},0,12,20.9,20.9);
    double rawError=0, smoothError=0;
    for (int i=1;i<=350;++i) {
      const double t=.004*i;
      steady.predict(.004);
      const int id=(4-int(std::lround(12*t/(std::numbers::pi/2)))%4)%4;
      auto obs=plate(180*t,400,12*t+id*std::numbers::pi/2);
      obs.yaw += .045*std::sin(48*t);
      steady.update(obs,id);
      if(i>100) {
        const double truth=12*(t+.24);
        rawError+=std::abs(wrapAngleToPi(steady.armorPoseAt(0,.24).yaw-truth));
        smoothError+=std::abs(wrapAngleToPi(steady.aimPhaseAt(.24)-truth));
      }
    }
    check(smoothError<rawError && smoothError/250<.12,
          "steady spin attenuates periodic yaw error without changing the EKF state");
  }
  {
    // 固定目标无额外飞行时间，远离与接近时的修正方向相反。
    for (double speed : {-300.,0.,300.}) {
      TargetEstimator radial;
      for (int i=0;i<=150;++i) {
        const double t=.004*i;
        radial.beginFrame();
        radial.onObservations({plate(0,420+(t-.6)*speed,0)},10+t);
        radial.finishFrame(10+t);
      }
      const double arrival=ArmorMpc::arrivalAtLaunch(radial,.038,.20);
      const double delta=arrival-.238;
      check(speed==0 ? std::abs(delta)<1e-6 :
            (speed*delta>0 && std::abs(delta)>.003 && std::abs(delta)<.007),
            "delayed launch corrects flight time once for radial motion");
    }
  }
  {
    VehicleEKF uncertain;
    uncertain.init({0,24.5,400},{},.145,0,20.9,20.9);
    check(!uncertain.targetArmorRecognizableAt(.25,.19),
          "uncertain spin phase narrows the launch window");
    for (int i=0;i<150;++i) {
      uncertain.predict(.004);
      uncertain.update(plate(0,400,.145),0);
    }
    check(uncertain.targetArmorRecognizableAt(.03,.19),
          "precise short-term phase keeps the nominal launch window");
  }
  const double side=-std::numbers::pi/2;
  gReferenceCameraOrientationReady=gCurrentCameraOrientationReady=true;
  TargetEstimator t;
  t.onObservations({plate(120,300,0)},1.0);
  for(int i=1;i<=160;++i) {
    double x=120+1.6*i;
    t.beginFrame();t.onObservations({plate(x,300,0),plate(x,300,side)},1+.004*i);
  }
  check(std::abs(t.yaw()-side)<.1,"prefer the more frontal side plate after sustained change");
  check(std::abs(t.predictedArmorPositionAt(.15)[0]-(376-20.9+60))<7,"retain translational motion on plate switch");
  TargetEstimator fixed;
  for(int j=0;j<80;++j) {
    double x=300+((j%2)?2:-2);
    fixed.beginFrame(); fixed.onObservations({plate(x,300,0),plate(x,300,side)},1+.004*j);
  }
  check(std::abs(fixed.yaw())<.1,"no switch chatter near a tie");
  VehicleEKF vehicle; vehicle.init({380,24.5,230},{0,0,0},0,0,20.9,20.9);
  check(vehicle.targetArmorIndexAt(0)==3,"off-axis vehicle uses line of sight");
  check(referenceYawFromNormal({-0.97,-.24,.02})<0,"keep normal sign across reference plane");
  {
    AxisMpc axis;
    auto solve = [&](double angle, double goal, double v, bool reset) {
      return axis.solve(angle, std::clamp(goal, -.02, .02), goal, v, 0., 5., 3.5, reset);
    };
    check(solve(0,0,0,true)==0, "MPC holds a stationary reference");
    const double pos = solve(-.003,0,0,true);
    check(pos>0 && std::abs(pos+solve(.003,0,0,true))<1e-10, "MPC corrects lag symmetrically");
    check(solve(0,.5,0,false)==3.5 && solve(0,-.5,0,false)==-3.5, "MPC bounds both directions");
    check(solve(0,0,0,true)==0, "MPC reset clears saturated trajectory");
    check(std::abs(solve(0,0,1,true)-1)<1e-9, "MPC preserves matched velocity");
  }
  ArmorMpc planner;
  TargetEstimator center,far;
  center.onObservations({plate(0,300,0)},1.0);
  far.onObservations({plate(82,300,0)},1.004);
  auto a=planner.plan(center,.008,1,true);
  auto b=planner.plan(far,.008,1.004,true);
  check(a.valid && b.valid && std::abs(b.yawWorldDeg-a.yawWorldDeg)<1.6,"bound abrupt absolute yaw after reacquisition");
  check(!b.fire,"no firing on a clamped jump");
  // When the detector goes silent, a stale velocity must not drive the camera
  // more than one half-FOV away from the last measured direction.
  TargetEstimator moving;
  ArmorMpc follow;
  MpcControl command;
  for (int i=0;i<=100;++i) {
    moving.beginFrame();
    moving.onObservations({plate(2*i-200,250,0)},2.0+i*.004);
    command=follow.plan(moving,.008,2.0+i*.004,true);
  }
  double worst=0;
  for(int i=1;i<=55;++i) {
    moving.beginFrame();
    command=follow.plan(moving,.008+i*.004,2.4+i*.004,false);
    if(command.valid) worst=std::max(worst,std::abs(command.yawWorldDeg));
  }
  check(worst < 16.0,"coasting stays inside the last observed half-FOV");
  // A missing frame breaks switch confirmation.
  TargetEstimator gaps;
  gaps.onObservations({plate(360,300,0)},1);
  for(int i=1;i<=5;++i){
    gaps.beginFrame();
    if(i!=3) gaps.onObservations({plate(360,300,0),plate(360,300,side)},1+.004*i);
  }
  check(std::abs(gaps.yaw())<.1,"require consecutive observations before switching");
  check(facingScore({0,24,300},0,{0,0,-2})>.99 &&
        facingScore({0,24,300},0,{0,0,2})<0,"signed dot product rejects back-facing armor");
  // A spinning chassis often shows only one usable plate between two handovers.
  TargetEstimator spin;
  int locked=0;
  for(int i=0;i<450;++i) {
    const double phase=8.0*.004*i;
    vector<ArmorObservation> visible;
    for(int k=0;k<4;++k) {
      const double a=wrapAngleToPi(phase+k*std::numbers::pi/2);
      if(std::abs(a)<1.05) visible.push_back(plate(0,300,a));
    }
    spin.beginFrame();
    spin.onObservations(visible,3+.004*i);
    if(i>=200 && spin.isVehicleMode() && spin.updatedThisFrame()) ++locked;
  }
  check(locked>215,"continue vehicle updates across intermittent two-plate views");
  check(!t.isVehicleMode(),"side plate handover does not imply chassis spin");
  check(switchConfirmFrames==8,"confirm a plate handover in eight frames");
  TargetEstimator buffered;
  buffered.onObservations({plate(385,300,0)},5);
  for (int i=1;i<=switchConfirmFrames;++i) {
    buffered.beginFrame();
    buffered.onObservations({plate(385+i,300,side),plate(385,300,0)},5+.004*i);
    if (i==switchConfirmFrames-1) check(std::abs(buffered.yaw())<.1,"keep current plate for the entire pending window");
  }
  check(std::abs(buffered.yaw()-side)<.1 && buffered.observationCount()==switchConfirmFrames,
        "activate candidate using all pending observations");
  ArmorEKF independent;
  independent.init(plate(386,300,side));
  for(int i=2;i<=switchConfirmFrames;++i) {
    independent.predict(.004);
    independent.update(plate(385+i,300,side));
  }
  const auto replayed=buffered.predictedArmorPositionAt(.1);
  std::cout << "Replay x at +100ms: " << replayed[0] << " cm, independent filter: "
            << independent.predictedArmorPositionAt(.1)[0] << " cm" << std::endl;
  check(cv::norm(replayed-independent.predictedArmorPositionAt(.1)) < 1e-5 &&
        replayed[0] > buffered.predictedArmorPositionAt(0)[0],
        "replay matches filtering the new plate independently");
  for(int dir : {-1,1}) {
    TargetEstimator m;
    for(int i=0;i<60;++i) {
      const double x=300+dir*(i-40)*.5;
      m.beginFrame();
      if(i<20) m.onObservations({plate(x,300,dir<0?side:0)},6+.004*i);
      else m.onObservations({plate(x,300,0),plate(x,300,side)},6+.004*i);
    }
    check(std::abs(m.yaw()-(dir<0?0:side))<.1,"prefer trailing plate in image near a facing tie");
  }
  TargetEstimator one;
  for(int i=0;i<=48;i++) {
    one.beginFrame();
    one.onObservations({plate(0,300,-.55+.004*i*6)},7+.004*i);
    if(i==20) check(!one.isVehicleMode(),"ignore short rotation");
  }
  check(one.isVehicleMode(),"sustained angular speed triggers center tracking with one plate");
  for(int i=49;i<180;i++) {
    one.beginFrame();
    one.onObservations({plate(0,300,.602)},7+.004*i);
  }
  check(!one.isVehicleMode(),"leave spin after low angular speed persists");
  // Compare the whole trajectory, including the first correction after a gap.
  TargetEstimator coast;
  ArmorEKF reference;
  ArmorMpc coastControl;
  auto sample = [&](int i) { return plate(0.9*i + .002*i*i,300,0); };
  for (int i=0;i<=60;++i) {
    const auto obs=sample(i);
    if (i==0) reference.init(obs);
    else {reference.predict(.004); reference.update(obs);}
    coast.beginFrame();
    coast.onObservations({obs},8+.004*i);
    coast.finishFrame(8+.004*i);
  }
  bool predictionOk=true;
  for(int i=61;i<=69;++i) {
    const double now=8+.004*i;
    coast.beginFrame();
    coast.finishFrame(now);
    reference.predict(.004);
    auto cmd=coastControl.plan(coast,.008,now,coast.updatedThisFrame());
    predictionOk &= coast.initialized() && !coast.updatedThisFrame() &&
        coast.observationCount()==61 && coast.missedFrames()==i-60 &&
        coast.lastTimestamp()==now && coast.lastMeasurementTime()==8+.004*60 &&
        cv::norm(coast.predictedArmorPositionAt(.15)-reference.predictedArmorPositionAt(.15))<1e-5 &&
        cmd.valid && !cmd.fire;
  }
  check(predictionOk,"predict only on 1-9 misses, no synthetic hits or shots");
  coast.beginFrame();
  coast.finishFrame(8+.004*69);
  check(coast.missedFrames()==9,"duplicate frame cannot force reset");
  auto back=sample(70); back.position[0]+=2;
  reference.predict(.004); reference.update(back);
  coast.beginFrame(); coast.onObservations({back},8+.004*70); coast.finishFrame(8+.004*70);
  check(coast.missedFrames()==0 && coast.observationCount()==62 &&
        cv::norm(coast.predictedArmorPositionAt(.15)-reference.predictedArmorPositionAt(.15))<1e-5,
        "reacquire with correct covariance and no double prediction");
  for(int i=1;i<=10;++i) {
    const double now=8+.004*(70+i);
    coast.beginFrame(); coast.onObservations({plate(-200,300,0)},now);
    coast.finishFrame(now);
  }
  check(!coast.initialized() && coast.observationCount()==0,"ten rejected frames reset the track");
  coast.beginFrame(); coast.onObservations({plate(-200,300,0)},8.324); coast.finishFrame(8.324);
  check(coast.initialized() && coast.observationCount()==1 &&
        std::abs(coast.predictedArmorPositionAt(.2)[0]+200)<1e-6,"rebuild without old velocity");
  auto expected=spin.vehicle();
  const double spinEnd=spin.lastTimestamp();
  for(int i=1;i<=10;++i) {
    spin.beginFrame(); spin.finishFrame(spinEnd+.004*i);
    expected.predict(.004);
    if(i==9) check(spin.isVehicleMode() && (expected.state()-spin.vehicle().state()).norm()<1e-6,
                   "vehicle coasts including angular phase");
  }
  check(!spin.initialized() && !spin.vehicleInitialized() && !spin.isVehicleMode(),
        "ten blank frames clear both modes");
  TargetEstimator swap;
  swap.onObservations({plate(385,300,0)},10);
  for(int i=1;i<=switchConfirmFrames;++i) {
    swap.beginFrame();
    swap.onObservations({plate(385,300,side)},10+.004*i);
    swap.finishFrame(10+.004*i);
    if(i==switchConfirmFrames-1) check(swap.initialized() && std::abs(swap.yaw())<.1 &&
        !swap.updatedThisFrame(),"visible adjacent plate keeps pending handover alive");
  }
  check(std::abs(swap.yaw()-side)<.1 && swap.observationCount()==switchConfirmFrames,
        "handover when the old plate is absent");
  // Ground truth is analytic, independent of the filter transition code.
  VehicleEKF accelerating;
  accelerating.init({0,24.5,300},{0,0,0},0,3,20.9,20.9);
  auto phaseAt=[](double t) {return 3*t+4*t*t;};
  for (int i=1;i<=150;++i) {
    double now=.004*i;
    accelerating.predict(.004);
    accelerating.update(plate(250*now*now,300,phaseAt(now)),0);
  }
  auto futurePlate=accelerating.armorPoseAt(0,.15);
  auto truth=plate(250*.75*.75,300,phaseAt(.75));
  check(cv::norm(futurePlate.center-truth.position)<5.0,
        "predict translating and accelerating vehicle 150 ms ahead");
  check(std::abs(wrapAngleToPi(futurePlate.yaw-truth.yaw))<.09,
        "angular acceleration advances phase through the forecast");
  for (int i=0;i<30;++i) accelerating.predict(.005);
  check(cv::norm(accelerating.armorPose(0).center-futurePlate.center)<1e-6,
        "small prediction steps agree with a single forecast");
  TargetEstimator interrupted;
  interrupted.onObservations({plate(385,300,0)},11);
  const int gapFrame = switchConfirmFrames - 1;
  const int switchFrame = gapFrame + switchConfirmFrames;
  for(int i=1;i<switchFrame;++i) {
    interrupted.beginFrame();
    if (i!=gapFrame) interrupted.onObservations({plate(385,300,side)},11+.004*i);
    interrupted.finishFrame(11+.004*i);
  }
  check(interrupted.initialized() && std::abs(interrupted.yaw())<.1,
        "interrupted candidate sequence must restart confirmation");
  interrupted.beginFrame();
  interrupted.onObservations({plate(385,300,side)},11+.004*switchFrame);
  interrupted.finishFrame(11+.004*switchFrame);
  check(std::abs(interrupted.yaw()-side)<.1 && interrupted.observationCount()==switchConfirmFrames,
        "require the entire confirmation window after an interruption");
  TargetEstimator warm;
  ArmorMpc warmControl;
  bool hold=true;
  for(int i=0;i<15;++i) {
    const double stamp=12+i*.004;
    warm.beginFrame();
    auto centered=plate(0,300,0);
    centered.position[1]=8.0;
    warm.onObservations({centered},stamp);
    warm.finishFrame(stamp);
    const auto plan=warmControl.plan(warm,.008,stamp,true);
    hold &= plan.valid && (plan.fire==(i==14));
  }
  check(hold,"require 15 real updates before allowing a shot on a new track");
  // Validated timing uses real frame stamps, not the nominal 4 ms frame rate.
  TargetEstimator irregular;
  irregular.onObservations({plate(0,300,0)},13);
  for (int i=1;i<=40;++i) {
    irregular.beginFrame();
    irregular.onObservations({plate(i,300,0)},13+.004*i);
    irregular.finishFrame(13+.004*i);
  }
  const auto nominal=irregular.predictedArmorPositionAt(.029);
  for (double step : {.003,.011,.014,.022,.029}) {
    irregular.beginFrame(); irregular.finishFrame(13.16+step);
  }
  check(irregular.missedFrames()==5 &&
        cv::norm(irregular.predictedArmorPositionAt(0)-nominal)<1e-6,
        "irregular timestamp gaps advance by elapsed time");
  const auto beforeInvalid=irregular.predictedArmorPositionAt(.12);
  irregular.beginFrame();
  irregular.onObservations({plate(99,300,0)},13.180);
  irregular.finishFrame(13.180);
  check(!irregular.updatedThisFrame() && irregular.missedFrames()==5 &&
        cv::norm(irregular.predictedArmorPositionAt(.12)-beforeInvalid)<1e-8,
        "an out-of-order observation cannot move the track backwards");
  irregular.beginFrame(); irregular.finishFrame(13.50);
  check(!irregular.initialized(),"stalled stream cannot extrapolate past the time limit");
  TargetEstimator edge;
  edge.onObservations({plate(0,300,1.16)},14);
  check(!edge.targetArmorRecognizableAt(.15,51*degToRad),
        "avoid a grazing-angle shot on a single plate");
  TargetEstimator fast;
  for (int i=0; i<100; ++i) {
    const double time=15+.004*i;
    fast.beginFrame();
    fast.onObservations({plate(-140+2.8*i,400,0)},time);
    fast.finishFrame(time);
  }
  const auto start=fast.predictedArmorPositionAt(0.0);
  const auto unbounded=fast.predictedArmorPositionAt(.2);
  const auto limited=fast.aimPositionAt(.2);
  const auto horizontalDelta=[&](const Vec3d &p) {
    return std::hypot(p[0]-start[0],p[2]-start[2]);
  };
  std::cout << "Horizontal displacement (cm), predicted " << horizontalDelta(unbounded)
            << ", limited " << horizontalDelta(limited) << ", z delta " << limited[2]-start[2] << std::endl;
  check(horizontalDelta(unbounded)>130 &&
        std::abs(horizontalDelta(limited)-.2*maxPlateSpeedCmS)<1e-5 &&
        limited[0]>start[0] && std::abs(limited[2]-start[2])<2.0,
        "limit only horizontal aim displacement for extreme speed estimates");
  check(cv::norm(fast.predictedArmorPositionAt(.2)-unbounded)<1e-9,
        "aim lead compensation never feeds back into the Kalman state");
  {
    // 预测不得把整车送出场地，约束也不能改写 EKF 后验。
    VehicleEKF edge;
    edge.init({370,24.5,530},{300,0,300},0,9,20.9,20.9);
    const auto before=edge.state();
    const Vec3d p=edge.nearSideAt(.30);
    const double scale=1+nominalRadiusCm/std::hypot(p[0],p[2]);
    check(std::abs(p[0]*scale-400)<1e-6 && std::abs(p[2]*scale-600)<1e-6,
          "project the predicted center onto the public arena bounds");
    check((edge.state()-before).norm()==0,"arena projection does not change the posterior");
    VehicleEKF diagonal;
    diagonal.init({0,24.5,300},{450,0,450},0,8,20.9,20.9);
    const auto d=diagonal.nearSideAt(.2);
    const double factor=1+nominalRadiusCm/std::hypot(d[0],d[2]);
    check(std::hypot(factor*d[0],factor*d[2]-300)<=100.00001,
          "constrain resultant speed, not each component separately");
  }
  {
    // 首帧相机转过 90° 时，场地的前后、左右不能继续当成图像的 z、x。
    auto saved = gReferenceCameraOrientation;
    gReferenceCameraOrientation = Eigen::AngleAxisd(std::numbers::pi / 2, Eigen::Vector3d::UnitZ());
    VehicleEKF rotated;
    rotated.init({300,24.5,370},{0,0,300},0,7,20.9,20.9);
    const Vec3d p=rotated.nearSideAt(.20);
    const double scale=1+nominalRadiusCm/std::hypot(p[0],p[2]);
    check(std::abs(p[0]*scale-300)<1e-6 && std::abs(p[2]*scale-400)<1e-6,
          "apply arena limits in world axes for a rotated initial camera");
    gReferenceCameraOrientation = saved;
    VehicleEKF retreat;
    retreat.init({20,24.5,250},{0,0,-400},0,-5,20.9,20.9);
    const Vec3d q=retreat.nearSideAt(.20);
    check(std::abs(q[2]*(1+nominalRadiusCm/std::hypot(q[0],q[2]))-200)<1e-6,
          "bound forward range during a rapid approach");
  }
  {
    TalosIpc::RuntimeState feedback{};
    auto allowed = [&](double horizon, double speed) {
      return ArmorMpc::heatAvailable(horizon, speed, 0.0, feedback);
    };
    check(allowed(.35,300), "missing thermal feedback preserves the original eligibility checks");
    feedback.launcher_enabled=1;
    feedback.heat_limit=240;
    feedback.current_heat=190;
    check(allowed(.14,350) && !allowed(.33,350),
          "reserve thermal capacity for a shorter prediction when moving fast");
    check(allowed(.33,0),"a stationary chassis needs no motion reserve");
    feedback.current_heat=0;
    check(allowed(.33,350),"long extrapolation remains possible with spare capacity");
    check(!ArmorMpc::heatAvailable(.15,300,7.0,feedback) &&
          ArmorMpc::heatAvailable(.15,300,1.0,feedback),
          "hold a large cross-frame discrepancy even with spare heat");
    feedback.current_heat=230;
    check(!allowed(.14,350),"reject a shot exactly at the simulated heat ceiling");
    feedback.current_heat=std::numeric_limits<float>::quiet_NaN();
    check(!allowed(.14,350),"reject non-finite launcher telemetry");
    feedback.current_heat=235;
    check(!allowed(.14,350),"the reserve never overrides launcher heat limits");
  }
  {
    VehicleEKF hist;
    hist.init({-20,24.5,320},{100,0,0},3.0,8,20.9,20.9);
    check(hist.forecastDrift(.18)==0,"a new track has no stale prediction history");
    for(int i=1; i<=60; ++i) {
      const double t=i*.004;
      hist.predict(.004);
      hist.update(plate(-20+100*t,320,3.0+8*t),0);
    }
    check(std::abs(hist.forecastDrift(.18))<1e-4,
          "aligned forecasts cancel constant translation and rotation across phase wrap");
    hist.predict(.004);
    hist.update(plate(-20+100*.244+3,320,3.0+8*.244),0);
    check(std::abs(hist.forecastDrift(.18))>0.1,"a new lateral residual changes the forecast");
    hist.predict(.05);
    check(hist.forecastDrift(.18)==0,"do not compare forecasts across a long observation gap");
    hist.init({10,24.5,420},{0,0,0},0,0,20.9,20.9);
    check(hist.forecastDrift(.18)==0,"reinitialization clears the previous vehicle history");
  }
  VehicleEKF slow, translating;
  slow.init({0,24.5,300},{25,0,0},0,8,20.9,20.9);
  translating.init({0,24.5,300},{300,0,0},0,8,20.9,20.9);
  for(int i=0;i<65;++i) {
    slow.predict(.004);
    translating.predict(.004);
  }
  check(cv::norm(slow.nearSideAt(.20)-slow.nearSideAt(0))<1.0 &&
        std::abs(wrapAngleToPi(slow.armorPoseAt(0,.20).yaw-slow.yaw()-1.6))<1e-6,
        "suppress small center drift without stopping angular prediction");
  check(translating.nearSideAt(.20)[0]-translating.nearSideAt(0)[0]>55,
        "preserve full translation lead at sustained speed");
  ArmorEKF angular;
  auto angle=[](double t) { return wrapAngleToPi(2.9+2*t+4*t*t); };
  angular.init({{0,24,300},{},angle(0)});
  for(int i=1;i<=200;++i) {
    angular.predict(.004);
    angular.update({{0,24,300},{},angle(.004*i)});
  }
  const double futureAngle=angular.predictedYawAt(.15);
  const double cvError=std::abs(wrapAngleToPi(angular.yaw()+.15*angular.yawRate()-angle(.95)));
  check(std::abs(wrapAngleToPi(futureAngle-angle(.95)))<.08 &&
        std::abs(wrapAngleToPi(futureAngle-angle(.95)))<cvError,
        "single-plate angular acceleration predicts across the yaw wrap");
  for (int i=0;i<30;++i) angular.predict(.005);
  check(std::abs(wrapAngleToPi(futureAngle-angular.yaw()))<1e-6,
        "angular gap prediction matches analytical acceleration forecast");
  VehicleEKF lifting;
  lifting.init({0,20,300},{0,0,0},0,0,20.9,20.9);
  for(int i=1;i<=250;++i) {
    const double tm=.004*i;
    auto obs=plate(0,300,0);
    obs.position[1]=20+10*tm*tm;
    lifting.predict(.004);
    lifting.update(obs,0);
  }
  const double yNext=lifting.armorPoseAt(0,.15).center[1];
  check(lifting.state().size()==14 && lifting.state()(13)>5 &&
        std::abs(yNext-(20+10*1.15*1.15))<.4,
        "vehicle uses vertical acceleration in the same time update");
  {
    TargetEstimator dual;
    for (int i=0;i<=100;++i) {
      dual.beginFrame();
      dual.onObservations({plate(i*.6,400,0)},30+.004*i);
      dual.finishFrame(30+.004*i);
    }
    check(!dual.isVehicleMode() && dual.vehicleInitialized() &&
          std::abs(dual.vehicle().state()(3)-150)<5,
          "parallel center prior follows translation before spin confirmation");
    auto expected = dual.vehicle();
    expected.predict(.012);
    dual.beginFrame();
    dual.finishFrame(30.412);
    check(dual.vehicleInitialized() && (dual.vehicle().state()-expected.state()).norm()<1e-6,
          "coast the standby center exactly once across missed observations");
    for(int i=1;i<=9;++i) {
      dual.beginFrame();
      dual.finishFrame(30.412+.004*i);
    }
    check(!dual.initialized() && !dual.vehicleInitialized(),
          "reset both parallel models after ten misses");
  }
  {
    VehicleEKF phase;
    phase.init({0,24.5,400},{},0,10,20.9,20.9);
    double total=0;
    for(int i=1;i<=375;++i) {
      const double t=.004*i;
      phase.predict(.004);
      auto obs=plate(0,400,10*t);
      obs.yaw=wrapAngleToPi(obs.yaw+.06*std::sin(25*t));
      phase.update(obs,0);
      if(i>175) total+=std::abs(wrapAngleToPi(phase.aimPhaseAt(.24)-10*(t+.24)));
    }
    std::cout << "Steady phase MAE (rad) " << total/200 << '\n';
    check(total/200<.045,"bound long-horizon phase error across +/-pi with periodic yaw noise");
  }
  // 车体一边横移一边起转再停转，切换时检查未来位置，避免只验证模式标志。
  for (double speed : {-200., 0., 200.}) {
    TargetEstimator moving;
    bool entered=false, exited=false;
    double enterError=1e6, exitError=1e6;
    for (int i=0; i<=170; ++i) {
      const double t=.004*i, stamp=20+t;
      const double yaw=-.55+6*std::min(t,.192);
      const auto obs=plate(speed*(t-.3),400,yaw);
      const bool wasVehicle=moving.isVehicleMode();
      moving.beginFrame();
      moving.onObservations({obs},stamp);
      moving.finishFrame(stamp);
      if (!wasVehicle && moving.isVehicleMode()) {
        entered=true;
        check(moving.observationCount()>=warmupFrames,"inherit confirmed observations on spin entry");
        enterError=std::abs(moving.vehicle().state()(3)-speed);
      }
      if (wasVehicle && !moving.isVehicleMode()) {
        exited=true;
        check(moving.observationCount()>=warmupFrames,"inherit confirmed observations on spin exit");
        exitError=std::abs(moving.aimPositionAt(.18)[0]-obs.position[0]-.18*speed);
      }
    }
    std::cout << "handover speed=" << speed << " entry error cm/s=" << enterError
              << " exit error cm=" << exitError << '\n';
    check(entered && enterError<35,"separate tangential plate speed from chassis translation on spin entry");
    check(exited && exitError<4,"retain translation after spin release");
  }
  {
    TargetEstimator stable;
    for(int i=0;i<80;++i) {
      stable.beginFrame();
      stable.onObservations({plate(0,320,0)},21+.004*i);
    }
    auto trial=stable;
    auto good=plate(.1,320,0), bad=plate(7,320,0);
    good.yaw=.08;  // 法向量误差独立于板心的测量误差。
    trial.beginFrame();
    trial.onObservations({bad,good},21.320);
    check(trial.updatedThisFrame() && std::abs(trial.aimPositionAt(.18)[0])<2,
          "prefer consistent transverse position over a deceptively precise yaw");
    stable.beginFrame();
    stable.onObservations({plate(22,320,0)},21.320);
    stable.finishFrame(21.320);
    check(!stable.updatedThisFrame() && stable.missedFrames()==1 &&
          std::abs(stable.aimPositionAt(.18)[0])<.1,
          "reject a large normalized lateral innovation within the coarse distance gate");
  }
  {
    TargetEstimator accel;
    for(int i=0;i<125;++i) {
      const double t=.004*i;
      accel.beginFrame();
      accel.onObservations({plate(-100+300*t*t,550,0)},22+t);
    }
    const auto extra=[&](double dt) {
      return accel.aimPositionAt(dt)[0]-accel.predictedArmorPositionAt(dt)[0];
    };
    check(extra(.15)>1 && extra(.30)<extra(.15),
          "taper extra acceleration lead on a long forecast without slowing short forecasts");
  }
  // 间歇邻板不能无限期保活已经没有量测的旧轨迹。
  {
    TargetEstimator lost;
    lost.onObservations({plate(385,300,0)},23);
    bool expired=false;
    for (int i=1;i<=30 && !expired;++i) {
      const double stamp=23+.004*i;
      lost.beginFrame();
      if (i%7) lost.onObservations({plate(385,300,side)},stamp);
      lost.finishFrame(stamp);
      expired=!lost.initialized();
    }
    check(expired,"expire a stale track when isolated adjacent detections never confirm");
  }
  {
    // 两块邻板和一个同板干扰项。调换输入顺序后应得到相同状态。
    TargetEstimator ref;
    for (int i=0;i<50;++i) {
      const double stamp=24+.004*i;
      ref.beginFrame();
      ref.onObservations({plate(0,350,-.5+.024*i)},stamp);
      ref.finishFrame(stamp);
    }
    auto left=plate(0,350,.7), right=plate(0,350,.7+side), noise=left;
    noise.position[0]+=7;
    auto a=ref,b=ref;
    auto feed=[](TargetEstimator &f,const vector<ArmorObservation> &obs) {
      f.beginFrame();
      f.onObservations(obs,24.2);
      f.finishFrame(24.2);
    };
    feed(ref,{left,right});
    feed(a,{noise,left,right});
    feed(b,{right,left,noise});
    check(ref.isVehicleMode() && a.updatedThisFrame() && b.updatedThisFrame() &&
          (a.vehicle().state()-ref.vehicle().state()).norm()<1e-8 &&
          (b.vehicle().state()-ref.vehicle().state()).norm()<1e-8,
          "assign one observation per physical plate independently of detection order");
  }
  {
    // 已收敛的整车滤波器也要拒绝落在粗门限内的孤立异常值。
    TargetEstimator car;
    for (int i=0;i<=410;++i) {
      const double t=.004*i, stamp=25+t;
      auto obs=plate(200*(t-1),400,wrapAngleToHalfPi(8*t));
      if (i==410) obs.position[0]+=24;
      car.beginFrame();
      car.onObservations({obs},stamp);
      car.finishFrame(stamp);
    }
    check(car.isVehicleMode() && !car.updatedThisFrame() && car.missedFrames()==1,
          "reject a single outlier after vehicle tracking has converged");
  }
  {
    // 斜视时 8 帧不足以从深度重新估速，已稳定的同车平移应连续。
    TargetEstimator moving;
    for (int i=-80; i<=switchConfirmFrames; ++i) {
      const double stamp=26+.004*i;
      moving.beginFrame();
      moving.onObservations({plate(385+i,300,i<=0 ? 0 : side)},stamp);
      moving.finishFrame(stamp);
    }
    const auto expected=plate(385+switchConfirmFrames+25,300,side);
    check(std::abs(moving.yaw()-side)<.1 &&
          cv::norm(moving.predictedArmorPositionAt(.1)-expected.position)<2.0,
          "preserve steady chassis velocity through an oblique eight-frame plate switch");
  }
  return errors;
}
