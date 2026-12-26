// CPU-only, headless, synchronous image input; mapping and loop closure stay on.
#include <opencv2/core.hpp>
#include <opencv2/core/ocl.hpp>
#include <opencv2/imgcodecs.hpp>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>
#include <sys/resource.h>
#ifdef BENCH_STELLA
#include <stella_vslam/system.h>
#include <stella_vslam/config.h>
#include <stella_vslam/publish/frame_publisher.h>
#include <spdlog/spdlog.h>
#else
#include <System.h>
#endif

using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b-a).count();
}
double cpu_seconds() {
    rusage r{}; getrusage(RUSAGE_SELF,&r);
    return r.ru_utime.tv_sec+r.ru_utime.tv_usec*1e-6+r.ru_stime.tv_sec+r.ru_stime.tv_usec*1e-6;
}
int main(int argc,char** argv) {
    if(argc!=8) {
        std::cerr<<"runner VOCAB CONFIG FRAMES_DIR COUNT OUTPUT_PREFIX paced|throughput FPS\n";
        return 2;
    }
    cv::setNumThreads(1);
    cv::ocl::setUseOpenCL(false);
    const int count=std::stoi(argv[4]);
    const bool paced=std::string(argv[6])=="paced";
    const double fps=std::stod(argv[7]);
    // Preload before timing: disk, PNG decoding and rendering are not SLAM speed.
    std::vector<cv::Mat> images;
    for(int i=0;i<count;++i) {
        std::ostringstream name; name<<argv[3]<<'/'<<std::setw(6)<<std::setfill('0')<<i<<".png";
        auto image=cv::imread(name.str(),cv::IMREAD_GRAYSCALE);
        if(image.empty()) { std::cerr<<"Missing "<<name.str()<<'\n'; return 3; }
        images.push_back(image);
    }
    const auto init_start=Clock::now();
#ifdef BENCH_STELLA
    spdlog::set_level(std::getenv("BENCH_DEBUG") ? spdlog::level::debug : spdlog::level::warn);
    auto config=std::make_shared<stella_vslam::config>(argv[2]);
    stella_vslam::system slam(config,argv[1]);
    slam.startup();
#else
    ORB_SLAM3::System slam(argv[1],argv[2],ORB_SLAM3::System::MONOCULAR,false);
#endif
    const auto init_end=Clock::now();
    std::ofstream frames(std::string(argv[5])+".csv");
    frames<<"frame,t,tracking_ms,start_lateness_ms,finish_lateness_ms,state,valid,keypoints,x,y,z\n";
    frames<<std::setprecision(10);
    const auto start=Clock::now();
    const double cpu_start=cpu_seconds();
    for(int i=0;i<count;++i) {
        const double t=i/fps;
        const auto target=start+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(t));
        if(paced) std::this_thread::sleep_until(target);
        const auto begin=Clock::now();
        bool valid=false;
        std::string state;
        int keypoints=0;
        double x=NAN,y=NAN,z=NAN;
#ifdef BENCH_STELLA
        auto pose=slam.feed_monocular_frame(images[i],t);
        const auto end=Clock::now();
        auto publisher=slam.get_frame_publisher();
        state=publisher->get_tracking_state();
        keypoints=publisher->get_keypoints().size();
        valid=bool(pose) && state=="Tracking";
        if(valid) {
            const auto center=pose->block<3,1>(0,3);
            x=center[0];y=center[1];z=center[2];
        }
#else
        const auto pose=slam.TrackMonocular(images[i],t);
        const auto end=Clock::now();
        const int tracking=slam.GetTrackingState();
        // ORB-SLAM3 Tracking::OK = 2; recently-lost prediction is not visual tracking.
        valid=tracking==2;
        state=std::to_string(tracking);
        keypoints=slam.GetTrackedKeyPointsUn().size();
        if(valid) {
            const auto center=pose.inverse().translation();
            x=center.x();y=center.y();z=center.z();
        }
#endif
        frames<<i<<','<<t<<','<<seconds(begin,end)*1000<<','
              <<seconds(target,begin)*1000<<','<<seconds(target,end)*1000<<','
              <<state<<','<<valid<<','<<keypoints<<','<<x<<','<<y<<','<<z<<'\n';
    }
    const auto input_end=Clock::now();
    const double cpu_input=cpu_seconds()-cpu_start;
#ifdef BENCH_STELLA
    slam.shutdown();
#else
    slam.Shutdown();
#endif
    const auto finish=Clock::now();
    rusage usage{}; getrusage(RUSAGE_SELF,&usage);
    std::ofstream summary(std::string(argv[5])+".json");
    summary<<std::setprecision(10)<<"{\n"
      <<"\"frames\":"<<count<<",\n\"paced\":"<<(paced?"true":"false")
      <<",\n\"initialization_s\":"<<seconds(init_start,init_end)
      <<",\n\"input_wall_s\":"<<seconds(start,input_end)
      <<",\n\"shutdown_drain_s\":"<<seconds(input_end,finish)
      <<",\n\"total_wall_s\":"<<seconds(start,finish)
      <<",\n\"input_cpu_s\":"<<cpu_input
      <<",\n\"total_cpu_s\":"<<cpu_seconds()-cpu_start
      <<",\n\"peak_rss_kib\":"<<usage.ru_maxrss
      <<",\n\"preloaded_grayscale_bytes\":"<<images.size()*images[0].total()
      <<",\n\"opencv_threads\":1,\n\"opencl\":false,\n\"viewer\":false\n}\n";
}
