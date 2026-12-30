#include "network.cuh"
int main(int argc,char** argv) {
    try {
#if defined(COURSE_TRAIN) && !defined(COURSE_INFER)
        return course::train_main(argc,argv);
#elif defined(COURSE_INFER) && !defined(COURSE_TRAIN)
        return course::infer_main(argc,argv);
#else
#error Define exactly one of COURSE_TRAIN or COURSE_INFER
#endif
    }catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<'\n';return 1;}
}
