#pragma once
#include "tensor_io.hpp"
#include <cfloat>
namespace course {
COURSE_HD inline bool finite_float(float value){return value==value&&value<=FLT_MAX&&value>=-FLT_MAX;}
COURSE_HD inline float normalized(float x,float mean,float inv_std) {return (x-mean)*inv_std;}
COURSE_HD inline float feature_value(const float* image,const float* weights,const Shape& s,
                                    int j,float mean,float inv_std,int* winner) {
    int channel=j/(s.ph*s.pw),py=(j/s.pw)%s.ph,px=j%s.pw;
    float best=0;int selected=0;
    for(int dy=0;dy<2;++dy)for(int dx=0;dx<2;++dx) {
        int iy=py*4+dy*2,ix=px*4+dx*2;
        float sum=weights[s.conv_count()+channel];
        for(int c=0;c<s.c;++c)for(int ky=0;ky<5;++ky)for(int kx=0;kx<5;++kx)
            sum+=normalized(image[(size_t(c)*s.h+iy+ky)*s.w+ix+kx],mean,inv_std)*weights[((channel*s.c+c)*5+ky)*5+kx];
        // Do not let max/ReLU comparisons turn an overflowing accumulator into a valid-looking zero.
        if(!finite_float(sum)){if(winner)*winner=0;return NAN;}
        if(sum>best){best=sum;selected=iy*s.w+ix;}
    }
    if(winner)*winner=selected;
    return best;
}
COURSE_HD inline float logit_value(const float* features,const float* weights,const Shape& s,int k) {
    float sum=weights[s.fc_bias()+k];
    for(int j=0;j<s.features;++j)sum+=features[j]*weights[s.fc_base()+size_t(k)*s.features+j];
    return sum;
}
COURSE_HD inline float feature_gradient(const float* dz,const float* weights,float feature,const Shape& s,int j) {
    if(feature<=0)return 0;
    float sum=0;for(int k=0;k<s.k;++k)sum+=dz[k]*weights[s.fc_base()+size_t(k)*s.features+j];return sum;
}
COURSE_HD inline float conv_gradient_term(const float* image,const Shape& s,int q,int j,int winner,float df,float mean,float inv_std) {
    int oc=j/(s.ph*s.pw);
    if(size_t(q)>=s.conv_count())return q-int(s.conv_count())==oc?df:0;
    int qoc=q/(s.c*25);
    if(qoc!=oc)return 0;
    int c=(q/25)%s.c,ky=(q/5)%5,kx=q%5;
    return df*normalized(image[size_t(c)*s.h*s.w+winner+ky*s.w+kx],mean,inv_std);
}
} // namespace course
