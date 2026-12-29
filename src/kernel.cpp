// Batched GDP and benchmark computations. All input rows are consecutive.
// Each row of z has already been centered and whitened with divisor n.
#include <cmath>
#include <algorithm>
#include <vector>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#endif
using std::vector;
static double add(const double *a,int n){
    double s[8]={};
    int i=0;
    for(;i+7<n;i+=8) for(int j=0;j<8;++j)s[j]+=a[i+j];
    double b=((s[0]+s[1])+(s[2]+s[3]))+((s[4]+s[5])+(s[6]+s[7]));
    for(;i<n;++i)b+=a[i];
    return b;
}
static double expsum(double *tmp,int k){
#ifdef __APPLE__
    vvexp(tmp,tmp,&k);
#else
    for(int i=0;i<k;++i)tmp[i]=std::exp(tmp[i]);
#endif
    return add(tmp,k);
}
static double dist2(const double* a,const double* b,int d){
    double s=0;
    for(int j=0;j<d;++j){const double v=a[j]-b[j];s+=v*v;}
    return s;
}
// Enumerate each nonconstant product once in increasing coordinate order.
struct Hermite {
    int n,d;
    vector<double> h,workspace;
    Hermite(int n_,int d_): n(n_),d(d_),h(d*9*n),workspace((d+1)*n,1.){}
    void terms(int lo,int m,const double* prev,int depth,double *out){
        auto prod=workspace.data()+depth*n;
        for(int j=lo;j<d;++j) for(int l=1;m+l<=8;++l){
            auto s=h.data()+n*(9*j+l);
            for(int i=0;i<n;++i)prod[i]=prev[i]*s[i];
            if(m+l>=3){double v=add(prod,n); out[m+l-3]+=v*v/n;}
            if(j+1<d && m+l<8)terms(j+1,m+l,prod,depth+1,out);
        }
    }
    void run(const double *z,double *out){
        for(int j=0;j<d;++j){
            auto b=h.data()+9*j*n;
            for(int i=0;i<n;i++){b[i]=1.;b[n+i]=z[i*d+j];}
            for(int k=2;k<=8;++k){
                const double a=1/std::sqrt(k),c=std::sqrt(k-1.);
                for(int i=0;i<n;++i)b[k*n+i]=a*(b[n+i]*b[(k-1)*n+i]-c*b[(k-2)*n+i]);
            }
        }
        std::fill(out,out+6,0.);
        terms(0,0,workspace.data(),1,out);
    }
};
extern "C" void stats(int count,int n,int d,const double *data,const double *er,const double *kr,
                      double *ans,int with_comparisons, const double *grid){
    Hermite h(n,d);
    int pairs=n*(n-1)/2;
    vector<double> dist(pairs),sumrad(pairs),tmp(n*n),rad(n);
    const double beta2=.5*std::pow(n*(2.*d+1)/4.,2./(d+4));
    const double invsigma2[4]={beta2,4./d,1./d,.25/d};
    for(int b=0;b<count;b++){
        auto z=data+b*n*d;
        auto out=ans+b*25;
        h.run(z,out);
        double m4=0.;
        for(int i=0;i<n;i++){
            double r=0.;
            for(int j=0;j<d;++j)r+=z[i*d+j]*z[i*d+j];
            rad[i]=r; m4+=r*r;
        }
        int p=0;
        for(int i=0;i<n;i++) for(int j=0;j<i;j++,p++){
            dist[p]=dist2(z+i*d,z+j*d,d);
            sumrad[p]=rad[i]+rad[j];
        }
        for(int j=0;j<11;j++){
            double r=grid ? std::exp(-2*grid[j]) : std::exp(-1.-.2*j),a=.5*r/(1+r),c=.5*r/(1-r*r);
            // Diagonal is analytic. Squared distance avoids cancellation for x near y.
            for(int k=0;k<pairs;k++) tmp[k]=a*sumrad[k]-c*dist[k];
            double val=2*expsum(tmp.data(),pairs);
            for(int i=0;i<n;++i)tmp[i]=2*a*rad[i];
            val+=expsum(tmp.data(),n);
            out[6+j]=std::pow(1-r*r,-.5*d)*val/n-n;
        }
        if(!with_comparisons)continue;
        double u=m4/n-d*(d+2.);
        out[18]=out[0]+n*u*u/(8.*d*(d+2.));
        double self=0;
        for(int j=0;j<4;j++){
            double q=invsigma2[j];
            for(int k=0;k<pairs;k++)tmp[k]=-.5*q*dist[k];
            double xx=1+2*expsum(tmp.data(),pairs)/n;
            if(j==2)self=xx;
            for(int i=0;i<n;i++)tmp[i]=-.5*q/(1+q)*rad[i];
            out[j?19+j:17]=xx-2*std::pow(1+q,-.5*d)*expsum(tmp.data(),n)+n*std::pow(1+2*q,-.5*d);
        }
        double within=0;
        for(int k=0;k<pairs;++k)within+=std::sqrt(dist[k]);
        out[19]=-2*within/n; // Add analytically integrated terms in Python.
        auto e=er+b*n*d; auto g=kr+b*n*d;
        double cross=0,withinE=0;
        p=0;
        for(int i=0;i<n;i++)for(int j=0;j<i;j++,p++){
            withinE+=std::sqrt(dist2(e+i*d,e+j*d,d));
            tmp[p]=-.5/d*dist2(g+i*d,g+j*d,d);
        }
        double selfG=1+2*expsum(tmp.data(),pairs)/n;
        for(int i=0;i<n;i++)for(int j=0;j<n;j++){
            cross+=std::sqrt(dist2(z+i*d,e+j*d,d));
            tmp[i*n+j]=-.5/d*dist2(z+i*d,g+j*d,d);
        }
        out[23]=2*(cross-within-withinE)/n;
        out[24]=self+selfG-2*expsum(tmp.data(),n*n)/n;
    }
}
