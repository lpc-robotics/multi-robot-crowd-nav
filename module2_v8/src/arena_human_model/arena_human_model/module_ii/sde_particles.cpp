// Optional x86-64 backend for the frozen batch ABI. Each lane is one draw.
// No cross-particle reductions. Force contributions stay in their original order.
#include <immintrin.h>
#include <cmath>
#include <algorithm>
#include <cstdint>

#ifdef M2_VECTOR_LIBM
extern "C" __m512d _ZGVeN8v_exp(__m512d);
extern "C" __m512d _ZGVeN8v_tanh(__m512d);
#endif

namespace {
using Mask=__mmask8;
struct W {
    __m512d x;
    W(__m512d z):x(z){}
    W(double a=0.):x(_mm512_set1_pd(a)){}
};
inline W operator+(W a,W b){return _mm512_add_pd(a.x,b.x);}
inline W operator-(W a,W b){return _mm512_sub_pd(a.x,b.x);}
inline W operator*(W a,W b){return _mm512_mul_pd(a.x,b.x);}
inline W operator/(W a,W b){return _mm512_div_pd(a.x,b.x);}
inline W operator-(W a){return _mm512_sub_pd(_mm512_setzero_pd(),a.x);}
inline Mask operator<(W a,W b){return _mm512_cmp_pd_mask(a.x,b.x,_CMP_LT_OQ);}
inline Mask operator>(W a,W b){return _mm512_cmp_pd_mask(a.x,b.x,_CMP_GT_OQ);}
inline W select(Mask m,W yes,W no){return _mm512_mask_blend_pd(m,no.x,yes.x);}
inline W mx(W a,W b){return _mm512_max_pd(a.x,b.x);}
inline W clip(W a,W lo,W hi){return _mm512_min_pd(mx(a,lo).x,hi.x);}
inline W root(W a){return _mm512_sqrt_pd(a.x);}
inline W expo(W a){
#ifdef M2_VECTOR_LIBM
    return _ZGVeN8v_exp(a.x);
#else
    for(int i=0;i<8;++i)a.x[i]=std::exp(a.x[i]);
    return a;
#endif
}
inline W tangent(W a){
#ifdef M2_VECTOR_LIBM
    return _ZGVeN8v_tanh(a.x);
#else
    for(int i=0;i<8;++i)a.x[i]=std::tanh(a.x[i]);
    return a;
#endif
}
struct XY {W x,y;};
inline XY operator+(XY a,XY b){return {a.x+b.x,a.y+b.y};}
inline XY operator-(XY a,XY b){return {a.x-b.x,a.y-b.y};}
inline XY operator*(W a,XY b){return {a*b.x,a*b.y};}
inline XY load(const double* p){return {p[0],p[1]};}
inline W dot(XY a,XY b){return a.x*b.x+a.y*b.y;}
inline W length(XY a){return root(dot(a,a));}
inline XY choose(Mask m,XY yes,XY no){return {select(m,yes.x,no.x),select(m,yes.y,no.y)};}
inline XY limit(XY a,double vmax){
    W n=dot(a,a);
    Mask over=n>vmax*vmax;
    if(!over)return a;
    return select(over,vmax/root(mx(n,1.e-24)),1.)*a;
}
inline void cpa(XY d,XY rv,W dist,double gap,double sigma,double tau,double limit_t,XY& acc){
    const W approach=dot(d,rv);
    const Mask closing=approach< -1.e-4;
    if(!closing)return;
    const W vv=dot(rv,rv);
    const W tc=clip(-approach/mx(vv,1.e-6),0.,limit_t);
    const XY rc=d+tc*rv;
    const W dc=length(rc);
    const Mask near=static_cast<Mask>(~(dc>.05));
    XY dir=(1./mx(dc,1.e-9))*rc;
    if(near)dir=choose(near,(1./mx(root(vv),1.e-9))*XY{rv.y,-rv.x},dir);
    const W z=mx(0.,dc-gap)/sigma;
    const W weight=expo(-.5*z*z-tc/tau)*clip(-approach/mx(dist,.2),0.,2.);
    acc=acc+select(closing,weight,0.)*dir;
}
inline XY wall(XY x,const double* bounds){
    W best=x.x-bounds[0];
    XY dir{1.,0.};
    auto test=[&](W d,XY next){
        Mask use=d<best;
        best=select(use,d,best);
        dir=choose(use,next,dir);
    };
    test(bounds[1]-x.x,{-1.,0.});
    test(x.y-bounds[2],{0.,1.});
    test(bounds[3]-x.y,{0.,-1.});
    return expo(clip(-(best-.4)/.35,-30.,4.))*dir;
}
inline void diffuse(XY v,const double* noise,const double* c,XY& vn,XY& pn){
    const __m256i ix=_mm256_setr_epi32(0,4,8,12,16,20,24,28);
    W a=_mm512_i32gather_pd(ix,noise,8),b=_mm512_i32gather_pd(ix,noise+1,8);
    W d=_mm512_i32gather_pd(ix,noise+2,8),e=_mm512_i32gather_pd(ix,noise+3,8);
    W speed=length(v);
    Mask rest=speed<.1;
    W s=select(rest,c[8],c[6]),h=select(rest,c[8],c[7]);
    W du=s*(c[3]*a),dv=h*(c[3]*b);
    W dx=s*(c[4]*a+c[5]*d),dy=h*(c[4]*b+c[5]*e);
    W tx=select(rest,1.,v.x/mx(speed,1.e-9));
    W ty=select(rest,0.,v.y/mx(speed,1.e-9));
    vn=vn+XY{tx*du-ty*dv,ty*du+tx*dv};
    pn=pn+XY{tx*dx-ty*dy,ty*dx+tx*dy};
}
} // namespace

extern "C" int m2_particle_abi(){return 1;}

// Called only for 8,16,... particles with the same inputs as rollout_sde_batch_f64.
extern "C" int m2_particles(
    int K,int B,int N,int M,int H,int R,int L,int deterministic,
    const int32_t *modes,const int32_t *peds,const double *p0,const double *v0,
    const double *vraw,const double *continuation,const double *bounds,const double *params,
    const double *gate,const uint8_t *valid,const double *robot_p,const double *robot_v,
    const double *robot_s,const double *robot_d,const double *attention,const uint8_t *neighbor,
    const double *other_p,const double *other_v,const double *noise,double *paths,double *speeds){
    if(M<8 || M%8 || deterministic || !noise || H!=20 || K<1 || N<1 || B!=N*5 || R<1 || L!=N)return 1;
    const __m256i dest=_mm256_setr_epi32(0,40,80,120,160,200,240,280);
    #pragma omp parallel for collapse(2) schedule(static) if (K*B*M>=512)
    for(int k=0;k<K;++k){
        for(int b=0;b<B;++b){
            const int mode=modes[b],id=peds[b];
            const auto kb=static_cast<std::size_t>(k)*B+b;
            const double *c=params+21*b,*map=bounds+4*b;
            const uint8_t *visible=valid+kb*R;
            bool any=false;
            for(int r=0;r<R;++r)any|=(visible[r]!=0);
            for(int m=0;m<M;m+=8){
                XY x=load(p0+2*b),v=load(v0+2*b);
                for(int step=0;step<H;++step){
                    const auto tb=static_cast<std::size_t>(step)*B+b;
                    const auto ri=(static_cast<std::size_t>(step)*K*B+kb)*R;
                    const XY cont=load(continuation+2*tb);
                    XY request{},toward{},feed{},robot_cpa{},body{},ped_cpa{},human{};
                    W max_gain=0.;
                    Mask close=0;
                    for(int r=0;r<R;++r){
                        if(!visible[r])continue;
                        const auto rid=ri+r;
                        const XY rp=load(robot_p+2*rid),rv=load(robot_v+2*rid);
                        const XY d=x-rp;
                        const W distance=length(d),gap=distance-.75;
                        const XY away=(1./mx(distance,1.e-9))*d;
                        const double att=attention[kb*R+r];
                        if(mode==0){
                            W rel=dot(d,rv-v)/mx(distance,.1);
                            max_gain=mx(max_gain,clip(rel/.45,0.,1.)*clip((4.-distance)/2.2,0.,1.));
                        }else if(mode==1){
                            close|=(distance<8.);
                        }else if(mode==2){
                            toward=toward-(att*clip(c[10]*(gap-c[11]),-.35,c[12]))*away;
                        }else if(mode==3){
                            W positive=mx(0.,gap);
                            W deficit=visible[r]==1?mx(0.,c[11]-gap):W(0.);
                            W z=positive/2.8;
                            W weight=select(deficit>0.,expo(-.5*z*z),0.);
                            W tail=0.;
                            if(c[13]>0.){
                                W rel=dot(d,rv-v)/mx(distance,.1);
                                W speed=visible[r]==2?mx(dot(d,rv)/mx(distance,.1),rel):rel;
                                tail=select(speed>.02,c[13]*expo(-positive/c[14])*speed,0.);
                                weight=mx(weight,tail/std::max(c[12],1.e-6));
                            }
                            toward=toward+weight*away;
                            max_gain=mx(max_gain,clip(c[10]*deficit+tail,0.,c[12]));
                        }else{
                            XY delta=(rp+(c[11]+robot_s[rid])*load(robot_d+2*rid))-x;
                            W df=length(delta);
                            W speed=c[10]*tangent(df/.75);
                            toward=toward+(att*speed)*((1./mx(df,1.e-9))*delta);
                            W z=df/1.2;
                            feed=feed+(att*expo(-.5*z*z))*rv;
                        }
                        W mag=expo(clip((.15-gap)/.22,-30.,3.));
                        body=body+(visible[r]==1?mag:select(gap<.35,mag,0.))*away;
                        if(visible[r]==1)cpa(d,v-rv,distance,.75,.95,.9,1.6,robot_cpa);
                    }
                    if(mode==0)request=(c[9]*clip(1.-c[12]*max_gain,.25,1.))*cont;
                    else if(mode==1)request=choose(close,c[9]*load(vraw+2*b),.92*cont);
                    else if(mode==2)request=any?toward+c[9]*cont:.95*cont;
                    else if(mode==3){
                        W a=length(toward);
                        W gain=select(a>1.e-6,max_gain/mx(a,1.e-9),0.);
                        request=any?gain*toward+c[9]*cont:.90*cont;
                    }else if(any){
                        XY chase=limit(toward+.35*feed,1.35);
                        request=gate[b]*chase+(1.-gate[b])*cont+c[9]*cont;
                    }else request=.92*cont;
                    request=limit(request,1.55);
                    for(int h=0;h<L;++h){
                        if(!neighbor[b*L+h])continue;
                        const XY d=x-load(other_p+2*(tb*L+h));
                        const W dist=length(d);
                        const W mag=expo(clip(-(dist-.8)/.55,-30.,3.));
                        human=human+mag*((1./mx(dist,1.e-9))*d);
                        cpa(d,v-load(other_v+2*(b*L+h)),dist,.8,.8,.8,1.4,ped_cpa);
                    }
                    const XY env=c[15]*robot_cpa+c[16]*ped_cpa+c[17]*body+c[18]*human+c[19]*wall(x,map);
                    const XY a=limit(c[0]*(request-v)+env,3.);
                    XY xn=x+.1*v+c[2]*a,vn=v+c[1]*a;
                    diffuse(v,noise+4*((static_cast<std::size_t>(step)*N+id)*M+m),c,vn,xn);
                    x={clip(xn.x,map[0]+.4,map[1]-.4),clip(xn.y,map[2]+.4,map[3]-.4)};
                    v=limit(vn,1.6);
                    const auto offset=((kb*M+m)*H+step)*2;
                    _mm512_i32scatter_pd(paths+offset,dest,x.x.x,8);
                    _mm512_i32scatter_pd(paths+offset+1,dest,x.y.x,8);
                    _mm512_i32scatter_pd(speeds+offset,dest,v.x.x,8);
                    _mm512_i32scatter_pd(speeds+offset+1,dest,v.y.x,8);
                }
            }
        }
    }
    return 0;
}
