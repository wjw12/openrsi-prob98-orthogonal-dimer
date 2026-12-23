s=open("../phase46_3d_wv_victory.cpp").read()
def rep(a,b,cnt=1):
    global s
    assert s.count(a)>=1,(a,s.count(a)); s=s.replace(a,b) if cnt==0 else s.replace(a,b,cnt)
rep("using Mat256 = ","struct InlineThread { template<class F> explicit InlineThread(F&& f){ f(); } void join(){} };\nusing Mat256 = ")
s=s.replace("std::thread","InlineThread").replace("#include <InlineThread>","#include <thread>")
rep("const double g_test = 0.630, h_tot = 0.090;","double g_test = 0.630, h_tot = 0.090; bool audit_rq = false;")
i=s.index("std::ofstream fout(path"); j=s.index("};",i); s=s[:i]+"(void)path;(void)x;(void)fc_val;\n    "+s[j:]
rep("        OracleOut out;\n        // Phase A","""        OracleOut out;
        if (audit_rq) {
            auto rq=[&](auto&& mv,const std::vector<double>& v){ std::vector<double> y; mv(v,y); return cblas_ddot((int)v.size(),v.data(),1,y.data(),1); };
            const int ks[5]={1,2,3,14,15}, Se[5]={0,1,2,0,1}, nu[5]={0,1,2,2,2};
            for(int a=0;a<5;++a){ out.ritz[ks[a]].lam_min=rq(make_mv1(Se[a],nu[a]),wv[ks[a]]); }
            out.ritz[0].lam_min=rq(mv_L2V,wv[0]);
            return out;
        }
        // Phase A""")
i=s.index("    std::vector<Cut> bundle;"); 
s=s[:i]+r'''
    const char* nm[16]={"L2V","L1(0,0)","L1(1,1)","L1(2,2)","L2H","L32D_k0","L32D_k1q0","L32D_k1q1","L32D_k1q2","L42D_k0","L33D_k0","L33D_k1q0","L33D_k1q1","L33D_k1q2","L1(0,2)","L1(1,2)"};
    std::cout<<std::scientific<<std::setprecision(4);
    for(int k=0;k<16;++k){ std::cout<<"  "<<nm[k]<<" dim="<<res0.ritz[k].vecs[0].size()<<" :"; for(double e:res0.ritz[k].evals) std::cout<<" "<<e; std::cout<<"\n"; }
    std::cout<<"  small sectors 2D "<<res0.min_ge2_2d<<"  3D "<<res0.min_ge2_3d<<std::endl;
    audit_rq=true;
    double dg=0.01,dh=0.01; const int ks[6]={1,2,3,14,15,0};
    auto r00=eval_oracle(theta_c,wv,1,1,1); g_test+=dg; auto r10=eval_oracle(theta_c,wv,1,1,1); g_test-=dg; h_tot+=dh; auto r01=eval_oracle(theta_c,wv,1,1,1); h_tot-=dh;
    for(int k:ks) std::cout<<"  slope "<<nm[k]<<" val="<<r00.ritz[k].lam_min<<" d/dg="<<(r10.ritz[k].lam_min-r00.ritz[k].lam_min)/dg<<" d/dh="<<(r01.ritz[k].lam_min-r00.ritz[k].lam_min)/dh<<"\n";
    for(int k:{1,5,10}) { std::ofstream f(std::string("./audit_proof/vec46_")+std::to_string(k)+".bin",std::ios::binary); for(auto&v:res0.ritz[k].vecs) f.write((const char*)v.data(),v.size()*8); }
    return 0;
}
'''
assert s.count("ofstream")==1, s.count("ofstream")
open("p46_diag.cpp","w").write(s)
