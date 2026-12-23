s=open("../phase49_3d_victory.cpp").read()
def rep(a,b):
    global s
    assert s.count(a)==1,(a,s.count(a)); s=s.replace(a,b)
rep("using Mat256 = std","struct InlineThread { template<class F> explicit InlineThread(F&& f){ f(); } void join(){} };\nusing Mat256 = std")
s=s.replace("std::thread","InlineThread")
i=s.index("std::ofstream fout(path"); j=s.index("};",i); s=s[:i]+"(void)path;(void)x;(void)fc_val;\n    "+s[j:]
assert "ofstream" not in s
# random symmetric parameters, then symmetry tests at the point where all matvecs exist
rep("        OracleOut out;\n        // Phase A",r'''        OracleOut out;
        {
            auto nrm=[](const std::vector<double>& v){ return std::sqrt(cblas_ddot((int)v.size(),v.data(),1,v.data(),1)); };
            uint64_t rs=12345; auto rnd=[&](){ rs=rs*6364136223846793005ULL+1442695040888963407ULL; return double(int64_t(rs>>11))/double(1ULL<<53)-0.5; };
            auto test=[&](const char* nm,int dim,auto&& mv,auto&& U){ std::vector<double> v(dim),a,b,c(dim),Uv(dim); for(double& t:v)t=rnd(); U(v,Uv); mv(Uv,a); mv(v,b); U(b,c); double nb=nrm(b); for(int i=0;i<dim;++i)c[i]-=a[i]; std::cout<<"  "<<nm<<" ||[H,U]v||/||Hv|| = "<<std::scientific<<nrm(c)/nb<<std::endl; };
            auto c2i=[](int x,int y,int z){return x+2*y+4*z;};
            for(int g=0;g<4;++g) for(int loc=0;loc<2;++loc){
                std::array<int,8> p{};
                for(int z=0;z<2;++z)for(int y=0;y<2;++y)for(int x=0;x<2;++x){ int nx=x,ny=y,nz=z; if(g==0)nx=1-x; if(g==1)ny=1-y; if(g==2){nx=1-y;ny=x;} if(g==3)nz=1-z; p[c2i(x,y,z)]=c2i(nx,ny,nz);} 
                auto U=[&](const std::vector<double>& in,std::vector<double>& o){ for(int i=0;i<dim8_5;++i){ auto c=sp5[8].cfgs[i]; std::array<int,8> n{}; double sg=1; for(int k=0;k<8;++k){ n[p[k]]=c[k]; if(loc) sg*=sub5.r90_sgn[c[k]]; } o[sp5[8].code_to_idx[sp5[8].encode(n)]]=sg*in[i]; } };
                std::string nm=std::string("L4_3D k0 ")+(g==0?"mirror x":g==1?"mirror y":g==2?"rotation 90":"mirror z")+(loc?" with local R90":" without local R90");
                test(nm.c_str(),dim8_5,mv_L43D_k0,U);
            }
            for(int m=0;m<3;++m){
                const int perm[3][6]={{2,1,0,5,4,3},{3,4,5,0,1,2},{5,4,3,2,1,0}};
                auto U=[&](const std::vector<double>& in,std::vector<double>& o){ for(int i=0;i<dim6;++i){ auto c=sp6[6].cfgs[i]; std::array<int,6> n{}; for(int k=0;k<6;++k) n[perm[m][k]]=c[k]; o[sp6[6].code_to_idx[sp6[6].encode(n)]]=in[i]; } };
                test(m==0?"L4_2D k0 mirror x":m==1?"L4_2D k0 mirror y":"L4_2D k0 both",dim6,mv_L42D_k0,U);
            }
            const int pX[9]={0,1,8,6,4,7,3,5,2}, fX[9]={0,1,0,1,1,0,1,0,0}, pY[9]={0,4,7,3,1,8,6,2,5}, fY[9]={1,0,1,0,0,1,0,1,1};
            for(int Se:{0,1}) for(int w=0;w<2;++w){ const int* pp=w?pY:pX; const int* ff=w?fY:fX; const auto& sp=sp_env[Se];
                auto U=[&](const std::vector<double>& in,std::vector<double>& o){ for(int im=0;im<=2*Se;++im) for(size_t k=0;k<sp.states_m[im].size();++k){ uint32_t st=sp.states_m[im][k],n=0; for(int dd=0;dd<9;++dd){ int b0=(st>>(2*dd))&1,b1=(st>>(2*dd+1))&1; if(ff[dd])std::swap(b0,b1); n|=(uint32_t(b0)<<(2*pp[dd]))|(uint32_t(b1)<<(2*pp[dd]+1)); } o[sp.m_offset[im]+sp.state_to_idx_18[n]]=in[sp.m_offset[im]+k]; } };
                test((std::string("L1 Se=")+std::to_string(Se)+(w?" My":" Mx")).c_str(),sp.dim,make_mv1(Se,Se?2:0),U); }
            std::exit(0);
        }
        // Phase A''')
rep("    std::array<std::vector<double>, N_RITZ> wv;\n    auto res0",r'''    std::array<std::vector<double>, N_RITZ> wv;
    { Params P; P.init(pt12, sub6.n_w4_params, sub5.n_w4_params); unpack_params(theta_c,P);
      uint64_t rs=777; auto rnd=[&](){ rs=rs*6364136223846793005ULL+1442695040888963407ULL; return double(int64_t(rs>>11))/double(1ULL<<53)-0.5; };
      for(double& t:P.W4_2D)t=rnd(); for(double& t:P.W4_H3D)t=rnd(); for(double& t:P.W4_V3D)t=rnd();
      for(double& t:P.U2D.PP)t=rnd(); for(double& t:P.UH3D.PP)t=rnd(); for(double& t:P.UV3D.PP)t=rnd();
      sub6.project_w4_horiz(P.W4_2D); sub5.project_w4_horiz(P.W4_H3D); sub5.project_w4_vert(P.W4_V3D);
      proj6_2.project_2body(P.U2D.PP,false); proj5_2.project_2body(P.UH3D.PP,false); proj5_2.project_2body(P.UV3D.PP,true);
      theta_c=pack_params(P,false); }
    auto res0''')
open("p49_sym.cpp","w").write(s)
