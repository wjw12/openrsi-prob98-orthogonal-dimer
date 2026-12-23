import re, sys
D = "./"
W = {
 "phase35b": ({"L1": ["S0","S1","S2"], "L2H": ["L2"], "L32D": ["Q0","Q1","Q2\\+"]}, {"L1":1,"L2H":.5,"L32D":.25}),
 "phase37b": ({"L1": ["D9"], "L2H": ["L2"], "L32D": ["Q0","Q1","Q2\\+"]}, {"L1":1,"L2H":.5,"L32D":.25}),
 "phase43": ({"L1": ["D9"], "L2H": ["L2"], "L32D": ["Q0","Q1"], "L42D": ["L4"]}, {"L1":1,"L2H":.5,"L32D":.25,"L42D":.5}),
 "phase48_2d": ({"L1": ["D9"], "L2H": ["L2"], "L32D": ["Q0","Q1"], "L42D": ["L4_0","L4_1"]}, {"L1":1,"L2H":.5,"L32D":.25,"L42D":.5}),
 "phase45": ({"L2V":["C8"],"L1": ["S0","S1","S2"], "L2H": ["L2H"], "L32D": ["2D0"], "L42D": ["L4"], "L33D":["3D0"]}, {"L2V":1,"L1":1,"L2H":.5,"L32D":.25,"L42D":.5,"L33D":.5}),
}
W["phase46"]=W["phase45"]; W["phase47a"]=W["phase45"]
W["phase49"]=({"L2V":["C8"],"L1": ["S0","S1","S2"], "L2H": ["L2H"], "L32D": ["2D0"], "L42D": ["L42"], "L33D":["3D0"], "L43D":["L43"]}, {"L2V":1,"L1":1,"L2H":.5,"L32D":.25,"L42D":.5,"L33D":.5,"L43D":.25})
for ph in (sys.argv[1:] or W):
    fields, w = W[ph]; rows=[]
    for l in open(D+ph+".log"):
        m = re.search(r"(init|it\s+\d+)", l)
        if not m or "C8" not in l and "D9" not in l and "S0" not in l: continue
        tot=0; ok=True; vals={}
        for c, ks in fields.items():
            v=[]
            for k in ks:
                mm=re.search(r"(?<![A-Za-z0-9_])"+k+r"=(-?[\d.]+e[+-]\d+)", l)
                if mm: v.append(float(mm[1]))
            if not v: ok=False; break
            vals[c]=min(0,min(v)); tot+=w[c]*vals[c]
        if ok:
            f=re.search(r"f_c=(-?[\d.]+e[+-]\d+)", l)
            rows.append((m[1], "SER" in l or "init" in l, tot, float(f[1])))
    ser=[r for r in rows if r[1]]
    best=max(rows,key=lambda r:r[2])
    print("%-11s sum(w)=%.2f  first: bound/dimer=%.3e (f_c=%.2e)  best: %.3e at %s  last SER: %.3e at %s (f_c=%.2e)"%(ph,sum(w.values()),ser[0][2],ser[0][3],best[2],best[0],ser[-1][2],ser[-1][0],ser[-1][3]))
    if len(sys.argv)>1:
        for r in ser: print("   ",r[0],"%.3e"%r[2],"%.3e"%r[3])
