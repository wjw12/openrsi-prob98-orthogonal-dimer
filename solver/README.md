# Optimizer

Finds the coefficients of the auxiliary operators. macOS with Apple silicon and the Accelerate framework. Run everything from this folder.

    ./p58/build.sh climb climb58
    ./p55/build.sh export_new
    ./p54/build.sh to49

Search at fixed couplings, starting from an earlier solution:

    ./p58/climb58 --start ../solutions/x_g0.623_h0.09.bin --g 0.6235 --h 0.09 --t 1 --inner 12 --maxinner 80 --threads 3 --dir out

Turn a solution into a certificate and check it:

    ./p58/certificate.sh ../solutions/x_g0.6235_h0.09.bin 1247/2000 9/100 out L1=2e-6 L2_V=2e-6 L2_H=2e-6 L3_3D=5e-7 L3_2D=5e-7
    python3 out/folder/check.py

The second command reproduces `../submission/g_at_h0.09/parameters.npz` exactly (with 1 to 3 BLAS threads; with more threads a few of the stored integers can differ by 1).

The single-layer certificate:

    cp su2_8spin_U.bin su2_12spin.bin rdm23_basis.bin p52/
    cp rdm23_basis.bin p52/snap/ && (cd p52/snap && python3 make_P.py product)
    cd p52
    clang++ -O3 -std=c++20 -mcpu=native -pthread -framework Accelerate -DACCELERATE_NEW_LAPACK -Wl,-stack_size,0x4000000 ../certify/export_2d.cpp -o export_2d
    VECLIB_MAXIMUM_THREADS=1 ./export_2d ../../solutions/x_single_layer_g0.65018675.bin operators.bin
    python3 ../certify/final/make_certificate.py 2D operators.bin ../rdm23_basis.bin 0.9925 out L1=3.75e-6 L2_H=3.7e-7 L3_2D=9.3e-6

In comments, `prob98/` means this folder.

| Folder | Contents |
|---|---|
| p58 | optimizer used for the submitted three-dimensional certificates |
| p52 | optimizer for the single layer |
| newton | development of the second-order method used in p58 |
| p54, p55, p56 | first-order (L-BFGS) optimizers and the export of solutions |
| p57 | optimizer for the nine-dimer cluster |
| p4 | bundle method that preceded these |
| certify | certificate generator and checker |
