// **************************************************************************
//                                  pppm.cu
//                             -------------------
//                           W. Michael Brown (ORNL)
//
//  Device code for PPPM acceleration
//
// __________________________________________________________________________
//    This file is part of the LAMMPS Accelerator Library (LAMMPS_AL)
// __________________________________________________________________________
//
//    begin                :
//    email                : brownw@ornl.gov
// ***************************************************************************

#if defined(NV_KERNEL) || defined(USE_HIP) || defined(USE_MUSA)

#include "lal_preprocessor.h"
#ifndef _DOUBLE_DOUBLE
_texture( pos_tex,float4);
_texture( q_tex,float);
#else
_texture_2d( pos_tex,int4);
_texture( q_tex,int2);
#endif

// Allow PPPM to compile without atomics for NVIDIA 1.0 cards, error
// generated at runtime with use of pppm/gpu
#if defined(NV_KERNEL) && (__CUDA_ARCH__ < 110)
#define atomicAdd(x,y) *(x)+=0
#endif

#else

#define pos_tex x_
#define q_tex q_
#pragma OPENCL EXTENSION cl_khr_global_int32_base_atomics: enable

#ifdef GRD_DBL
#if defined(cl_amd_fp64)
#pragma OPENCL EXTENSION cl_amd_fp64 : enable
#else
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#endif
#endif

#endif

// Number of threads per pencil for charge spread
#define PENCIL_SIZE MEM_THREADS
// Number of pencils per block for charge spread
#define BLOCK_PENCILS (PPPM_BLOCK_1D/PENCIL_SIZE)

__kernel void particle_map(const __global numtyp4 *restrict x_,
                           const __global numtyp *restrict q_,
                           const grdtyp delvolinv, const int nlocal,
                           __global int *restrict counts,
                           __global grdtyp4 *restrict ans,
                           const grdtyp b_lo_x, const grdtyp b_lo_y,
                           const grdtyp b_lo_z, const grdtyp delxinv,
                           const grdtyp delyinv, const grdtyp delzinv,
                           const int nlocal_x, const int nlocal_y,
                           const int nlocal_z, const int atom_stride,
                           const int max_atoms,
                           __global int *restrict error) {
  // ii indexes the two interacting particles in gi
  int ii=GLOBAL_ID_X;

  // Resequence the atom indices to avoid collisions during atomic ops
  int nthreads=GLOBAL_SIZE_X;
  ii=fast_mul(ii,PPPM_BLOCK_1D);
  ii-=(ii/nthreads)*(nthreads-1);

  int nx,ny,nz;

  if (ii<nlocal) {
    numtyp4 p;
    fetch4(p,ii,pos_tex);
    grdtyp4 delta;
    fetch(delta.w,ii,q_tex);
    delta.w*=delvolinv;

    if (delta.w!=(grdtyp)0.0) {
      delta.x=(p.x-b_lo_x)*delxinv;
      nx=delta.x;
      delta.y=(p.y-b_lo_y)*delyinv;
      ny=delta.y;
      delta.z=(p.z-b_lo_z)*delzinv;
      nz=delta.z;

      if (delta.x<(grdtyp)0 || delta.y<(grdtyp)0 || delta.z<(grdtyp)0 ||
          nx>=nlocal_x || ny>=nlocal_y || nz>=nlocal_z)
        *error=1;
      else {
        delta.x=nx+(grdtyp)0.5-delta.x;
        delta.y=ny+(grdtyp)0.5-delta.y;
        delta.z=nz+(grdtyp)0.5-delta.z;

        int i=nz*nlocal_y*nlocal_x+ny*nlocal_x+nx;
        int old=atom_add(counts+i, 1);
        if (old>=max_atoms) {
          *error=2;
          atom_add(counts+i, -1);
        } else
          ans[atom_stride*old+i]=delta;
      }
    }
  }
}

/* --------------------------- */

__kernel void make_rho(const __global int *restrict counts,
                       const __global grdtyp4 *restrict atoms,
                       __global grdtyp *restrict brick,
                       const __global grdtyp *restrict _rho_coeff,
                       const int atom_stride, const int npts_x,
                       const int npts_y, const int npts_z, const int nlocal_x,
                       const int nlocal_y, const int nlocal_z,
                       const int order_m_1, const int order, const int order2) {
  __local float rho_coeff[PPPM_MAX_SPLINE*PPPM_MAX_SPLINE];
  __local float front[BLOCK_PENCILS][PENCIL_SIZE+PPPM_MAX_SPLINE];
  float ans[PPPM_MAX_SPLINE];

  int tid=THREAD_ID_X;
  if (tid<order2+order)
    rho_coeff[tid]=_rho_coeff[tid];

  int pid=tid/PENCIL_SIZE;
  int fid=tid%PENCIL_SIZE;
  int fid_halo=PENCIL_SIZE+fid;
  if (fid<order)
    front[pid][fid_halo]=0.0;

  __syncthreads();

  int bt=BLOCK_ID_X*BLOCK_PENCILS+pid;
  int ny=bt%npts_y;
  int nz=bt/npts_y;
  int y_start=0;
  int z_start=0;
  int y_stop=order;
  int z_stop=order;
  if (ny<order_m_1)
    y_start=order_m_1-ny;
  if (nz<order_m_1)
    z_start=order_m_1-nz;
  if (ny>=nlocal_y)
    y_stop-=ny-nlocal_y+1;
  if (nz>=nlocal_z)
    z_stop-=nz-nlocal_z+1;
  int z_stride=fast_mul(nlocal_x,nlocal_y);

  int loop_count=npts_x/PENCIL_SIZE+1;
  int nx=fid;
  int pt=fast_mul(nz,fast_mul(npts_y,npts_x))+fast_mul(ny,npts_x)+nx;
  for (int i=0 ; i<loop_count; i++) {
    for (int n=0; n<order; n++)
      ans[n]=0.0;
    if (nx<nlocal_x && nz<npts_z) {
      int z_pos=fast_mul(nz+z_start-order_m_1,z_stride);
      for (int m=z_start; m<z_stop; m++) {
        int y_pos=fast_mul(ny+y_start-order_m_1,nlocal_x);
        for (int l=y_start; l<y_stop; l++) {
          int pos=z_pos+y_pos+nx;
          int natoms=fast_mul(counts[pos],atom_stride);
          for (int row=pos; row<natoms; row+=atom_stride) {
            grdtyp4 delta=atoms[row];
            float4 f_delta {(float)delta.x, (float)delta.y, (float)delta.z, (float)delta.w};

            float rho1d_1 = 0.0;
            float rho1d_2 = 0.0;
            for (int k=order2+order-1; k > -1; k-=order) {
              rho1d_1=rho_coeff[k-l]+rho1d_1*f_delta.y;
              rho1d_2=rho_coeff[k-m]+rho1d_2*f_delta.z;
            }
            f_delta.w*=rho1d_1*rho1d_2;

            for (int n=0; n<order; n++) {
              float rho1d_0=0.0;
              for (int k=order2+n; k>=n; k-=order)
                rho1d_0=rho_coeff[k]+rho1d_0*f_delta.x;
              ans[n]+=f_delta.w*rho1d_0;
            }
          }
          y_pos+=nlocal_x;
        }
        z_pos+=z_stride;
      }
    }

    __syncwarp();
    if (fid<order) {
      front[pid][fid]=front[pid][fid_halo];
      front[pid][fid_halo]=0.0;
    } else
      front[pid][fid]=0.0;

    for (int n=0; n<order; n++) {
      front[pid][fid+n]+=ans[n];
      __syncwarp();
    }

    if (nx<npts_x && nz<npts_z)
      brick[pt]=front[pid][fid];
    pt+=PENCIL_SIZE;
    nx+=PENCIL_SIZE;
  }
}


__kernel void convert(
    const grdtyp4* brick_d,
    numtyp3* brick_f,
    const unsigned int n) 
{
   unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {

        brick_f[idx] = numtyp3{
            (numtyp)brick_d[idx].x,
            (numtyp)brick_d[idx].y, 
            (numtyp)brick_d[idx].z
        };
    }
}

#define PPPM_PRE_CALCULATION \
  __local grdtyp rho_coeff[PPPM_MAX_SPLINE*PPPM_MAX_SPLINE]; \
  __local grdtyp rho1d_0[PPPM_MAX_SPLINE][PPPM_BLOCK_1D]; \
  __local grdtyp rho1d_1[PPPM_MAX_SPLINE][PPPM_BLOCK_1D]; \
  \
  int tid=THREAD_ID_X; \
  if (tid<order2+order)  rho_coeff[tid]=_rho_coeff[tid]; \
  __syncthreads_lm(); \
  int ii=tid+BLOCK_ID_X*BLOCK_SIZE_X; \
  int nx,ny,nz; \
  numtyp tx,ty,tz; \
  if (ii<nlocal) { \
    numtyp4 p; \
    grdtyp qs; \
    numtyp3 ek; \
    int mz; \
    fetch4(p,ii,pos_tex); \
    fetch(qs,ii,q_tex); \
    qs*=qqrd2e_scale; \
    \
    ek.x=(numtyp)0.0; \
    ek.y=(numtyp)0.0; \
    ek.z=(numtyp)0.0; \
    \
    if (qs!=(grdtyp)0.0) { \
      tx=(p.x-b_lo_x)*delxinv; \
      nx=tx; \
      ty=(p.y-b_lo_y)*delyinv; \
      ny=ty; \
      tz=(p.z-b_lo_z)*delzinv; \
      nz=tz; \
      \
      numtyp dx, dy, dz; \
      CALC_DELTAS(dx, dy, dz, nx, ny, nz, tx, ty, tz); \
      \
      for (int k=0; k<order; k++) { \
        rho1d_0[k][tid]=(grdtyp)0.0; \
        rho1d_1[k][tid]=(grdtyp)0.0; \
        for (int l=order2+k; l>=k; l-=order) { \
          rho1d_0[k][tid]=rho_coeff[l]+rho1d_0[k][tid]*dx; \
          rho1d_1[k][tid]=rho_coeff[l]+rho1d_1[k][tid]*dy; \
        } \
      } \
      \
      mz=fast_mul(nz,npts_yx)+nx; \
      \
      for (int n=0; n<order; n++) { \
        numtyp rho1d_2=(numtyp)0.0; \
        for (int k=order2+n; k>=n; k-=order) \
          rho1d_2=rho_coeff[k]+rho1d_2*dz; \
        numtyp z0=(numtyp)qs*rho1d_2; \
        int my=mz+fast_mul(ny,npts_x); \
        \
        for (int m=0; m<order; m++) { \
          numtyp y0=z0*rho1d_1[m][tid];

#define PPPM_POST_CALCULATION \
        my+=npts_x; } mz+=npts_yx; } } \
        ans[ii]=(acctyp3){(acctyp)ek.x, (acctyp)ek.y, (acctyp)ek.z};

#ifdef MUSA_INLINE_ASM
#define CALC_DELTAS(dx, dy, dz, nx, ny, nz, tx, ty, tz) \
    n3 nf{(numtyp)nx + 0.5f, \
          (numtyp)ny + 0.5f, \
          (numtyp)nz + 0.5f}; \
    n3 t{tx, ty, tz}; \
    n3 d = nf - t; \
    dx = d.x; \
    dy = d.y; \
    dz = d.z;
#else
#define CALC_DELTAS(dx, dy, dz, nx, ny, nz, tx, ty, tz) \
    dx = nx + (numtyp)0.5 - tx; \
    dy = ny + (numtyp)0.5 - ty; \
    dz = nz + (numtyp)0.5 - tz;
#endif

__kernel void interp_mix_3(const __global numtyp4 *restrict x_,
                     const __global numtyp *restrict q_,
                     const int nlocal,
                     const __global numtyp3 *restrict brick,
                     const __global grdtyp *restrict _rho_coeff,
                     const int npts_x, const int npts_yx, const grdtyp b_lo_x,
                     const grdtyp b_lo_y, const grdtyp b_lo_z,
                     const grdtyp delxinv,  const grdtyp delyinv,
                     const grdtyp delzinv, const int order,
                     const int order2, const grdtyp qqrd2e_scale,
                     __global acctyp3 *restrict ans) {

    PPPM_PRE_CALCULATION

    numtyp x0_0 = y0 * rho1d_0[0][tid];
    numtyp x0_1 = y0 * rho1d_0[1][tid];
    numtyp x0_2 = y0 * rho1d_0[2][tid];
    
    numtyp3 el0 = brick[my + 0];
    numtyp3 el1 = brick[my + 1];
    numtyp3 el2 = brick[my + 2];
    
    ek.x -= x0_0 * el0.x + x0_1 * el1.x + x0_2 * el2.x;
    ek.y -= x0_0 * el0.y + x0_1 * el1.y + x0_2 * el2.y;
    ek.z -= x0_0 * el0.z + x0_1 * el1.z + x0_2 * el2.z;

    PPPM_POST_CALCULATION
  }
}

__kernel void interp_mix_5(const __global numtyp4 *restrict x_,
                     const __global numtyp *restrict q_,
                     const int nlocal,
                     const __global numtyp3 *restrict brick,
                     const __global grdtyp *restrict _rho_coeff,
                     const int npts_x, const int npts_yx, const grdtyp b_lo_x,
                     const grdtyp b_lo_y, const grdtyp b_lo_z,
                     const grdtyp delxinv,  const grdtyp delyinv,
                     const grdtyp delzinv,  const int order,
                     const int order2, const grdtyp qqrd2e_scale,
                     __global acctyp3 *restrict ans) {

    PPPM_PRE_CALCULATION

    numtyp x0_0 = y0 * rho1d_0[0][tid];
    numtyp x0_1 = y0 * rho1d_0[1][tid];
    numtyp x0_2 = y0 * rho1d_0[2][tid];
    numtyp x0_3 = y0 * rho1d_0[3][tid];
    numtyp x0_4 = y0 * rho1d_0[4][tid];

    numtyp3 el0 = brick[my + 0];
    numtyp3 el1 = brick[my + 1];
    numtyp3 el2 = brick[my + 2];
    numtyp3 el3 = brick[my + 3];
    numtyp3 el4 = brick[my + 4];

    ek.x -= x0_0 * el0.x + x0_1 * el1.x + x0_2 * el2.x + x0_3 * el3.x + x0_4 * el4.x;
    ek.y -= x0_0 * el0.y + x0_1 * el1.y + x0_2 * el2.y + x0_3 * el3.y + x0_4 * el4.y;
    ek.z -= x0_0 * el0.z + x0_1 * el1.z + x0_2 * el2.z + x0_3 * el3.z + x0_4 * el4.z;

    PPPM_POST_CALCULATION
  }
}

__kernel void interp_mix_7(const __global numtyp4 *restrict x_,
                     const __global numtyp *restrict q_,
                     const int nlocal,
                     const __global numtyp3 *restrict brick,
                     const __global grdtyp *restrict _rho_coeff,
                     const int npts_x, const int npts_yx, const grdtyp b_lo_x,
                     const grdtyp b_lo_y, const grdtyp b_lo_z,
                     const grdtyp delxinv,  const grdtyp delyinv,
                     const grdtyp delzinv,  const int order,
                     const int order2, const grdtyp qqrd2e_scale,
                     __global acctyp3 *restrict ans) {

    PPPM_PRE_CALCULATION

    numtyp x0_0 = y0 * rho1d_0[0][tid];
    numtyp x0_1 = y0 * rho1d_0[1][tid];
    numtyp x0_2 = y0 * rho1d_0[2][tid];
    numtyp x0_3 = y0 * rho1d_0[3][tid];
    numtyp x0_4 = y0 * rho1d_0[4][tid];
    numtyp x0_5 = y0 * rho1d_0[5][tid];
    numtyp x0_6 = y0 * rho1d_0[6][tid];

    numtyp3 el0 = brick[my + 0];
    numtyp3 el1 = brick[my + 1];
    numtyp3 el2 = brick[my + 2];
    numtyp3 el3 = brick[my + 3];
    numtyp3 el4 = brick[my + 4];
    numtyp3 el5 = brick[my + 5];
    numtyp3 el6 = brick[my + 6];

    ek.x -= x0_0 * el0.x + x0_1 * el1.x + x0_2 * el2.x + x0_3 * el3.x + x0_4 * el4.x + x0_5 * el5.x + x0_6 * el6.x;
    ek.y -= x0_0 * el0.y + x0_1 * el1.y + x0_2 * el2.y + x0_3 * el3.y + x0_4 * el4.y + x0_5 * el5.y + x0_6 * el6.y;
    ek.z -= x0_0 * el0.z + x0_1 * el1.z + x0_2 * el2.z + x0_3 * el3.z + x0_4 * el4.z + x0_5 * el5.z + x0_6 * el6.z;

    PPPM_POST_CALCULATION
  }
}

__kernel void interp_mix_general(const __global numtyp4 *restrict x_,
                     const __global numtyp *restrict q_,
                     const int nlocal,
                     const __global grdtyp4 *restrict brick,
                     const __global grdtyp *restrict _rho_coeff,
                     const int npts_x, const int npts_yx, const grdtyp b_lo_x,
                     const grdtyp b_lo_y, const grdtyp b_lo_z,
                     const grdtyp delxinv,  const grdtyp delyinv,
                     const grdtyp delzinv, const int order,
                     const int order2, const grdtyp qqrd2e_scale,
                     __global acctyp3 *restrict ans) {
    PPPM_PRE_CALCULATION
    for (int l=0; l<order; l++) {
      grdtyp x0=y0*rho1d_0[l][tid];
      grdtyp4 el=brick[my+l];
      ek.x-=x0*el.x;
      ek.y-=x0*el.y;
      ek.z-=x0*el.z;
    }
    PPPM_POST_CALCULATION
  }
}

