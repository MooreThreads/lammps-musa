#ifndef MTD_MACROS_H
#define MTD_MACROS_H

#include <cstdio>
#include <cassert>
#include <musa.h>

#define MUSA_INT_TYPE size_t

// Use the primary context for GPU access to enable compatibility with tools
// like OpenMPI accessing the GPU through the runtime interface.
// Set to 0 to revert to old behavior
#ifndef GERYON_MTD_PRIMARY_CONTEXT
#define GERYON_MTD_PRIMARY_CONTEXT 1
#endif

#ifdef MPI_GERYON
#include "mpi.h"
#define MTD_GERYON_EXIT                           \
  do {                                            \
    int is_final;                                 \
    MPI_Finalized(&is_final);                     \
    if (!is_final) MPI_Abort(MPI_COMM_WORLD, -1); \
  } while (0)
#else
#define MTD_GERYON_EXIT assert(0 == 1)
#endif

#ifndef UCL_GERYON_EXIT
#define UCL_GERYON_EXIT MTD_GERYON_EXIT
#endif

#ifdef UCL_DEBUG
#define UCL_SYNC_DEBUG
#define UCL_DESTRUCT_CHECK
#define UCL_DEBUG_ARG(arg) arg
#else
#define UCL_DEBUG_ARG(arg)
#endif

#ifndef UCL_NO_API_CHECK

#define MU_SAFE_CALL_NS(call)                                                 \
  do {                                                                        \
    MUresult err = call;                                                      \
    if (MUSA_SUCCESS != err) {                                                \
      fprintf(stderr,                                                         \
              "Musa driver error %d in call at file '%s' in line %i.\n", err, \
              __FILE__, __LINE__);                                            \
      MTD_GERYON_EXIT;                                                        \
    }                                                                         \
  } while (0)

#ifdef UCL_SYNC_DEBUG

#define MU_SAFE_CALL(call)                                                    \
  do {                                                                        \
    MU_SAFE_CALL_NS(call);                                                    \
    MUresult err = muCtxSynchronize();                                        \
    if (MUSA_SUCCESS != err) {                                                \
      fprintf(stderr, "Musa driver error %d in file '%s' in line %i.\n", err, \
              __FILE__, __LINE__);                                            \
      MTD_GERYON_EXIT;                                                        \
    }                                                                         \
  } while (0)

#else

#define MU_SAFE_CALL(call) MU_SAFE_CALL_NS(call)

#endif

#else  // not DEBUG

// void macros for performance reasons
#define MU_SAFE_CALL_NS(call) call
#define MU_SAFE_CALL(call) call

#endif

#ifdef UCL_DESTRUCT_CHECK

#define MU_DESTRUCT_CALL(call) MU_SAFE_CALL(call)
#define MU_DESTRUCT_CALL_NS(call) MU_SAFE_CALL_NS(call)

#else

#define MU_DESTRUCT_CALL(call) call
#define MU_DESTRUCT_CALL_NS(call) call

#endif

#endif
