/* emu-qrdb-stub.cpp (L3): r4d_qsa_score_al_launch is r4d_qsa_score_al.hip's (the bench-only KF 1 form, -falign-loops=64 TU); the served
 * launch (KF 0) never calls it, so the emulator build links this refusing stub instead of the second TU */
#include "rad_abi.h"
extern "C" int r4d_qsa_score_al_launch(long, long, long, long, long, long, int, int, int, int, int, int, int, int, int, int, int, int,
                                       unsigned, unsigned, RadStream) { return -1; }
