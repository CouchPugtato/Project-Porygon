#pragma once
#ifdef _WIN32
#include <windows.h>
static inline double wall_time(void) {
    LARGE_INTEGER ticks, frequency;
    QueryPerformanceCounter(&ticks);
    QueryPerformanceFrequency(&frequency);
    return (double)ticks.QuadPart / frequency.QuadPart;
}
#else
#include <omp.h>
static inline double wall_time(void) { return omp_get_wtime(); }
#endif
