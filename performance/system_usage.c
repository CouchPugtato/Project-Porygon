#define _WIN32_WINNT 0x0601
#include <windows.h>
#include <pdh.h>
#include <pdhmsg.h>
#include <stdio.h>
#include <stdint.h>

static uint64_t ticks(FILETIME value) {
    return ((uint64_t)value.dwHighDateTime << 32) | value.dwLowDateTime;
}

static double counter(PDH_HCOUNTER handle) {
    PDH_FMT_COUNTERVALUE value;
    if (!handle || PdhGetFormattedCounterValue(handle, PDH_FMT_DOUBLE, NULL, &value) != ERROR_SUCCESS ||
        (value.CStatus != PDH_CSTATUS_VALID_DATA && value.CStatus != PDH_CSTATUS_NEW_DATA)) return -1;
    return value.doubleValue;
}

static double rate(PDH_HCOUNTER handle) {
    double bytes = counter(handle);
    return bytes < 0 ? -1 : bytes / 1048576;
}

int main(void) {
    PDH_HQUERY query = NULL;
    PDH_HCOUNTER reads = NULL, writes = NULL, idleDisk = NULL;
    if (PdhOpenQueryW(NULL, 0, &query) == ERROR_SUCCESS) {
        PdhAddEnglishCounterW(query, L"\\PhysicalDisk(_Total)\\Disk Read Bytes/sec", 0, &reads);
        PdhAddEnglishCounterW(query, L"\\PhysicalDisk(_Total)\\Disk Write Bytes/sec", 0, &writes);
        PdhAddEnglishCounterW(query, L"\\PhysicalDisk(_Total)\\% Idle Time", 0, &idleDisk);
    }
    uint64_t lastIdle = 0, lastTotal = 0;
    while (getchar() != EOF) {
        FILETIME idle, kernel, user;
        MEMORYSTATUSEX memory = { .dwLength = sizeof(memory) };
        if (!GetSystemTimes(&idle, &kernel, &user) || !GlobalMemoryStatusEx(&memory)) return 1;
        uint64_t total = ticks(kernel) + ticks(user);
        double cpu = lastTotal && total > lastTotal
            ? 100.0 * (1.0 - (double)(ticks(idle) - lastIdle) / (total - lastTotal)) : -1;
        lastIdle = ticks(idle);
        lastTotal = total;
        int available = query && PdhCollectQueryData(query) == ERROR_SUCCESS;
        double idlePercent = available ? counter(idleDisk) : -1;
        printf("{\"cpu\":%.3f,\"memory\":%.3f,\"freeGiB\":%.3f,\"diskBusy\":%.3f,"
               "\"readMiBs\":%.4f,\"writeMiBs\":%.4f}\n", cpu,
               100.0 * (1.0 - (double)memory.ullAvailPhys / memory.ullTotalPhys),
               (double)memory.ullAvailPhys / 1073741824, idlePercent < 0 ? -1 : 100 - idlePercent,
               available ? rate(reads) : -1, available ? rate(writes) : -1);
        if (fflush(stdout)) break;
    }
    if (query) PdhCloseQuery(query);
    return 0;
}

