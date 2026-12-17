// DW5XL-DEBUG issue 109: per-thread CPU time (see runtime/thread_times.h).
#include "runtime/thread_times.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <atomic>
#include <mutex>
#include <thread>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <tlhelp32.h>
#elif defined(__linux__)
#include <dirent.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <fstream>
#include <sstream>
#endif

namespace ps2x::threadtimes
{
#if defined(_WIN32)
namespace
{
using GetThreadDescriptionFn = HRESULT(WINAPI *)(HANDLE, PWSTR *);

std::string threadName(HANDLE thread)
{
    static const auto getDescription = reinterpret_cast<GetThreadDescriptionFn>(
        ::GetProcAddress(::GetModuleHandleW(L"Kernel32.dll"), "GetThreadDescription"));
    if (!getDescription) return {};
    PWSTR wide = nullptr;
    std::string name;
    if (SUCCEEDED(getDescription(thread, &wide)) && wide)
    {
        for (const wchar_t *c = wide; *c; ++c) name.push_back(*c < 128 ? static_cast<char>(*c) : '?');
        ::LocalFree(wide);
    }
    return name;
}

uint64_t ns(const FILETIME &t)
{
    return ((static_cast<uint64_t>(t.dwHighDateTime) << 32) | t.dwLowDateTime) * 100u;   // 100 ns units
}
} // namespace

std::vector<Thread> snapshot()
{
    std::vector<Thread> out;
    HANDLE snap = ::CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE) return out;
    const DWORD pid = ::GetCurrentProcessId();
    THREADENTRY32 e{};
    e.dwSize = sizeof(e);
    for (BOOL ok = ::Thread32First(snap, &e); ok; ok = ::Thread32Next(snap, &e))
    {
        if (e.th32OwnerProcessID != pid) continue;
        HANDLE h = ::OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE, e.th32ThreadID);
        if (!h) continue;
        FILETIME created, exited, kernel, user;
        if (::GetThreadTimes(h, &created, &exited, &kernel, &user))
            out.push_back({e.th32ThreadID, threadName(h), ns(kernel) + ns(user)});
        ::CloseHandle(h);
    }
    ::CloseHandle(snap);
    return out;
}
#elif defined(__linux__)
std::vector<Thread> snapshot()
{
    std::vector<Thread> out;
    DIR *dir = ::opendir("/proc/self/task");
    if (!dir) return out;
    static const double nsPerTick = 1e9 / static_cast<double>(::sysconf(_SC_CLK_TCK));
    while (const dirent *d = ::readdir(dir))
    {
        if (d->d_name[0] < '0' || d->d_name[0] > '9') continue;
        const std::string base = std::string("/proc/self/task/") + d->d_name;
        std::ifstream statFile(base + "/stat");
        std::string stat;
        if (!std::getline(statFile, stat)) continue;
        // the name in (...) may hold spaces: fields 14/15 (utime/stime) count from the last ')'
        const size_t close = stat.rfind(')');
        if (close == std::string::npos) continue;
        std::istringstream fields(stat.substr(close + 2));
        std::string skip;
        for (int i = 3; i < 14 && fields >> skip; ++i) {}
        unsigned long long utime = 0, stime = 0;
        if (!(fields >> utime >> stime)) continue;
        std::ifstream commFile(base + "/comm");
        std::string name;
        std::getline(commFile, name);
        out.push_back({std::strtoull(d->d_name, nullptr, 10), name,
                       static_cast<uint64_t>(static_cast<double>(utime + stime) * nsPerTick)});
    }
    ::closedir(dir);
    return out;
}
#else
std::vector<Thread> snapshot() { return {}; }
#endif

std::vector<Busy> busy(const std::vector<Thread> &before, const std::vector<Thread> &after, uint64_t wallNs)
{
    std::unordered_map<uint64_t, uint64_t> start;
    for (const Thread &t : before) start[t.id] = t.cpuNs;
    std::vector<Busy> out;
    if (wallNs == 0) return out;
    for (const Thread &t : after)
    {
        const auto it = start.find(t.id);
        const uint64_t from = it == start.end() ? 0u : it->second;
        const uint64_t used = t.cpuNs > from ? t.cpuNs - from : 0u;
        Busy b;
        b.id = t.id;
        b.name = t.name.empty() ? "tid" + std::to_string(t.id) : t.name;
        b.msPerSecond = static_cast<double>(used) / 1e6 * 1e9 / static_cast<double>(wallNs);
        out.push_back(std::move(b));
    }
    std::stable_sort(out.begin(), out.end(), [](const Busy &a, const Busy &b) { return a.msPerSecond > b.msPerSecond; });
    return out;
}

std::string format(const std::vector<Busy> &list, size_t top)
{
    std::string s;
    double rest = 0, total = 0;
    size_t restCount = 0;
    char buf[160];
    for (size_t i = 0; i < list.size(); ++i)
    {
        total += list[i].msPerSecond;
        if (i < top)
        {
            std::snprintf(buf, sizeof(buf), "%s%s=%.0f", s.empty() ? "" : " ", list[i].name.c_str(), list[i].msPerSecond);
            s += buf;
        }
        else
        {
            rest += list[i].msPerSecond;
            ++restCount;
        }
    }
    std::snprintf(buf, sizeof(buf), " | other %zu threads=%.0f | process=%.0f ms CPU per s", restCount, rest, total);
    return s + buf;
}

namespace
{
uint64_t currentThreadId()
{
#if defined(_WIN32)
    return ::GetCurrentThreadId();
#elif defined(__linux__)
    return static_cast<uint64_t>(::syscall(SYS_gettid));
#else
    return 0;
#endif
}
} // namespace

std::string report()
{
    static std::vector<Thread> last;
    static std::chrono::steady_clock::time_point lastAt{};
    const auto now = std::chrono::steady_clock::now();
    std::vector<Thread> current = snapshot();
    // the thread that prints the stats is the main thread (window, present, input): named "main" here
    static const uint64_t self = currentThreadId();
    for (Thread &t : current)
        if (t.id == self) t.name = "main";
    std::string line;
    if (lastAt != std::chrono::steady_clock::time_point{} && !current.empty())
    {
        const auto wall = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now - lastAt).count());
        line = format(busy(last, current, wall));
    }
    last = std::move(current);
    lastAt = now;
    return line;
}

#if defined(_WIN32) && defined(_M_X64)
namespace
{
// (plain C, structured exception handling: a stopped thread's stack may be mid-change)
int captureStack(HANDLE thread, uint64_t *out, int max)
{
    int n = 0;
    if (::SuspendThread(thread) == DWORD(-1)) return 0;
    CONTEXT ctx;
    ctx.ContextFlags = CONTEXT_CONTROL | CONTEXT_INTEGER;
    if (::GetThreadContext(thread, &ctx))
    {
        __try
        {
            while (n < max && ctx.Rip)
            {
                out[n++] = ctx.Rip;
                DWORD64 imageBase = 0;
                PRUNTIME_FUNCTION fn = ::RtlLookupFunctionEntry(ctx.Rip, &imageBase, nullptr);
                if (!fn)
                {
                    if (n > 1) break;   // only the innermost frame may be a leaf without unwind data
                    ctx.Rip = *reinterpret_cast<const DWORD64 *>(ctx.Rsp);
                    ctx.Rsp += 8;
                    continue;
                }
                void *handlerData = nullptr;
                DWORD64 establisher = 0;
                ::RtlVirtualUnwind(UNW_FLAG_NHANDLER, imageBase, ctx.Rip, fn, &ctx, &handlerData, &establisher, nullptr);
            }
        }
        __except (EXCEPTION_EXECUTE_HANDLER)
        {
        }
    }
    ::ResumeThread(thread);
    return n;
}

struct Sampler
{
    std::FILE *file = nullptr;
    std::vector<std::string> names;
    std::vector<HANDLE> handles;
    std::mutex mutex;
    std::vector<uint64_t> pending;   // per sample: thread index | frames << 8, then the frames
    std::thread thread;
    uint64_t marks = 0;
};
Sampler *g_sampler = nullptr;

void samplerLoop(Sampler *s)
{
    uint64_t frames[32];
    for (;;)
    {
        ::Sleep(1);
        for (size_t i = 0; i < s->handles.size(); ++i)
        {
            HANDLE h = s->handles[i];
            if (!h) continue;
            const int n = captureStack(h, frames, 32);
            if (n <= 0) continue;
            std::lock_guard<std::mutex> lock(s->mutex);
            s->pending.push_back(uint64_t(i) | (uint64_t(n) << 8));
            s->pending.insert(s->pending.end(), frames, frames + n);
        }
    }
}
} // namespace

void sampleMark(uint64_t tick)
{
    static const char *path = std::getenv("PS2X_STACK_SAMPLES");
    if (!path || !*path) return;
    if (!g_sampler)
    {
        std::FILE *f = std::fopen(path, "w");
        if (!f) { path = nullptr; return; }
        g_sampler = new Sampler;
        g_sampler->file = f;
        const char *list = std::getenv("PS2X_STACK_SAMPLE_THREADS");
        std::string names = list && *list ? list : "gs-worker,ps2-device";
        for (size_t at = 0; at <= names.size();)
        {
            const size_t comma = std::min(names.find(',', at), names.size());
            if (comma > at) g_sampler->names.push_back(names.substr(at, comma - at));
            at = comma + 1;
        }
        g_sampler->handles.assign(g_sampler->names.size(), nullptr);
        for (size_t i = 0; i < g_sampler->names.size(); ++i) std::fprintf(f, "N %zu %s\n", i, g_sampler->names[i].c_str());
        g_sampler->thread = std::thread(samplerLoop, g_sampler);
        g_sampler->thread.detach();
    }
    Sampler &s = *g_sampler;
    // threads that were not there yet (the sampler reads the handles while we set one: a pointer-sized write)
    bool missing = false;
    for (HANDLE h : s.handles) missing = missing || !h;
    if (missing)
        for (const Thread &t : snapshot())
            for (size_t i = 0; i < s.names.size(); ++i)
                if (!s.handles[i] && t.name == s.names[i])
                    s.handles[i] = ::OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, FALSE, DWORD(t.id));
    if (s.marks++ % 20 == 0)
    {
        HANDLE snap = ::CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, 0);
        if (snap != INVALID_HANDLE_VALUE)
        {
            MODULEENTRY32W m{};
            m.dwSize = sizeof(m);
            for (BOOL ok = ::Module32FirstW(snap, &m); ok; ok = ::Module32NextW(snap, &m))
                std::fprintf(s.file, "M %llx %lx %ls\n", (unsigned long long)reinterpret_cast<uintptr_t>(m.modBaseAddr), (unsigned long)m.modBaseSize, m.szModule);
            ::CloseHandle(snap);
        }
    }
    std::vector<uint64_t> taken;
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        taken.swap(s.pending);
    }
    for (size_t at = 0; at < taken.size();)
    {
        const size_t n = size_t(taken[at] >> 8);
        std::fprintf(s.file, "S %u", unsigned(taken[at] & 0xFFu));
        for (size_t k = 0; k < n; ++k) std::fprintf(s.file, " %llx", (unsigned long long)taken[at + 1 + k]);
        std::fputc('\n', s.file);
        at += 1 + n;
    }
    std::fprintf(s.file, "T %llu\n", (unsigned long long)tick);
    std::fflush(s.file);
}
#else
void sampleMark(uint64_t) {}
#endif
} // namespace ps2x::threadtimes
