// Unit test for lifted VU1 microprograms in DW5XL battle.
#include "runtime/native/native_scene.h"
#include "../src/dw5xl_native_decoders.h"
#include "../src/dw5xl_stage_objects.h"
#include "runtime/native/native_stage_objects.h"
#include "runtime/native/native_far_ground.h"
#include "runtime/ps2_vu1.h"
#include "runtime/ps2_vu1_lift.h"
#include "ps2_runtime.h"
#include "runtime/ps2_device_queue.h"
#include "setup/vu1lift/vu1_translator.h"
#include <algorithm>
#include <map>
#include <condition_variable>
#include <mutex>
#include <string>

#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <set>
#include <tuple>
#if defined(_WIN32)
#include <stdlib.h>
static int setenv(const char *name, const char *value, int) { return _putenv_s(name, value); }
#endif

extern const uint32_t g_ps2RecompiledFunctionTableBase = 0x1000;
extern const uint32_t g_ps2RecompiledFunctionTableEnd = 0x1004;
extern const uint32_t g_ps2RecompiledFunctionTableSlotCount = 1;
PS2Runtime::RecompiledFunction g_ps2RecompiledFunctionTable[] = {nullptr};

namespace {

void require(bool condition, const char *msg)
{
    if (!condition)
    {
        std::cerr << "FAIL: " << msg << std::endl;
        throw std::runtime_error(msg);
    }
}

std::vector<uint8_t> loadFile(const std::string &path)
{
    std::ifstream file(path, std::ios::binary);
    if (!file)
    {
        std::ifstream f2(std::string("../") + path, std::ios::binary);
        if (f2)
            return std::vector<uint8_t>((std::istreambuf_iterator<char>(f2)),
                                        std::istreambuf_iterator<char>());
        std::ifstream f3(std::string("../../") + path, std::ios::binary);
        if (f3)
            return std::vector<uint8_t>((std::istreambuf_iterator<char>(f3)),
                                        std::istreambuf_iterator<char>());
        throw std::runtime_error("Could not open file: " + path);
    }
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(file)),
                                std::istreambuf_iterator<char>());
}

void testRegistrations()
{
    std::cout << "[TEST] Checking vl::find registrations..." << std::endl;
    auto f1 = vl::find(0x1ad6eefff0c2e7e5ull, 0x0800);
    require(f1 != nullptr, "lift_1ad6_0800 registered");

    auto f2 = vl::find(0xda28291ffe0b3334ull, 0x0010);
    require(f2 != nullptr, "lift_da28_0010 registered");

    auto f3 = vl::find(0x1b91674603e323f2ull, 0x0800);
    require(f3 != nullptr, "lift_1b91_0800 registered");

    auto f4 = vl::find(0x1ad6eefff0c2e7e5ull, 0x1000);
    require(f4 != nullptr, "lift_1ad6_1000 registered");

    auto f_none = vl::find(0xdeadbeefull, 0x0000);
    require(f_none == nullptr, "unregistered hash returns nullptr");

    std::cout << "       All 4 registrations verified successfully!" << std::endl;
}

// Compare two VU states and 16 KB data memories
void verifyEquivalence(const char *name, const VU1State &sInterp, const uint8_t *memInterp,
                       const VU1State &sLift, const uint8_t *memLift,
                       uint32_t expectedFinalPc)
{
    std::cout << "[TEST] Verifying state equivalence for " << name << "..." << std::endl;
    std::cout << "       Interp Q=" << sInterp.q << " Lift Q=" << sLift.q << std::endl;

    // Check PC
    if (sLift.pc != expectedFinalPc)
    {
        std::cerr << "PC mismatch: lift=0x" << std::hex << sLift.pc
                  << " expected=0x" << expectedFinalPc << std::dec << std::endl;
        require(false, "PC mismatch");
    }

    // Check VI registers
    for (int i = 0; i < 16; ++i)
    {
        int16_t viI = static_cast<int16_t>(sInterp.vi[i] & 0xFFFF);
        int16_t viL = static_cast<int16_t>(sLift.vi[i] & 0xFFFF);
        if (viI != viL)
        {
            std::cerr << "VI[" << i << "] mismatch: interp=" << viI << " lift=" << viL << std::endl;
            require(false, "VI register mismatch");
        }
    }

    // Check VF registers
    for (int i = 0; i < 32; ++i)
    {
        for (int c = 0; c < 4; ++c)
        {
            uint32_t bI, bL;
            std::memcpy(&bI, &sInterp.vf[i][c], 4);
            std::memcpy(&bL, &sLift.vf[i][c], 4);
            if (bI != bL)
            {
                std::cerr << "VF[" << i << "][" << "xyzw"[c] << "] mismatch: interp="
                          << sInterp.vf[i][c] << " (0x" << std::hex << bI
                          << ") lift=" << sLift.vf[i][c] << " (0x" << bL << ")"
                          << std::dec << std::endl;
                require(false, "VF register mismatch");
            }
        }
    }

    // Check ACC
    for (int c = 0; c < 4; ++c)
    {
        uint32_t bI, bL;
        std::memcpy(&bI, &sInterp.acc[c], 4);
        std::memcpy(&bL, &sLift.acc[c], 4);
        if (bI != bL)
        {
            std::cerr << "ACC[" << "xyzw"[c] << "] mismatch: interp="
                      << sInterp.acc[c] << " (0x" << std::hex << bI
                      << ") lift=" << sLift.acc[c] << " (0x" << bL << ")"
                      << std::dec << std::endl;
            require(false, "ACC mismatch");
        }
    }

    // Check Q
    {
        uint32_t bI, bL;
        std::memcpy(&bI, &sInterp.q, 4);
        std::memcpy(&bL, &sLift.q, 4);
        if (bI != bL)
        {
            std::cerr << "Q mismatch: interp=" << sInterp.q << " (0x" << std::hex << bI
                      << ") lift=" << sLift.q << " (0x" << bL << ")" << std::dec << std::endl;
            require(false, "Q mismatch");
        }
    }

    // Check CLIP
    if ((sInterp.clip & 0xFFFFFFu) != (sLift.clip & 0xFFFFFFu))
    {
        std::cerr << "CLIP mismatch: interp=0x" << std::hex << (sInterp.clip & 0xFFFFFFu)
                  << " lift=0x" << (sLift.clip & 0xFFFFFFu) << std::dec << std::endl;
        require(false, "CLIP mismatch");
    }

    // Check data memory (16 KB)
    for (size_t i = 0; i < 16384; i += 4)
    {
        uint32_t wI, wL;
        std::memcpy(&wI, memInterp + i, 4);
        std::memcpy(&wL, memLift + i, 4);
        if (wI != wL)
        {
            std::cerr << "Memory mismatch at offset 0x" << std::hex << i
                      << ": interp=0x" << wI << " lift=0x" << wL << std::dec << std::endl;
            require(false, "Data memory mismatch");
        }
    }

    std::cout << "       State and memory identical bit-for-bit!" << std::endl;
}

// The VU1 code images the translated programs come from, rebuilt from the player's own executable exactly as the
// translator reads them (issue 036; path from DW5XL_TEST_ELF, set by CTest). Offsets and checksums only: no game data
// is stored with the test.
const std::vector<uint8_t> &discImage(const std::string &key)
{
    static const std::map<std::string, std::vector<uint8_t>> images = []
    {
        const char *elf = std::getenv("DW5XL_TEST_ELF");
        require(elf && *elf, "DW5XL_TEST_ELF must name the player's SLES_538.60 (set by CTest)");
        std::map<std::string, std::vector<uint8_t>> loaded;
        std::string error;
        require(dw5xl::vu1lift::loadVu1Images(elf, loaded, error), (std::string("VU1 images from ") + elf + ": " + error).c_str());
        return loaded;
    }();
    const auto it = images.find(key);
    require(it != images.end() && it->second.size() == 16384, ("no 16 KB VU1 image for " + key).c_str());
    return it->second;
}

// Equivalence test for a segment
void testSegment(const std::string &key, uint64_t hash, uint32_t entryPc, uint32_t expectedFinalPc)
{
    const auto &code = discImage(key);

    auto fn = vl::find(hash, entryPc);
    require(fn != nullptr, "Segment must be registered");

    PS2Runtime rtInterp;
    require(rtInterp.memory().initialize(), "rtInterp.memory().initialize()");

    std::memcpy(rtInterp.memory().getVU1Code(), code.data(), 16384);

    // Setup initial data memory with reproducible test patterns
    uint8_t *dataInterp = rtInterp.memory().getVU1Data();
    alignas(16) uint8_t dataLift[16384];
    for (size_t i = 0; i < 16384; ++i)
        dataInterp[i] = static_cast<uint8_t>((i * 101 + 37) & 0xFF);

    // Provide valid packet header at offset 0 (top=0)
    // vi4 = loop count = 1
    // submesh vertex count = 4
    uint32_t *dw = reinterpret_cast<uint32_t *>(dataInterp);
    dw[0] = 1; // vi4: 1 outer loop
    dw[4] = 4; // vi6: 4 vertices in submesh

    // Set vertex positions, normals, colors, UVs
    for (int v = 0; v < 4; ++v)
    {
        float *pos = reinterpret_cast<float *>(dataInterp + (2 + v) * 16);
        pos[0] = 10.0f + v; pos[1] = 20.0f + v; pos[2] = 30.0f + v; pos[3] = 1.0f;

        float *nrm = reinterpret_cast<float *>(dataInterp + (6 + v) * 16);
        nrm[0] = 0.5f; nrm[1] = 0.5f; nrm[2] = 0.7f; nrm[3] = 0.0f;

        float *col = reinterpret_cast<float *>(dataInterp + (10 + v) * 16);
        col[0] = 128.0f; col[1] = 64.0f; col[2] = 255.0f; col[3] = 128.0f;

        float *uv = reinterpret_cast<float *>(dataInterp + (14 + v) * 16);
        uv[0] = 0.25f * v; uv[1] = 0.5f * v; uv[2] = 0.0f; uv[3] = 1.0f;
    }

    if (hash == 0xda28291ffe0b3334ull)
    {
        dw[12] = 1; // vi2 at 3(vi5): vertex count = 1
        dw[19] = 1; // vi3 at 0(vi7): bone count = 1 -> 1-bone unskinned path
        // Bones at quadwords 16..20
        for (int i = 0; i < 4; ++i)
        {
            float *bmat = reinterpret_cast<float *>(dataInterp + (16 + i) * 16);
            bmat[0] = (i == 0) ? 1.0f : 0.0f;
            bmat[1] = (i == 1) ? 1.0f : 0.0f;
            bmat[2] = (i == 2) ? 1.0f : 0.0f;
            bmat[3] = (i == 3) ? 1.0f : 0.0f;
        }
    }

    std::memcpy(dataLift, dataInterp, 16384);

    // Setup initial VU1State on both
    auto &sInterp = rtInterp.vu1().state();
    for (int i = 1; i < 32; ++i)
    {
        sInterp.vf[i][0] = 1.0f + i * 0.1f;
        sInterp.vf[i][1] = 2.0f + i * 0.1f;
        sInterp.vf[i][2] = 3.0f + i * 0.1f;
        sInterp.vf[i][3] = 4.0f + i * 0.1f;
    }
    sInterp.vf[0][0] = 0.0f; sInterp.vf[0][1] = 0.0f; sInterp.vf[0][2] = 0.0f; sInterp.vf[0][3] = 1.0f;
    sInterp.acc[0] = 0.0f; sInterp.acc[1] = 0.0f; sInterp.acc[2] = 0.0f; sInterp.acc[3] = 0.0f;
    sInterp.q = 1.0f;
    sInterp.i = 255.0f;
    sInterp.clip = 0;
    sInterp.mac = 0;
    sInterp.status = 0;

    if (hash == 0xda28291ffe0b3334ull)
    {
        sInterp.vi[8] = 0x7fff;
        sInterp.vi[10] = 0;
        sInterp.vi[14] = 0x1111;
        sInterp.vi[15] = 0x7fff;
    }

    VU1State sLift = sInterp;

    // Lifted code runs on the interpreter's scheduler: execute the same
    // program twice through the real dispatch, interpreted and lifted.
    PS2Runtime rtLift;
    require(rtLift.memory().initialize(), "rtLift.memory().initialize()");
    std::memcpy(rtLift.memory().getVU1Code(), code.data(), 16384);
    std::memcpy(rtLift.memory().getVU1Data(), dataLift, 16384);
    rtLift.vu1().state() = sLift;

    // Run interpreter
    vl::setEnabledOverride(0);
    rtInterp.vu1().execute(rtInterp.memory().getVU1Code(), 16384,
                           rtInterp.memory().getVU1Data(), 16384,
                           rtInterp.gs(), &rtInterp.memory(),
                           entryPc, 0, 0, 100000);

    std::cout << "[DEBUG] Interp PC=0x" << std::hex << sInterp.pc
              << " cycles=" << std::dec << sInterp.cycles
              << " VI[1]=" << sInterp.vi[1] << std::endl;

    // Run lifted (the registered segment is dispatched by runLifted)
    vl::setEnabledOverride(1);
    rtLift.vu1().execute(rtLift.memory().getVU1Code(), 16384,
                         rtLift.memory().getVU1Data(), 16384,
                         rtLift.gs(), &rtLift.memory(),
                         entryPc, 0, 0, 100000);
    vl::setEnabledOverride(-1);
    // A lookup miss would run the interpreter twice and compare it with itself (issue 036).
    require(rtLift.vu1().lastRunLifted(), "the translated program must have run (lookup on the rebuilt image)");
    const VU1State &sLiftOut = rtLift.vu1().state();

    std::cout << "[DEBUG] Lifted PC=0x" << std::hex << sLiftOut.pc
              << " cycles=" << std::dec << sLiftOut.cycles
              << " VI[1]=" << sLiftOut.vi[1] << std::endl;
    require(sLiftOut.cycles == sInterp.cycles, "lifted run must take the interpreter's cycle count");

    verifyEquivalence(key.c_str(), sInterp, dataInterp, sLiftOut, rtLift.memory().getVU1Data(), expectedFinalPc);
}

// Synthetic SDK-independent microcode: XGKICK A, NOP runway, SQ sentinel,
// XGKICK B, E-bit + delay. No game data and no graphics backend is initialised.
class CancelGate {
public:
    void arrive() { std::unique_lock lock(mutex); entered=true; cv.notify_all(); cv.wait(lock,[&]{return released;}); }
    void wait() { std::unique_lock lock(mutex); cv.wait(lock,[&]{return entered;}); }
    void release() { std::lock_guard lock(mutex); released=true; cv.notify_all(); }
private:
    std::mutex mutex; std::condition_variable cv; bool entered=false,released=false;
};

std::vector<uint32_t> syntheticCancelCode()
{
    constexpr uint32_t lowerNop=0x8000033cu, upperNop=0x000002ffu;
    std::vector<uint32_t> code(4096);
    for(size_t i=0;i<code.size();i+=2) { code[i]=lowerNop; code[i+1]=upperNop; }
    code[0]=0x800006fcu | (1u<<11); // XGKICK vi1
    code[64]=(1u<<25)|(15u<<21)|(1u<<11)|64u; // SQ.xyzw vf1,64(vi0)
    code[66]=0x800006fcu | (2u<<11); // XGKICK vi2
    code[69]=upperNop|(1u<<30); // E bit at PC272
    return code;
}

unsigned syntheticLiftCalls=0; // worker-owned; observed only after explicit drain

void syntheticCancelLift(vl::Run &c)
{
    ++syntheticLiftCalls;
    vl::checkReset(c);
    // XGKICK vi1 at 0, SQ vf1 at 256, XGKICK vi2 at 264, E bit at 272 + delay slot.
    for (uint32_t pc = 0; pc <= 280; pc += 8)
    {
        vl::LiftAccess::begin(c, pc, c.st.vi);
        if (pc == 0)
            vl::LiftAccess::xgkick(c, static_cast<uint32_t>(c.st.vi[1]) & 0x3FFu);
        else if (pc == 256)
            vl::sq<15, false>(c, c.mem, 64, vl::load(c.st.vf[1]), 0u);
        else if (pc == 264)
            vl::LiftAccess::xgkick(c, static_cast<uint32_t>(c.st.vi[2]) & 0x3FFu);
        vl::LiftAccess::end(c, pc);
    }
    c.st.pc = 288;
}

void testRealVuDmaCancellation(bool lifted)
{
    // runLifted caches its enabled flag. These two modes must run in separate
    // executable invocations before existing equivalence tests initialise it.
    setenv("PS2X_VU1_LIFT",lifted?"1":"0",1);
    const auto code=syntheticCancelCode();
    const vl::Registration registration{vl::hashCode(reinterpret_cast<const uint8_t *>(code.data()),16384),0,syntheticCancelLift};
    const vl::Registrar registrar(&registration,1);
    syntheticLiftCalls=0;
    for(bool hardReset : {false,true}) {
        CancelGate gate;
        PS2Runtime rt;
        require(rt.memory().initialize(),"real cancellation memory init");
        auto &mem=rt.memory(); auto &vu=rt.vu1();
        std::memcpy(mem.getVU1Code(),code.data(),16384);
        std::memset(mem.getVU1Data(),0,16384);
        auto packet=[&](unsigned qword,uint32_t marker) {
            uint64_t words[4]={1ull|(1ull<<15)|(1ull<<60),0xeull,marker,0x4full};
            std::memcpy(mem.getVU1Data()+qword*16,words,sizeof(words));
        };
        packet(0,0x1111); packet(16,0x2222);
        vu.state().vi[1]=0;vu.state().vi[2]=16;
        const float sentinel[4]={11.0f,22.0f,33.0f,44.0f};
        std::memcpy(vu.state().vf[1],sentinel,sizeof(sentinel));
        std::vector<uint32_t> packets;
        GifArbiter arbiter;
        arbiter.setProcessPacketFn([&](const uint8_t *bytes,uint32_t size) {
            require(size==32,"synthetic XGKICK packet length");
            uint32_t marker;std::memcpy(&marker,bytes+16,4);packets.push_back(marker);
            if(packets.size()==1) gate.arrive();
        });
        mem.setGifArbiter(&arbiter);
        mem.setVu1MscalCallback([&](uint32_t pc,uint32_t top,uint32_t itop) {
            vu.execute(mem.getVU1Code(),16384,mem.getVU1Data(),16384,rt.gs(),&mem,pc,top,itop,10000);
        });
        ps2x::device::Config config;config.async=true;
        config.controlWrite=[&](uint32_t address,uint32_t value){mem.writeIORegister(address,value);};
        ps2x::device::attach(mem,std::move(config));
        // Ensure every exception releases the worker before queue destruction.
        struct Cleanup { PS2Memory &mem;CancelGate &gate;~Cleanup(){gate.release();ps2x::device::detach(mem);} } cleanup{mem,gate};
        mem.m_ioRegisters[0x10009000]=0x101;
        ps2x::device::TransferSnapshot transfer;transfer.hadVif1=true;
        const uint32_t vif[4]={0x14000000u,0,0,0};
        transfer.vif1Chunks.emplace_back(reinterpret_cast<const uint8_t *>(vif),reinterpret_cast<const uint8_t *>(vif)+sizeof(vif));
        require(ps2x::device::submitTransfers(mem,std::move(transfer),false),"synthetic VIF transfer submitted");
        gate.wait();
        uint32_t saved=0;
        require(ps2x::device::pauseDmaChannel(mem,0x10009000,saved),"real VU Pause nonblocking");
        require(saved==0x101,"real VU Pause old CHCR");
        if(hardReset) {
            require(ps2x::device::submitControlWrite(mem,0x10003c10,1),"real VIF reset submitted");
            require(ps2x::device::submitVu1Reset(mem,[&]{vu.resetMicroExecution();}),"real hard VU reset submitted");
        }
        gate.release();
        ps2x::device::drainAll(mem,ps2x::device::DrainReason::Explicit);
        require(packets==(hardReset?std::vector<uint32_t>{0x1111}:std::vector<uint32_t>{0x1111,0x2222}),
                "real execution preserves emitted A; hard reset suppresses B; Pause accepts B");
        const uint8_t zeros[16]={};
        require(std::memcmp(mem.getVU1Data()+64*16,hardReset?static_cast<const void *>(zeros):static_cast<const void *>(sentinel),16)==0,
                "real hard reset suppresses later SQ; Pause preserves it");
        require(std::memcmp(vu.state().vf[1],sentinel,16)==0,"micro reset retains VU registers");
        require((syntheticLiftCalls!=0)==lifted,"requested real interpreter/lift execution path was used");
        const auto stats=ps2x::device::stats(mem);
        require(stats.submitted==stats.completed && stats.applied==stats.submitted,"real cancellation retires sequences");
    }
}

// Timing benchmark (not run by CTest): repeatedly executes one captured
// program through the real dispatch, lifted and interpreted.
void benchSegment(const std::string &key, uint32_t entryPc, int iterations, bool liftedOnly)
{
    // a census image file (PS2X_VU1_CENSUS writes <file>.<hash>.bin) or a disc image key
    const std::vector<uint8_t> code = key.find('/') != std::string::npos ? loadFile(key) : discImage(key);
    for (int lifted : {1, 0})
    {
        if (liftedOnly && !lifted)
            break;
        PS2Runtime rt;
        require(rt.memory().initialize(), "bench memory init");
        std::memcpy(rt.memory().getVU1Code(), code.data(), 16384);
        uint8_t *data = rt.memory().getVU1Data();
        for (size_t i = 0; i < 16384; ++i)
            data[i] = static_cast<uint8_t>((i * 101 + 37) & 0xFF);
        uint32_t *dw = reinterpret_cast<uint32_t *>(data);
        dw[0] = 1; dw[4] = 4; dw[12] = 48; dw[19] = 1; // 48 vertices
        const std::vector<uint8_t> image(data, data + 16384);
        auto &vu = rt.vu1();
        const VU1State initial = vu.state();
        vl::setEnabledOverride(lifted);
        uint64_t cycles = 0, last = 0;
        double ns = 0;
        for (int n = -1; n < iterations; ++n)
        {
            std::memcpy(data, image.data(), 16384);
            vu.state() = initial;
            vu.state().vi[8] = 0x7fff; vu.state().vi[14] = 0x1111; vu.state().vi[15] = 0x7fff;
            const auto t0 = std::chrono::steady_clock::now();
            vu.execute(rt.memory().getVU1Code(), 16384, data, 16384, rt.gs(), &rt.memory(), entryPc, 0, 0, 100000);
            if (n >= 0) ns += std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
            // The interpreter's cycle counter keeps running across programs.
            if (n >= 0) cycles += vu.state().cycles - last;
            last = vu.state().cycles;
        }
        vl::setEnabledOverride(-1);
        std::cout << (lifted ? "lifted" : "interp") << ": " << ns / cycles << " ns/cycle over " << cycles << " cycles\n";
    }
}

// Real VU1 runs captured in game (PS2X_VU1_RUN_CAPTURE=<prefix>): replays each one `iterations` times, native
// and interpreted, from the captured start state; reports ns per VU cycle and checks both end identically.
void benchCaptured(const std::string &prefix, int count, int iterations, bool liftedOnly)
{
    double ns[2] = {0, 0};
    uint64_t cycles[2] = {0, 0};
    for (int capture = 0; capture < count; ++capture)
    {
        const std::string stem = prefix + "." + std::to_string(capture);
        const auto code = loadFile(stem + ".code"), image = loadFile(stem + ".data"), stateBytes = loadFile(stem + ".state");
        require(code.size() == 16384 && image.size() == 16384 && stateBytes.size() == sizeof(VU1State), "capture files");
        VU1State initial{};
        std::memcpy(&initial, stateBytes.data(), sizeof(initial));
        std::vector<uint8_t> endData[2];
        VU1State endState[2]{};
        for (int lifted : {1, 0})
        {
            if (liftedOnly && !lifted)
                break;
            PS2Runtime rt;
            require(rt.memory().initialize(), "bench memory init");
            std::memcpy(rt.memory().getVU1Code(), code.data(), 16384);
            uint8_t *data = rt.memory().getVU1Data();
            auto &vu = rt.vu1();
            vl::setEnabledOverride(lifted);
            uint64_t last = 0;
            for (int n = -1; n < iterations; ++n)
            {
                std::memcpy(data, image.data(), 16384);
                vu.state() = initial;
                const auto t0 = std::chrono::steady_clock::now();
                vu.execute(rt.memory().getVU1Code(), 16384, data, 16384, rt.gs(), &rt.memory(), initial.pc, initial.top, initial.itop, 100000);
                if (n >= 0)
                {
                    ns[lifted] += std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
                    cycles[lifted] += vu.state().cycles - last;
                }
                last = vu.state().cycles;
            }
            vl::setEnabledOverride(-1);
            endState[lifted] = vu.state();
            endData[lifted].assign(data, data + 16384);
        }
        if (!liftedOnly)
        {
            const VU1State &a = endState[1], &b = endState[0];
            require(std::memcmp(a.vf, b.vf, sizeof(a.vf)) == 0 && std::memcmp(a.vi, b.vi, sizeof(a.vi)) == 0 &&
                    a.mac == b.mac && a.status == b.status && a.clip == b.clip && a.pc == b.pc && endData[0] == endData[1],
                    "captured run: native and interpreted results differ");
        }
    }
    std::cout << "captured lifted: " << ns[1] / cycles[1] << " ns/cycle over " << cycles[1] << " cycles\n";
    if (!liftedOnly)
        std::cout << "captured interp: " << ns[0] / cycles[0] << " ns/cycle over " << cycles[0] << " cycles\n";
}

// Issue 100: the captured runs through the exact and the fast native code: registers, ACC, Q, I, clip flags, VU
// memory and every XGKICK packet must be identical (the fast code drops MAC/status flags nothing in the program
// reads; differences there are counted, not failed). Then each mode is timed.
void benchFast(const std::string &prefix, int count, int iterations)
{
    double ns[2] = {0, 0};
    uint64_t cycles[2] = {0, 0};
    int flagDiffs = 0, cycleDiffs = 0;
    for (int capture = 0; capture < count; ++capture)
    {
        const std::string stem = prefix + "." + std::to_string(capture);
        const auto code = loadFile(stem + ".code"), image = loadFile(stem + ".data"), stateBytes = loadFile(stem + ".state");
        require(code.size() == 16384 && image.size() == 16384 && stateBytes.size() == sizeof(VU1State), "capture files");
        VU1State initial{};
        std::memcpy(&initial, stateBytes.data(), sizeof(initial));
        std::vector<uint8_t> endData[2], gif[2];
        VU1State endState[2]{};
        for (int fast : {0, 1})
        {
            PS2Runtime rt;
            require(rt.memory().initialize(), "bench memory init");
            std::memcpy(rt.memory().getVU1Code(), code.data(), 16384);
            uint8_t *data = rt.memory().getVU1Data();
            auto &vu = rt.vu1();
            vl::setEnabledOverride(1);
            vl::setFastOverride(fast);
            uint64_t last = 0;
            for (int n = -1; n < iterations; ++n)
            {
                std::memcpy(data, image.data(), 16384);
                vu.state() = initial;
                if (n < 0)
                    vl::LiftAccess::captureGifForTest(vu, &gif[fast]);
                const auto t0 = std::chrono::steady_clock::now();
                vu.execute(rt.memory().getVU1Code(), 16384, data, 16384, rt.gs(), &rt.memory(), initial.pc, initial.top,
                           initial.itop, 100000);
                if (n < 0)
                {
                    vl::LiftAccess::captureGifForTest(vu, nullptr);
                    endState[fast] = vu.state();
                    endData[fast].assign(data, data + 16384);
                }
                else
                {
                    ns[fast] += std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
                    cycles[fast] += vu.state().cycles - last;
                }
                last = vu.state().cycles;
            }
            vl::setFastOverride(-1);
            vl::setEnabledOverride(-1);
        }
        // Issue 101: PS2X_BENCH_GIF_DUMP=<prefix> keeps each run's XGKICK packets (<prefix>.N.gif, game data) for
        // tools/debug/vu1_da28_check.py.
        if (const char *gifPrefix = std::getenv("PS2X_BENCH_GIF_DUMP"))
            if (FILE *g = std::fopen((std::string(gifPrefix) + "." + std::to_string(capture) + ".gif").c_str(), "wb"))
            {
                std::fwrite(gif[0].data(), 1, gif[0].size(), g);
                std::fclose(g);
            }
        const VU1State &e = endState[0], &f = endState[1];
        const bool same = std::memcmp(e.vf, f.vf, sizeof(e.vf)) == 0 && std::memcmp(e.vi, f.vi, sizeof(e.vi)) == 0 &&
                          std::memcmp(e.acc, f.acc, sizeof(e.acc)) == 0 && e.q == f.q && e.i == f.i &&
                          e.clip == f.clip && e.pc == f.pc && endData[0] == endData[1] && gif[0] == gif[1];
        if (!same)
        {
            std::cout << "capture " << capture << ": fast and exact differ (gif " << gif[0].size() << "/"
                      << gif[1].size() << " bytes, data " << (endData[0] == endData[1] ? "same" : "differs") << ")\n";
            for (int r = 0; r < 32; ++r)
                if (std::memcmp(e.vf[r], f.vf[r], 16) != 0)
                    std::cout << "  vf" << r << ": " << e.vf[r][0] << "," << e.vf[r][1] << "," << e.vf[r][2] << ","
                              << e.vf[r][3] << " vs " << f.vf[r][0] << "," << f.vf[r][1] << "," << f.vf[r][2] << ","
                              << f.vf[r][3] << "\n";
            require(false, "fast mode changed a captured run");
        }
        flagDiffs += (e.mac != f.mac || e.status != f.status) ? 1 : 0;
        cycleDiffs += e.cycles != f.cycles ? 1 : 0;
    }
    std::cout << "exact: " << ns[0] / cycles[0] << " ns/cycle, fast: " << ns[1] / cycles[1] << " ns/cycle over "
              << cycles[1] << " cycles; " << count << " runs identical (MAC/status differ in " << flagDiffs
              << ", cycle counts in " << cycleDiffs << ")\n";
}

// Issue 101: the native character decode (runtime/native/native_scene.h) against what the program draws: every
// captured run of the character program is decoded, each vertex projected with the decoded camera, and compared
// with the XYZ the program sent to the GS (12.4 fixed point; off-screen values wrap at 4096 pixels).
void nativeCheck(const std::string &prefix, int count)
{
    int runs = 0, vertices = 0, within = 0, colorRuns = 0, colorWithin = 0, colorWorst = 0, colorShown = 0;
    double worst = 0;
    for (int capture = 0; capture < count; ++capture)
    {
        const std::string stem = prefix + "." + std::to_string(capture);
        const auto code = loadFile(stem + ".code"), image = loadFile(stem + ".data"), stateBytes = loadFile(stem + ".state");
        require(code.size() == 16384 && image.size() == 16384 && stateBytes.size() == sizeof(VU1State), "capture files");
        VU1State initial{};
        std::memcpy(&initial, stateBytes.data(), sizeof(initial));
        if (!ps2x::native::isCharacterProgram(code.data(), initial.pc, uint64_t(capture) + 1u))
            continue;
        ps2x::native::Batch batch;
        require(ps2x::native::decodeCharacterBatch(image.data(), initial, batch), "character run decodes");
        PS2Runtime rt;
        require(rt.memory().initialize(), "memory init");
        std::memcpy(rt.memory().getVU1Code(), code.data(), 16384);
        uint8_t *data = rt.memory().getVU1Data();
        std::memcpy(data, image.data(), 16384);
        std::vector<uint8_t> gif;
        auto &vu = rt.vu1();
        vu.state() = initial;
        vl::LiftAccess::captureGifForTest(vu, &gif);
        vu.execute(rt.memory().getVU1Code(), 16384, data, 16384, rt.gs(), &rt.memory(), initial.pc, initial.top, initial.itop, 100000);
        vl::LiftAccess::captureGifForTest(vu, nullptr);
        // XYZF2 of each vertex: after the 4-word header packet, per vertex ST, RGBAQ, XYZF2 (PACKED).
        std::vector<std::pair<int, int>> sent;
        std::vector<std::array<uint32_t, 4>> colors;
        size_t off = 0;
        while (off + 4 <= gif.size())
        {
            uint32_t size = 0;
            std::memcpy(&size, gif.data() + off, 4);
            off += 4;
            const uint8_t *pk = gif.data() + off;
            size_t p = 0;
            while (p + 16 <= size)
            {
                uint64_t lo = 0, hi = 0;
                std::memcpy(&lo, pk + p, 8);
                std::memcpy(&hi, pk + p + 8, 8);
                p += 16;
                const uint32_t nloop = uint32_t(lo & 0x7FFF), nreg = uint32_t((lo >> 60) & 15) ? uint32_t((lo >> 60) & 15) : 16u;
                for (uint32_t l = 0; l < nloop; ++l)
                    for (uint32_t r = 0; r < nreg; ++r, p += 16)
                        if (((hi >> (4 * r)) & 15) == 1)
                        {
                            uint32_t rgba[4];
                            std::memcpy(rgba, pk + p, 16);
                            colors.push_back({rgba[0], rgba[1], rgba[2], rgba[3]});
                        }
                        else if (((hi >> (4 * r)) & 15) == 4)
                        {
                            uint32_t xy[2];
                            std::memcpy(&xy[0], pk + p, 4);
                            std::memcpy(&xy[1], pk + p + 4, 4);
                            sent.emplace_back(int(xy[0] & 0xFFFF), int(xy[1] & 0xFFFF));
                        }
                if ((lo >> 15) & 1)
                    break;
            }
            off += size;
        }
        require(sent.size() == batch.vertices.size(), "one sent vertex per decoded vertex");
        ++runs;
        for (size_t i = 0; i < sent.size(); ++i)
        {
            const auto &v = batch.vertices[i];
            const ps2x::native::Camera &c = batch.camera;
            const double x = (c.fx * v.pos[0] / v.pos[2] + c.cx) * 16.0, y = (c.fy * v.pos[1] / v.pos[2] + c.cy) * 16.0;
            auto wrap = [](double e) { return std::fabs(std::fmod(e + 32768.0 + 655360.0, 65536.0) - 32768.0); };
            const double err = std::max(wrap(x - sent[i].first), wrap(y - sent[i].second)) / 16.0;
            ++vertices;
            within += err <= 1.0;
            worst = std::max(worst, err);
            // Issue 101 phase 2: the program's vertex colour = min(vf12 * max(N.L, 0) + vf15, vf29)
            if (colors.size() == sent.size())
            {
                const float nl = std::max(0.0f, v.normal[0] * batch.light[0] + v.normal[1] * batch.light[1] + v.normal[2] * batch.light[2]);
                int d = 0;
                for (int k = 0; k < 3; ++k)
                {
                    const float pred = std::min(batch.lightColor[k] * nl + batch.ambient[k], batch.maxColor[k]);
                    d = std::max(d, std::abs(int(std::lround(pred)) - int(colors[i][size_t(k)])));
                }
                colorRuns += i == 0;
                colorWithin += d <= 2;
                colorWorst = std::max(colorWorst, d);
                if (d > 8 && colorShown < 5)
                {
                    ++colorShown;
                    std::cout << "colour run " << capture << " vertex " << i << ": sent " << colors[i][0] << "," << colors[i][1] << ","
                              << colors[i][2] << "," << colors[i][3] << " N.L " << nl << " light " << batch.lightColor[0] << " amb "
                              << batch.ambient[0] << " max " << batch.maxColor[0] << "\n";
                }
            }
        }
    }
    std::cout << "native character decode: " << runs << " runs, " << within << "/" << vertices
              << " vertices within 1 px of the program's output, worst " << worst << " px\n";
    std::cout << "vertex colours from the decoded lighting: " << colorWithin << "/" << vertices << " within 2 (worst " << colorWorst
              << ", " << colorRuns << " runs)\n";
    require(runs > 0 && within == vertices, "native decode matches the program");
}

// DW5XL-DEBUG issue 136: the world runs of an F11 bundle decoded as the game does, their model keys looked up in a key
// list (`dw5xl_stage_objects_test keys <game> <entry> x`: model level key ...): matched or not, per kind and program
void objectKeys(const std::string &path, int count, const std::string &keyFile)
{
    std::map<uint64_t, std::string> ours;
    {
        std::ifstream k(keyFile);
        std::string line;
        while (std::getline(k, line))
        {
            std::istringstream ls(line);
            std::string m, l, key;
            ls >> m >> l >> key;
            ours[std::stoull(key, nullptr, 16)] = m + "/" + l;
        }
    }
    std::ifstream f(path, std::ios::binary);
    require(f.good(), "bundle");
    std::vector<uint8_t> code;
    std::map<std::string, int> stat;
    int shown = 0;
    for (int capture = 0; capture < count; ++capture)
    {
        char head[32];
        if (!f.read(head, sizeof(head)) || std::memcmp(head, "VUR1", 4) != 0) break;
        uint32_t sizes[3];
        std::memcpy(sizes, head + 20, 12);
        if (head[17]) { code.resize(sizes[0]); f.read(reinterpret_cast<char *>(code.data()), sizes[0]); }
        std::vector<uint8_t> image(sizes[1]), stateBytes(sizes[2]);
        f.read(reinterpret_cast<char *>(image.data()), sizes[1]);
        if (!f.read(reinterpret_cast<char *>(stateBytes.data()), sizes[2])) break;
        VU1State st{};
        std::memcpy(&st, stateBytes.data(), sizeof(st));
        ps2x::native::Kind kind{};
        static std::vector<uint8_t> known2400;
        if (code.size() != 16384) continue;
        if (!ps2x::native::isWorldProgram(code.data(), st.pc, uint64_t(capture) + 1u, kind))
        {
            if (st.pc == 0x2400u)
            {
                ++stat["2400 not recognised"];
                std::printf("0x2400 not recognised: run %d field %llu\n", capture, (unsigned long long)[&] { uint64_t fl; std::memcpy(&fl, head + 8, 8); return fl; }());
                if (!known2400.empty() && shown < 16)
                {
                    ++shown;
                    int first = -1, last = -1, n = 0;
                    for (int o = 0x2400; o < 0x2800; ++o)
                        if (code[size_t(o)] != known2400[size_t(o)]) { if (first < 0) first = o; last = o; ++n; }
                    std::printf("0x2400 run %d not recognised: %d bytes differ from the recognised program in 0x2400-0x2800, first 0x%x last 0x%x\n",
                                capture, n, first, last);
                }
            }
            continue;
        }
        if (st.pc == 0x2400u && known2400.empty()) known2400 = code;
        if (st.pc == 0x2400u) std::printf("0x2400 recognised: run %d field %llu\n", capture, (unsigned long long)[&] { uint64_t fl; std::memcpy(&fl, head + 8, 8); return fl; }());
        if (kind == ps2x::native::Kind::Terrain) continue;
        ps2x::native::Batch b;
        char pc[16];
        std::snprintf(pc, sizeof(pc), "%04x", unsigned(st.pc));
        const std::string name = std::string(kind == ps2x::native::Kind::Building ? "building " : "prop ") + pc;
        if (!ps2x::native::decodeWorldBatch(image.data(), st, kind, b)) { ++stat[name + " undecoded"]; continue; }
        const auto it = ours.find(b.modelKey);
        ++stat[name + (it != ours.end() ? " matched" : " none")];
        if (it == ours.end() && shown < 12)
        {
            ++shown;
            const uint32_t top = st.top & 0x3FFu;
            uint32_t w[8];
            std::memcpy(w, image.data() + size_t(top) * 16u, 16);
            std::memcpy(w + 4, image.data() + size_t((top + 1u) & 0x3FFu) * 16u, 16);
            std::printf("unmatched %s run %d key %016llx vertices %zu top %u: %08x %08x | n %08x; first pos %.3f %.3f %.3f\n", name.c_str(),
                        capture, (unsigned long long)b.modelKey, b.vertices.size(), top, w[0], w[1], w[4],
                        b.vertices.empty() ? 0.f : b.vertices[0].pos[0], b.vertices.empty() ? 0.f : b.vertices[0].pos[1],
                        b.vertices.empty() ? 0.f : b.vertices[0].pos[2]);
        }
    }
    for (const auto &[k, v] : stat) std::printf("%s: %d\n", k.c_str(), v);
}

// DW5XL-DEBUG issue 136 (depth check): every near-layer prop/building run of an F11 bundle against our stage copy. The
// run's own model-to-view (decoded) is compared with ours for the same model: the frame's ground patch's stage-to-view
// (layout 1/2, the latest before the run) times each placement of a model with the run's key; the best placement's
// matrix difference (rotation entries relative to the scale, translation relative to its length) and the view depth
// of the run's first vertex both ways.
void objectXform(const std::string &path, int count, const std::string &game, int entry)
{
    std::vector<uint8_t> file;
    dw5xl::stage_objects::Objects objs;
    require(dw5xl::stage_objects::readEntry(game, entry, file) && dw5xl::stage_objects::parse(file.data(), file.size(), objs), "stage file");
    // issue 140: the far view's run keys (data hand-over) against the captured far runs' keys
    std::shared_ptr<const ps2x::native::FarGround> farGround;
    {
        std::vector<uint8_t> fd;
        dw5xl::stage_objects::FarView fv;
        const int fe = dw5xl::stage_objects::farViewEntry(entry);
        if (dw5xl::stage_objects::readEntry(game, fe, fd) && dw5xl::stage_objects::parseFarView(fd.data(), fd.size(), fv))
            farGround = dw5xl::stage_objects::toFarGround(fv, fe, entry);
    }
    std::map<uint64_t, std::set<uint32_t>> modelsOfKey;
    for (uint32_t m = 0; m < objs.models.size(); ++m)
        for (int l = 0; l < 2; ++l)
            for (uint64_t k : objs.models[m].levels[l].runKeys) modelsOfKey[k].insert(m);
    struct Place { float m[3][4]; uint32_t kind; };
    std::map<uint32_t, std::vector<Place>> places;
    for (const auto &ob : objs.objects)
        for (const auto &p : ob.parts)
        {
            Place pl{};
            for (int r = 0; r < 3; ++r) { for (int c = 0; c < 3; ++c) pl.m[r][c] = p.rot[r][c]; pl.m[r][3] = p.pos[r]; }
            pl.kind = ob.kind;
            places[p.model].push_back(pl);
        }
    std::ifstream f(path, std::ios::binary);
    require(f.good(), "bundle");
    std::vector<uint8_t> code;
    bool haveG = false;
    float G[3][4] = {};
    float gza = 0, gzb = 0;
    uint64_t gField = 0;
    std::map<std::string, int> stat;
    int shown = 0;
    double worstDepth = 0;
    // per field: the placements the game drew (by position in stage space, rounded) and ours by the builder's culling
    const auto rt = dw5xl::stage_objects::toRuntime(objs, {});
    require(rt != nullptr, "runtime copy");
    std::set<std::tuple<long, long, long>> gameDrawn;
    bool fieldG = false;
    float FG[3][4] = {};
    ps2x::native::Camera fcam{};
    uint64_t curField = ~0ull;
    const auto posKey = [](const float m[3][4]) { return std::make_tuple(std::lround(m[0][3]), std::lround(m[1][3]), std::lround(m[2][3])); };
    const auto endField = [&]() {
        if (!fieldG) return;
        const float gs = std::sqrt(FG[0][0] * FG[0][0] + FG[0][1] * FG[0][1] + FG[0][2] * FG[0][2]);
        const float sx0 = fcam.cx - 256.0f - 64.0f, sx1 = fcam.cx + 256.0f + 64.0f, sy0 = fcam.cy - 112.0f - 64.0f, sy1 = fcam.cy + 112.0f + 64.0f;
        float planes[4][3] = {{fcam.fx, 0.0f, fcam.cx - sx0}, {-fcam.fx, 0.0f, sx1 - fcam.cx}, {0.0f, fcam.fy, fcam.cy - sy0}, {0.0f, -fcam.fy, sy1 - fcam.cy}};
        for (auto &p : planes) { const float l = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]); for (float &v : p) v /= l; }
        const float farPlane = fcam.za < 0.0f ? -fcam.zb / fcam.za : 30000.0f;
        int ours = 0, both = 0, oursOnly = 0, nearOursOnly = 0;
        std::set<std::tuple<long, long, long>> oursSet;
        for (const auto &in : rt->instances)
        {
            float cv[3];
            for (int r = 0; r < 3; ++r) cv[r] = FG[r][0] * in.center[0] + FG[r][1] * in.center[1] + FG[r][2] * in.center[2] + FG[r][3];
            const float rv = in.radius * gs;
            bool vis = cv[2] + rv > 10.0f && cv[2] - rv < farPlane;
            for (int p = 0; p < 4 && vis; ++p) vis = planes[p][0] * cv[0] + planes[p][1] * cv[1] + planes[p][2] * cv[2] >= -rv;
            if (!vis) continue;
            ++ours;
            const auto k = posKey(in.m);
            oursSet.insert(k);
            if (gameDrawn.count(k)) { ++both; continue; }
            ++oursOnly;
            if (cv[2] < 0.6f * farPlane)
            {
                ++nearOursOnly;
                if (nearOursOnly <= 6)
                    std::printf("  field %llu ours only: model %u at stage (%ld %ld %ld) view depth %.0f radius %.0f screen x %.0f y %.0f\n",
                                (unsigned long long)curField, in.model, std::get<0>(k), std::get<1>(k), std::get<2>(k), cv[2], rv,
                                fcam.fx * cv[0] / cv[2] + fcam.cx - (fcam.cx - 256.0f), fcam.fy * cv[1] / cv[2] + fcam.cy - (fcam.cy - 112.0f));
            }
        }
        int gameOnly = 0;
        for (const auto &k : gameDrawn) gameOnly += oursSet.count(k) ? 0 : 1;
        // the compare redone with our geometry (transforms equal the game's): the game side = the placements the game
        // drew, ours = every placement our culling keeps (A) or only those the game drew (B); nearest view depth per
        // pixel at PS2 resolution, 512 x 224 around the camera's centre
        {
            const int W = 512, H = 224;
            std::vector<float> zg(size_t(W) * H, 1e30f), zoAll(size_t(W) * H, 1e30f), zoSame(size_t(W) * H, 1e30f);
            const auto raster = [&](const float (*M)[4], const dw5xl::stage_objects::Level &lv, std::vector<float> &buf) {
                for (size_t t = 0; t + 2 < lv.indices.size(); t += 3)
                {
                    double X[3], Y[3], Z[3];
                    bool ok = true;
                    for (int i = 0; i < 3 && ok; ++i)
                    {
                        const float *p = lv.vertices[lv.indices[t + size_t(i)]].pos;
                        double v[3];
                        for (int r = 0; r < 3; ++r) v[r] = M[r][0] * p[0] + M[r][1] * p[1] + M[r][2] * p[2] + M[r][3];
                        if (!(v[2] > 10.0)) ok = false;
                        Z[i] = v[2];
                        X[i] = fcam.fx * v[0] / v[2] + 256.0;
                        Y[i] = fcam.fy * v[1] / v[2] + 112.0;
                    }
                    if (!ok) continue;
                    const double d = (Y[1] - Y[2]) * (X[0] - X[2]) + (X[2] - X[1]) * (Y[0] - Y[2]);
                    if (std::fabs(d) < 1e-12) continue;
                    const int bx0 = std::max(0, int(std::floor(std::min({X[0], X[1], X[2]})))), bx1 = std::min(W - 1, int(std::ceil(std::max({X[0], X[1], X[2]}))));
                    const int by0 = std::max(0, int(std::floor(std::min({Y[0], Y[1], Y[2]})))), by1 = std::min(H - 1, int(std::ceil(std::max({Y[0], Y[1], Y[2]}))));
                    for (int py = by0; py <= by1; ++py)
                        for (int px = bx0; px <= bx1; ++px)
                        {
                            const double cx = px + 0.5, cy = py + 0.5;
                            const double a = ((Y[1] - Y[2]) * (cx - X[2]) + (X[2] - X[1]) * (cy - Y[2])) / d;
                            const double b2 = ((Y[2] - Y[0]) * (cx - X[2]) + (X[0] - X[2]) * (cy - Y[2])) / d;
                            const double c = 1.0 - a - b2;
                            if (a < 0 || b2 < 0 || c < 0) continue;
                            const double iz = a / Z[0] + b2 / Z[1] + c / Z[2];   // 1/z is linear on the screen
                            float &o = buf[size_t(py) * W + size_t(px)];
                            o = std::min(o, float(1.0 / iz));
                        }
                }
            };
            for (const auto &in : rt->instances)
            {
                if (!oursSet.count(posKey(in.m))) continue;
                float cv[3];
                for (int r = 0; r < 3; ++r) cv[r] = FG[r][0] * in.center[0] + FG[r][1] * in.center[1] + FG[r][2] * in.center[2] + FG[r][3];
                const float rv = in.radius * gs;
                bool vis = cv[2] + rv > 10.0f && cv[2] - rv < farPlane;
                for (int p = 0; p < 4 && vis; ++p) vis = planes[p][0] * cv[0] + planes[p][1] * cv[1] + planes[p][2] * cv[2] >= -rv;
                if (!vis) continue;
                float M[3][4];
                for (int r = 0; r < 3; ++r)
                    for (int k = 0; k < 4; ++k)
                        M[r][k] = FG[r][0] * in.m[0][k] + FG[r][1] * in.m[1][k] + FG[r][2] * in.m[2][k] + (k == 3 ? FG[r][3] : 0.0f);
                const auto &lv = objs.models[in.model].levels[0];
                raster(M, lv, zoAll);
                if (gameDrawn.count(posKey(in.m))) { raster(M, lv, zg); raster(M, lv, zoSame); }
            }
            const auto score = [&](const std::vector<float> &zo, const char *name) {
                uint64_t px = 0, cov = 0, ok = 0, nearer = 0;
                for (size_t i = 0; i < zg.size(); ++i)
                {
                    if (zg[i] >= 1e29f) continue;
                    ++px;
                    if (zo[i] >= 1e29f) continue;
                    ++cov;
                    const double rel = std::fabs(double(zo[i]) - zg[i]) / zg[i];
                    if (rel <= 0.005) ++ok; else if (zo[i] < zg[i]) ++nearer;
                }
                std::printf("  compare redone (%s): game %llu px, covered %.2f %%, depth within 0.5 %% %.2f %%, ours nearer %.2f %%\n", name,
                            (unsigned long long)px, px ? 100.0 * double(cov) / double(px) : 0.0, cov ? 100.0 * double(ok) / double(cov) : 0.0,
                            cov ? 100.0 * double(nearer) / double(cov) : 0.0);
            };
            score(zoAll, "A: all our placements");
            score(zoSame, "B: only the placements the game drew");
        }
        std::printf("field %llu: game drew %zu placements, ours %d (both %d, ours only %d of which nearer than 60 %% of the far plane %d), game only %d; far plane %.0f\n",
                    (unsigned long long)curField, gameDrawn.size(), ours, both, oursOnly, nearOursOnly, gameOnly, farPlane);
    };
    for (int capture = 0; capture < count; ++capture)
    {
        char head[32];
        if (!f.read(head, sizeof(head)) || std::memcmp(head, "VUR1", 4) != 0) break;
        uint64_t field;
        std::memcpy(&field, head + 8, 8);
        if (field != curField)
        {
            endField();
            curField = field;
            gameDrawn.clear();
            fieldG = false;
        }
        uint32_t sizes[3];
        std::memcpy(sizes, head + 20, 12);
        if (head[17]) { code.resize(sizes[0]); f.read(reinterpret_cast<char *>(code.data()), sizes[0]); }
        std::vector<uint8_t> image(sizes[1]), stateBytes(sizes[2]);
        f.read(reinterpret_cast<char *>(image.data()), sizes[1]);
        if (!f.read(reinterpret_cast<char *>(stateBytes.data()), sizes[2])) break;
        if (code.size() != 16384) continue;
        VU1State st{};
        std::memcpy(&st, stateBytes.data(), sizeof(st));
        ps2x::native::Kind kind{};
        if (ps2x::native::isGroundPatchProgram(code.data(), st.pc, uint64_t(capture) + 1u, kind))
        {
            ps2x::native::Batch b;
            const bool ok = ps2x::native::decodeGroundPatchBatch(image.data(), st, kind, b);
            ++stat[std::string("ground patch at ") + (st.pc == 0x2400u ? "0x2400" : "other") + " layout " + std::to_string(ok ? int(b.groundLayout) : -1)];
            if (ok && (b.groundLayout == 1 || b.groundLayout == 2) && !fieldG)
            {
                std::memcpy(FG, b.modelToView, sizeof(FG));
                fcam = b.camera;
                fieldG = true;
            }
            if (ok && (b.groundLayout == 1 || b.groundLayout == 2))
            {
                std::memcpy(G, b.modelToView, sizeof(G));
                gza = b.camera.za; gzb = b.camera.zb; gField = field;
                haveG = true;
            }
            continue;
        }
        bool forced = false;
        if (!ps2x::native::isWorldProgram(code.data(), st.pc, uint64_t(capture) + 1u, kind))
        {
            // the 0x2400 runs of another microcode image: decoded as if they were the building program (same inputs?)
            if (st.pc != 0x2400u) continue;
            kind = ps2x::native::Kind::Building;
            forced = true;
        }
        if (kind == ps2x::native::Kind::Terrain)
        {
            // far view question: are these terrain models in the stage file? Their first vertices turned back into
            // model space, looked up in every model's vertices (both levels), exact within 0.01
            ps2x::native::Batch tb;
            if (!ps2x::native::decodeWorldBatch(image.data(), st, kind, tb) || tb.vertices.size() < 3) { ++stat["terrain run: no decode"]; continue; }
            const auto &A = tb.modelToView;
            const double det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) +
                               A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
            if (std::fabs(det) < 1e-12) { ++stat["terrain run: singular"]; continue; }
            double inv[3][3];
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                {
                    const int i1 = (j + 1) % 3, i2 = (j + 2) % 3, j1 = (i + 1) % 3, j2 = (i + 2) % 3;
                    inv[i][j] = (A[i1][j1] * A[i2][j2] - A[i1][j2] * A[i2][j1]) / det;
                }
            int found = -1;
            double mp0[3] = {};
            for (int vi = 0; vi < 3 && found < 0; ++vi)
            {
                const auto &v = tb.vertices[size_t(vi)];
                double mp[3];
                for (int i = 0; i < 3; ++i) mp[i] = inv[i][0] * (v.pos[0] - A[0][3]) + inv[i][1] * (v.pos[1] - A[1][3]) + inv[i][2] * (v.pos[2] - A[2][3]);
                if (vi == 0) std::memcpy(mp0, mp, sizeof(mp));
                for (uint32_t m = 0; m < objs.models.size() && found < 0; ++m)
                    for (int l = 0; l < 2 && found < 0; ++l)
                        for (const auto &mv : objs.models[m].levels[l].vertices)
                            if (std::fabs(mv.pos[0] - mp[0]) < 0.05 && std::fabs(mv.pos[1] - mp[1]) < 0.05 && std::fabs(mv.pos[2] - mp[2]) < 0.05) { found = int(m); break; }
            }
            const bool far = std::fabs(tb.camera.za - gza) > 0.01f * std::fabs(gza) + 1.0f;
            const std::string tn = std::string("terrain run (") + (far ? "far view" : "near layer") + ")";
            ++stat[tn + (found >= 0 ? ": vertex found in a stage model" : ": not in any stage model")];
            if (farGround)
            {
                int part = -1;
                for (int p = 0; p < 3 && part < 0; ++p)
                    if (std::binary_search(farGround->runKeys[p].begin(), farGround->runKeys[p].end(), tb.modelKey)) part = p;
                ++stat[tn + (part >= 0 ? ": key in far part " + std::to_string(part) : std::string(": key not in the far file"))];
            }
            // DW5XL-DEBUG issue 140: every far run's first vertex (model space) and its transform in near-layer stage space
            // (G^-1 x the run's model-to-view, G from the field's near ground patch)
            if (far && haveG)
            {
                double Gi[3][3];
                const double gd = G[0][0] * (G[1][1] * G[2][2] - G[1][2] * G[2][1]) - G[0][1] * (G[1][0] * G[2][2] - G[1][2] * G[2][0]) +
                                  G[0][2] * (G[1][0] * G[2][1] - G[1][1] * G[2][0]);
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j)
                    {
                        const int i1 = (j + 1) % 3, i2 = (j + 2) % 3, j1 = (i + 1) % 3, j2 = (i + 2) % 3;
                        Gi[i][j] = (G[i1][j1] * G[i2][j2] - G[i1][j2] * G[i2][j1]) / gd;
                    }
                double S[3][4];
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 4; ++c)
                    {
                        double v = 0;
                        for (int k = 0; k < 3; ++k) v += Gi[r][k] * (A[k][c] - (c == 3 ? G[k][3] : 0.0));
                        S[r][c] = v;
                    }
                std::printf("farrun %d field %llu first %.3f %.3f %.3f stage %.4f %.4f %.4f %.1f | %.4f %.4f %.4f %.1f | %.4f %.4f %.4f %.1f\n", capture,
                            (unsigned long long)field, mp0[0], mp0[1], mp0[2], S[0][0], S[0][1], S[0][2], S[0][3], S[1][0], S[1][1], S[1][2], S[1][3],
                            S[2][0], S[2][1], S[2][2], S[2][3]);
            }
            static int tshown = 0;
            if (tshown < 2)
                for (size_t vi = 0; vi < std::min<size_t>(6, tb.vertices.size()); ++vi)
                {
                    const auto &v = tb.vertices[vi];
                    double mp[3];
                    for (int i = 0; i < 3; ++i) mp[i] = inv[i][0] * (v.pos[0] - A[0][3]) + inv[i][1] * (v.pos[1] - A[1][3]) + inv[i][2] * (v.pos[2] - A[2][3]);
                    std::printf("  terrain run %d vertex %zu model space %.5f %.5f %.5f uv %.5f %.5f colour %.1f %.1f %.1f %.1f\n", capture, vi,
                                mp[0], mp[1], mp[2], v.uv[0], v.uv[1], v.color[0], v.color[1], v.color[2], v.color[3]);
                }
            if (tshown++ < 8)
                std::printf("terrain run %d za %.2f (%s): %zu vertices, model space first (%.1f %.1f %.1f), scale %.4f, t (%.0f %.0f %.0f) -> %s %d\n", capture,
                            tb.camera.za, far ? "far" : "near", tb.vertices.size(), mp0[0], mp0[1], mp0[2],
                            std::sqrt(A[0][0] * A[0][0] + A[0][1] * A[0][1] + A[0][2] * A[0][2]), A[0][3], A[1][3], A[2][3],
                            found >= 0 ? "model" : "none", found);
            continue;
        }
        ps2x::native::Batch b;
        if (!ps2x::native::decodeWorldBatch(image.data(), st, kind, b) || b.vertices.empty())
        {
            if (forced) ++stat["unrecognised 0x2400: does not decode"];
            continue;
        }
        if (forced)
            std::printf("unrecognised 0x2400 run %d field %llu: camera za %.2f zb %.0f fx %.1f (ground za %.2f) key %016llx %s, %zu vertices, t (%.0f %.0f %.0f)\n",
                        capture, (unsigned long long)field, b.camera.za, b.camera.zb, b.camera.fx, gza, (unsigned long long)b.modelKey,
                        modelsOfKey.count(b.modelKey) ? "IN our keys" : "not in our keys", b.vertices.size(), b.modelToView[0][3],
                        b.modelToView[1][3], b.modelToView[2][3]);
        const std::string name = forced ? "unrecognised-2400" : kind == ps2x::native::Kind::Building ? "building" : "prop";
        if (!haveG) { ++stat[name + " before any ground"]; continue; }
        if (std::fabs(b.camera.za - gza) > 0.01f * std::fabs(gza) + 1.0f) { ++stat[name + " far view"]; continue; }
        const auto it = modelsOfKey.find(b.modelKey);
        if (it == modelsOfKey.end()) { ++stat[name + " no key"]; continue; }
        double best = 1e30, bestT = 0, bestR = 0;
        uint32_t bestModel = 0;
        float bestM[3][4] = {};
        float bestPlace[3][4] = {};
        for (uint32_t m : it->second)
            for (const Place &pl : places[m])
            {
                float M[3][4];
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 4; ++c)
                        M[r][c] = G[r][0] * pl.m[0][c] + G[r][1] * pl.m[1][c] + G[r][2] * pl.m[2][c] + (c == 3 ? G[r][3] : 0.0f);
                double scale = 0, dr = 0, dt = 0, tl = 0;
                for (int r = 0; r < 3; ++r)
                {
                    for (int c = 0; c < 3; ++c) { scale = std::max(scale, std::fabs(double(b.modelToView[r][c]))); dr = std::max(dr, std::fabs(double(M[r][c]) - b.modelToView[r][c])); }
                    dt += (double(M[r][3]) - b.modelToView[r][3]) * (double(M[r][3]) - b.modelToView[r][3]);
                    tl += double(b.modelToView[r][3]) * b.modelToView[r][3];
                }
                const double relR = dr / std::max(scale, 1e-9), relT = std::sqrt(dt) / std::max(std::sqrt(tl), 1.0);
                const double e = std::max(relR, relT);
                if (e < best) { best = e; bestT = relT; bestR = relR; bestModel = m; std::memcpy(bestM, M, sizeof(M)); std::memcpy(bestPlace, pl.m, sizeof(bestPlace)); }
            }
        const char *bucket = best < 0.001 ? " <0.1%" : best < 0.01 ? " <1%" : best < 0.05 ? " <5%" : " worse";
        if (best < 0.01) gameDrawn.insert(posKey(bestPlace));
        ++stat[name + bucket];
        // the first vertex's view depth: the game's (decoded, view space) against ours (its model-space position
        // through our matrix: model space = the run's inverse applied to the view-space vertex)
        const auto &A = b.modelToView;
        const double det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) +
                           A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
        if (std::fabs(det) > 1e-12 && best < 1e29)
        {
            double inv[3][3];
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                {
                    const int i1 = (j + 1) % 3, i2 = (j + 2) % 3, j1 = (i + 1) % 3, j2 = (i + 2) % 3;
                    inv[i][j] = (A[i1][j1] * A[i2][j2] - A[i1][j2] * A[i2][j1]) / det;
                }
            const auto &v = b.vertices[0];
            double mp[3];
            for (int i = 0; i < 3; ++i)
                mp[i] = inv[i][0] * (v.pos[0] - A[0][3]) + inv[i][1] * (v.pos[1] - A[1][3]) + inv[i][2] * (v.pos[2] - A[2][3]);
            const double oz = bestM[2][0] * mp[0] + bestM[2][1] * mp[1] + bestM[2][2] * mp[2] + bestM[2][3];
            const double rel = std::fabs(oz - v.pos[2]) / std::max(1.0, double(std::fabs(v.pos[2])));
            worstDepth = std::max(worstDepth, rel);
            if (best >= 0.01 && shown < 15)
            {
                ++shown;
                std::printf("%s run %d field %llu (ground from field %llu) model %u key %016llx: best placement rot %.4f trans %.4f; "
                            "first vertex depth game %.1f ours %.1f; run t (%.1f %.1f %.1f) ours (%.1f %.1f %.1f)\n",
                            name.c_str(), capture, (unsigned long long)field, (unsigned long long)gField, bestModel,
                            (unsigned long long)b.modelKey, bestR, bestT, v.pos[2], oz, A[0][3], A[1][3], A[2][3],
                            bestM[0][3], bestM[1][3], bestM[2][3]);
            }
        }
    }
    endField();
    for (const auto &[k, v] : stat) std::printf("%s: %d\n", k.c_str(), v);
    std::printf("worst first-vertex depth difference %.4f %%\n", 100.0 * worstDepth);
}

// Issue 131 step 0: are the ground patches placed in one world space? Per field of an F11 bundle: the ground-patch
// runs' model-to-view transforms (largest element difference to the field's first); across fields: the same piece
// (model key) turned back from view space with its run's transform (inverse), its first vertex's spread in world units.
void groundSpace(const std::string &path, int count)
{
    std::ifstream f(path, std::ios::binary);
    require(f.good(), "bundle");
    std::vector<uint8_t> code;
    struct Run { uint64_t field; float m[3][4]; uint64_t key; float first[3]; };
    std::vector<Run> runs;
    double extent = 0;
    for (int capture = 0; capture < count; ++capture)
    {
        char head[32];
        if (!f.read(head, sizeof(head)) || std::memcmp(head, "VUR1", 4) != 0) break;
        uint64_t field;
        std::memcpy(&field, head + 8, 8);
        uint32_t sizes[3];
        std::memcpy(sizes, head + 20, 12);
        if (head[17]) { code.resize(sizes[0]); f.read(reinterpret_cast<char *>(code.data()), sizes[0]); }
        std::vector<uint8_t> image(sizes[1]), stateBytes(sizes[2]);
        f.read(reinterpret_cast<char *>(image.data()), sizes[1]);
        if (!f.read(reinterpret_cast<char *>(stateBytes.data()), sizes[2])) break;
        VU1State st{};
        std::memcpy(&st, stateBytes.data(), sizeof(st));
        ps2x::native::Kind kind{};
        if (code.size() != 16384 || !ps2x::native::isGroundPatchProgram(code.data(), st.pc, uint64_t(capture) + 1u, kind)) continue;
        ps2x::native::Batch b;
        if (!ps2x::native::decodeGroundPatchBatch(image.data(), st, kind, b) || b.vertices.empty()) continue;
        Run r{field, {}, b.modelKey, {}};
        std::memcpy(r.m, b.modelToView, sizeof(r.m));
        // inverse of [A | t]: A^-1 (p - t), A = rotation x scale
        const auto &A = b.modelToView;
        const double det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) +
                           A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
        if (std::fabs(det) < 1e-12) continue;
        double inv[3][3];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
            {
                const int i1 = (j + 1) % 3, i2 = (j + 2) % 3, j1 = (i + 1) % 3, j2 = (i + 2) % 3;
                inv[i][j] = (A[i1][j1] * A[i2][j2] - A[i1][j2] * A[i2][j1]) / det;
            }
        for (const auto &v : b.vertices)
        {
            double w[3];
            for (int i = 0; i < 3; ++i)
                w[i] = inv[i][0] * (v.pos[0] - A[0][3]) + inv[i][1] * (v.pos[1] - A[1][3]) + inv[i][2] * (v.pos[2] - A[2][3]);
            extent = std::max({extent, std::fabs(w[0]), std::fabs(w[1]), std::fabs(w[2])});
            if (&v == &b.vertices[0]) for (int i = 0; i < 3; ++i) r.first[i] = float(w[i]);
        }
        runs.push_back(r);
    }
    std::map<uint64_t, std::vector<const Run *>> byField, byKey;
    for (const Run &r : runs) { byField[r.field].push_back(&r); byKey[r.key].push_back(&r); }
    double worstSame = 0;
    for (auto &[field, list] : byField)
    {
        double d = 0;
        for (const Run *r : list)
            for (int i = 0; i < 3; ++i)
                for (int k = 0; k < 4; ++k) d = std::max(d, double(std::fabs(r->m[i][k] - list[0]->m[i][k])));
        worstSame = std::max(worstSame, d);
        std::printf("field %llu: %zu ground runs, transforms differ by at most %.6g; translation %.1f %.1f %.1f\n",
                    (unsigned long long)field, list.size(), d, list[0]->m[0][3], list[0]->m[1][3], list[0]->m[2][3]);
    }
    double worstSpread = 0;
    int pieces = 0;
    for (auto &[key, list] : byKey)
    {
        std::set<uint64_t> fields;
        for (const Run *r : list) fields.insert(r->field);
        if (fields.size() < 2) continue;
        ++pieces;
        for (const Run *r : list)
            for (int i = 0; i < 3; ++i) worstSpread = std::max(worstSpread, double(std::fabs(r->first[i] - list[0]->first[i])));
    }
    std::printf("ground space: %zu runs in %zu fields; within a field transforms differ by at most %.6g; %d pieces seen in "
                "2+ fields: first vertex back in model space spreads by at most %.6g units; model coordinates up to %.0f\n",
                runs.size(), byField.size(), worstSame, pieces, worstSpread, extent);
}

// Issue 101 phase 3: the world programs (terrain, buildings, trees and fences) decoded from captured runs and checked against what
// they send: screen position (spec: at least 99 % of drawn vertices within 1 px), depth and vertex colour.
void worldCheck(const std::string &prefix, int count)
{
    // issue 129: an F11 bundle too (as weaponcheck), and the ground-patch programs (counted on their own)
    const bool bundle = prefix.size() > 7 && prefix.compare(prefix.size() - 7, 7, ".bundle") == 0;
    std::ifstream bundleFile;
    if (bundle) bundleFile.open(prefix, std::ios::binary);
    std::vector<uint8_t> code;
    int runs[4] = {}, refused = 0, patchRuns = 0, patchRefused = 0;
    long vertices = 0, within = 0, zWithin = 0, colorExact = 0, colorWithin = 0, culled = 0;
    long patchVertices = 0, patchWithin = 0;
    double worst = 0, zWorst = 0;
    int colorWorst = 0;
    for (int capture = 0; capture < count; ++capture)
    {
        std::vector<uint8_t> image, stateBytes;
        if (bundle)
        {
            char head[32];
            if (!bundleFile.read(head, sizeof(head)) || std::memcmp(head, "VUR1", 4) != 0) break;
            uint32_t sizes[3];
            std::memcpy(sizes, head + 20, 12);
            if (head[17]) { code.resize(sizes[0]); bundleFile.read(reinterpret_cast<char *>(code.data()), sizes[0]); }
            image.resize(sizes[1]);
            stateBytes.resize(sizes[2]);
            bundleFile.read(reinterpret_cast<char *>(image.data()), sizes[1]);
            if (!bundleFile.read(reinterpret_cast<char *>(stateBytes.data()), sizes[2])) break;
        }
        else
        {
            const std::string stem = prefix + "." + std::to_string(capture);
            code = loadFile(stem + ".code");
            image = loadFile(stem + ".data");
            stateBytes = loadFile(stem + ".state");
        }
        require(code.size() == 16384 && image.size() == 16384 && stateBytes.size() == sizeof(VU1State), "capture files");
        VU1State initial{};
        std::memcpy(&initial, stateBytes.data(), sizeof(initial));
        ps2x::native::Kind kind{};
        bool patch = false;
        if (!ps2x::native::isWorldProgram(code.data(), initial.pc, uint64_t(capture) + 1u, kind))
        {
            if (!ps2x::native::isGroundPatchProgram(code.data(), initial.pc, uint64_t(capture) + 1u, kind))
                continue;
            patch = true;
        }
        ps2x::native::Batch batch;
        if (!(patch ? ps2x::native::decodeGroundPatchBatch(image.data(), initial, kind, batch)
                    : ps2x::native::decodeWorldBatch(image.data(), initial, kind, batch)))
        {
            ++(patch ? patchRefused : refused);
            continue;
        }
        PS2Runtime rt;
        require(rt.memory().initialize(), "memory init");
        std::memcpy(rt.memory().getVU1Code(), code.data(), 16384);
        uint8_t *data = rt.memory().getVU1Data();
        std::memcpy(data, image.data(), 16384);
        std::vector<uint8_t> gif;
        auto &vu = rt.vu1();
        vu.state() = initial;
        vl::LiftAccess::captureGifForTest(vu, &gif);
        vu.execute(rt.memory().getVU1Code(), 16384, data, 16384, rt.gs(), &rt.memory(), initial.pc, initial.top, initial.itop, 100000);
        vl::LiftAccess::captureGifForTest(vu, nullptr);
        struct Sent { int x, y; uint32_t z; bool adc; uint32_t rgba[4]; };
        std::vector<Sent> sent;
        uint32_t rgba[4] = {};
        size_t off = 0;
        while (off + 4 <= gif.size())
        {
            uint32_t size = 0;
            std::memcpy(&size, gif.data() + off, 4);
            off += 4;
            const uint8_t *pk = gif.data() + off;
            size_t p = 0;
            while (p + 16 <= size)
            {
                uint64_t lo = 0, hi = 0;
                std::memcpy(&lo, pk + p, 8);
                std::memcpy(&hi, pk + p + 8, 8);
                p += 16;
                const uint32_t nloop = uint32_t(lo & 0x7FFF), nreg = uint32_t((lo >> 60) & 15) ? uint32_t((lo >> 60) & 15) : 16u;
                const uint32_t flg = uint32_t((lo >> 58) & 3);
                if (flg != 0)
                {
                    p += flg == 1 ? ((nloop * nreg + 1) / 2) * 16 : nloop * 16;
                    if ((lo >> 15) & 1) break;
                    continue;
                }
                for (uint32_t l = 0; l < nloop; ++l)
                    for (uint32_t r = 0; r < nreg; ++r, p += 16)
                    {
                        const uint32_t reg = uint32_t((hi >> (4 * r)) & 15);
                        if (reg == 1)
                            std::memcpy(rgba, pk + p, 16);
                        else if (reg == 4 || reg == 0xC)
                        {
                            uint32_t w[4];
                            std::memcpy(w, pk + p, 16);
                            Sent v{int(w[0] & 0xFFFF), int(w[1] & 0xFFFF), (w[2] >> 4) & 0xFFFFFFu, reg == 0xC || ((w[3] >> 15) & 1) != 0, {}};
                            std::memcpy(v.rgba, rgba, 16);
                            sent.push_back(v);
                        }
                    }
                if ((lo >> 15) & 1)
                    break;
            }
            off += size;
        }
        if (sent.size() != batch.vertices.size())
        {
            if (patch && patchRefused < 3)
                std::cout << "  ground patch run " << capture << ": " << sent.size() << " sent, " << batch.vertices.size() << " decoded\n";
            ++(patch ? patchRefused : refused);
            continue;
        }
        if (patch)
            ++patchRuns;
        else
            ++runs[int(kind)];
        const ps2x::native::Camera &c = batch.camera;
        for (size_t i = 0; i < sent.size(); ++i)
        {
            const auto &v = batch.vertices[i];
            if (sent[i].adc || !(v.pos[2] > 1e-3f))
            {
                ++culled;   // not drawn (the program culled it, or it is behind the camera)
                continue;
            }
            const double x = (c.fx * v.pos[0] / v.pos[2] + c.cx) * 16.0, y = (c.fy * v.pos[1] / v.pos[2] + c.cy) * 16.0;
            auto wrap = [](double e) { return std::fabs(std::fmod(e + 32768.0 + 655360.0, 65536.0) - 32768.0); };
            const double err = std::max(wrap(x - sent[i].x), wrap(y - sent[i].y)) / 16.0;
            const double zerr = std::fabs(double(c.za) + double(c.zb) / v.pos[2] - double(sent[i].z));
            ++vertices;
            within += err <= 1.0;
            if (patch)
            {
                ++patchVertices;
                patchWithin += err <= 1.0;
            }
            zWithin += zerr <= 1.0;
            worst = std::max(worst, err);
            zWorst = std::max(zWorst, zerr);
            const float nl = std::max(0.0f, v.normal[0] * batch.light[0] + v.normal[1] * batch.light[1] + v.normal[2] * batch.light[2]);
            int d = 0;
            for (int k = 0; k < 3; ++k)
            {
                const float pred = std::min(std::floor(v.color[k] * (batch.ambient[k] + batch.lightColor[k] * nl)), 255.0f);
                d = std::max(d, std::abs(int(pred) - int(sent[i].rgba[k])));
            }
            colorExact += d == 0;
            colorWithin += d <= 1;
            colorWorst = std::max(colorWorst, d);
        }
    }
    std::cout << "world decode: " << runs[1] << " terrain, " << runs[2] << " building and " << runs[3] << " tree/fence runs (" << refused
              << " not decodable), " << culled << " vertices culled or behind the camera\n";
    std::cout << "ground patches (issue 129): " << patchRuns << " runs (" << patchRefused << " not decodable), " << patchWithin
              << "/" << patchVertices << " drawn vertices within 1 px\n";
    std::cout << "  position: " << within << "/" << vertices << " drawn vertices within 1 px, worst " << worst << " px\n";
    std::cout << "  depth: " << zWithin << "/" << vertices << " within 1, worst " << zWorst << "\n";
    std::cout << "  colour from the decoded lighting: " << colorExact << "/" << vertices << " exact, " << colorWithin
              << " within 1 (worst " << colorWorst << ")\n";
    const bool pass = runs[1] + runs[2] + runs[3] + patchRuns > 0 && within * 100 >= vertices * 99;
    std::cout << (pass ? "PASS" : "FAIL") << " (spec: at least 99 % of drawn vertices within 1 px)\n";
    require(pass, "world decode matches the programs");
}

// Issue 110 step 3: the weapons program (entry 0x0050: spears and swords the characters carry) decoded from captured
// runs (an F11 bundle or one file per run) and checked against what it sends: every run of the program decoded, one
// decoded vertex per vertex sent, every drawn vertex's screen position within 0.5 PS2 pixel and its Z within 1.
void weaponCheck(const std::string &prefix, int count)
{
    const bool bundle = prefix.size() > 7 && prefix.compare(prefix.size() - 7, 7, ".bundle") == 0;
    std::ifstream bundleFile;
    if (bundle) bundleFile.open(prefix, std::ios::binary);
    std::vector<uint8_t> code;
    long programRuns = 0, decodedRuns = 0, refused = 0, mismatched = 0, vertices = 0, within = 0, zWithin = 0, culled = 0;
    long colorWithin = 0, colorVertices = 0;
    double worst = 0, zWorst = 0;
    int colorWorst = 0, shown = 0;
    for (int capture = 0; capture < count; ++capture)
    {
        std::vector<uint8_t> image, stateBytes;
        if (bundle)
        {
            char head[32];
            if (!bundleFile.read(head, sizeof(head)) || std::memcmp(head, "VUR1", 4) != 0) break;
            uint32_t sizes[3];
            std::memcpy(sizes, head + 20, 12);
            if (head[17]) { code.resize(sizes[0]); bundleFile.read(reinterpret_cast<char *>(code.data()), sizes[0]); }
            image.resize(sizes[1]);
            stateBytes.resize(sizes[2]);
            bundleFile.read(reinterpret_cast<char *>(image.data()), sizes[1]);
            if (!bundleFile.read(reinterpret_cast<char *>(stateBytes.data()), sizes[2])) break;
        }
        else
        {
            const std::string stem = prefix + "." + std::to_string(capture);
            try
            {
                code = loadFile(stem + ".code");
                image = loadFile(stem + ".data");
                stateBytes = loadFile(stem + ".state");
            }
            catch (const std::exception &)
            {
                break;
            }
        }
        require(code.size() == 16384 && image.size() == 16384 && stateBytes.size() == sizeof(VU1State), "capture files");
        VU1State initial{};
        std::memcpy(&initial, stateBytes.data(), sizeof(initial));
        if (!ps2x::native::isWeaponProgram(code.data(), initial.pc, uint64_t(capture) + 1u))
            continue;
        ++programRuns;
        ps2x::native::Batch batch;
        if (!ps2x::native::decodeWeaponBatch(image.data(), initial, batch))
        {
            ++refused;
            continue;
        }
        PS2Runtime rt;
        require(rt.memory().initialize(), "memory init");
        std::memcpy(rt.memory().getVU1Code(), code.data(), 16384);
        uint8_t *data = rt.memory().getVU1Data();
        std::memcpy(data, image.data(), 16384);
        std::vector<uint8_t> gif;
        auto &vu = rt.vu1();
        vu.state() = initial;
        vl::LiftAccess::captureGifForTest(vu, &gif);
        vu.execute(rt.memory().getVU1Code(), 16384, data, 16384, rt.gs(), &rt.memory(), initial.pc, initial.top, initial.itop, 100000);
        vl::LiftAccess::captureGifForTest(vu, nullptr);
        struct Sent { int x, y; uint32_t z; bool adc; uint32_t rgba[4]; };
        std::vector<Sent> sent;
        uint32_t rgba[4] = {};
        size_t off = 0;
        while (off + 4 <= gif.size())
        {
            uint32_t size = 0;
            std::memcpy(&size, gif.data() + off, 4);
            off += 4;
            const uint8_t *pk = gif.data() + off;
            size_t p = 0;
            while (p + 16 <= size)
            {
                uint64_t lo = 0, hi = 0;
                std::memcpy(&lo, pk + p, 8);
                std::memcpy(&hi, pk + p + 8, 8);
                p += 16;
                const uint32_t nloop = uint32_t(lo & 0x7FFF), nreg = uint32_t((lo >> 60) & 15) ? uint32_t((lo >> 60) & 15) : 16u;
                const uint32_t flg = uint32_t((lo >> 58) & 3);
                if (flg != 0)
                {
                    p += flg == 1 ? ((nloop * nreg + 1) / 2) * 16 : nloop * 16;
                    if ((lo >> 15) & 1) break;
                    continue;
                }
                for (uint32_t l = 0; l < nloop; ++l)
                    for (uint32_t r = 0; r < nreg; ++r, p += 16)
                    {
                        const uint32_t reg = uint32_t((hi >> (4 * r)) & 15);
                        if (reg == 1)
                            std::memcpy(rgba, pk + p, 16);
                        else if (reg == 4 || reg == 0xC)
                        {
                            uint32_t w[4];
                            std::memcpy(w, pk + p, 16);
                            Sent v{int(w[0] & 0xFFFF), int(w[1] & 0xFFFF), (w[2] >> 4) & 0xFFFFFFu, reg == 0xC || ((w[3] >> 15) & 1) != 0, {}};
                            std::memcpy(v.rgba, rgba, 16);
                            sent.push_back(v);
                        }
                    }
                if ((lo >> 15) & 1)
                    break;
            }
            off += size;
        }
        if (sent.size() != batch.vertices.size())
        {
            ++mismatched;
            if (shown++ < 5)
                std::cout << "run " << capture << ": " << batch.vertices.size() << " decoded vertices, " << sent.size() << " sent\n";
            continue;
        }
        ++decodedRuns;
        const ps2x::native::Camera &c = batch.camera;
        for (size_t i = 0; i < sent.size(); ++i)
        {
            const auto &v = batch.vertices[i];
            if (v.noKick != sent[i].adc && sent[i].adc == false)
                ++mismatched;   // a vertex the program draws that the decode marks as a strip start
            if (sent[i].adc || !(v.pos[2] > 1e-3f))
            {
                ++culled;   // not drawn (the program culled it, or it is behind the camera)
                continue;
            }
            const double x = (c.fx * v.pos[0] / v.pos[2] + c.cx) * 16.0, y = (c.fy * v.pos[1] / v.pos[2] + c.cy) * 16.0;
            auto wrap = [](double e) { return std::fabs(std::fmod(e + 32768.0 + 655360.0, 65536.0) - 32768.0); };
            const double err = std::max(wrap(x - sent[i].x), wrap(y - sent[i].y)) / 16.0;
            const double zerr = std::fabs(double(c.za) + double(c.zb) / v.pos[2] - double(sent[i].z));
            ++vertices;
            within += err <= 0.5;
            zWithin += zerr <= 1.0;
            worst = std::max(worst, err);
            zWorst = std::max(zWorst, zerr);
            if (err > 0.5 && shown++ < 5)
                std::cout << "run " << capture << " vertex " << i << ": " << err << " px off\n";
            // informative: the program's first light (the one the native renderer relights with) against the colour sent
            const float nl = std::max(0.0f, v.normal[0] * batch.light[0] + v.normal[1] * batch.light[1] + v.normal[2] * batch.light[2]);
            int d = 0;
            for (int k = 0; k < 3; ++k)
            {
                const float pred = std::min(batch.lightColor[k] * nl + batch.ambient[k], batch.maxColor[k]);
                d = std::max(d, std::abs(int(std::lround(pred)) - int(sent[i].rgba[k])));
            }
            ++colorVertices;
            colorWithin += d <= 2;
            colorWorst = std::max(colorWorst, d);
        }
    }
    std::cout << "weapons decode: " << programRuns << " runs of the program, " << decodedRuns << " decoded, " << refused
              << " not decodable, " << mismatched << " vertex count/strip mismatches; " << culled << " vertices culled or behind the camera\n";
    std::cout << "  position: " << within << "/" << vertices << " drawn vertices within 0.5 px, worst " << worst << " px\n";
    std::cout << "  depth: " << zWithin << "/" << vertices << " within 1, worst " << zWorst << "\n";
    std::cout << "  colour from the first light (informative): " << colorWithin << "/" << colorVertices << " within 2, worst "
              << colorWorst << "\n";
    const bool pass = programRuns > 0 && decodedRuns == programRuns && mismatched == 0 && vertices > 0 && within == vertices &&
                      zWithin == vertices;
    std::cout << (pass ? "PASS" : "FAIL") << " (spec: every run decoded, all drawn vertices within 0.5 px, Z within 1)\n";
    require(pass, "weapons decode matches the program");
}

// Issue 103 step 5 (DW5XL-DEBUG): what skipping the natively drawn VU1 runs would change, from a capture of every run
// of a few fields in order (F11 scene capture, PS2X_VU1_RUN_CAPTURE files). Each run is executed as captured (the
// game) and again in a "skip world": runs a decoder takes are not executed, every other run starts from the VU1
// registers and data memory it would see then (what changed between two runs, VIF unpacks, TOP/ITOP, is taken from the
// capture; what the runs wrote stays as the skip world left it). Compared: the packets the remaining runs send and
// the batches decoded for the skipped ones. Also counts what the skipped runs' packets carry (ADC, A+D registers).
namespace skipcheck
{
struct SentVertex { uint32_t xyz[4]; bool adc; uint32_t reg; float st[2]; float q; uint32_t rgba[4]; uint32_t fog; };
struct Packet { std::vector<SentVertex> v; std::vector<std::pair<uint32_t, uint64_t>> ad; uint32_t prims = 0; uint64_t prim = 0; };

Packet parse(const std::vector<uint8_t> &gif)
{
    Packet out;
    float st[2] = {}, q = 1.0f;
    uint32_t rgba[4] = {}, fog = 0;
    size_t off = 0;
    while (off + 4 <= gif.size())
    {
        uint32_t size = 0;
        std::memcpy(&size, gif.data() + off, 4);
        off += 4;
        const uint8_t *pk = gif.data() + off;
        size_t p = 0;
        while (p + 16 <= size)
        {
            uint64_t lo = 0, hi = 0;
            std::memcpy(&lo, pk + p, 8);
            std::memcpy(&hi, pk + p + 8, 8);
            p += 16;
            const uint32_t nloop = uint32_t(lo & 0x7FFF), nreg = uint32_t((lo >> 60) & 15) ? uint32_t((lo >> 60) & 15) : 16u;
            const uint32_t flg = uint32_t((lo >> 58) & 3);
            if ((lo >> 46) & 1) { ++out.prims; out.prim = (lo >> 47) & 0x7FF; }
            if (flg != 0)
            {
                p += flg == 1 ? ((nloop * nreg + 1) / 2) * 16 : nloop * 16;
                if ((lo >> 15) & 1) break;
                continue;
            }
            for (uint32_t l = 0; l < nloop; ++l)
                for (uint32_t r = 0; r < nreg && p + 16 <= size; ++r, p += 16)
                {
                    const uint32_t reg = uint32_t((hi >> (4 * r)) & 15);
                    uint32_t w[4];
                    std::memcpy(w, pk + p, 16);
                    if (reg == 0xE)
                    {
                        uint64_t d = 0, a = 0;
                        std::memcpy(&d, pk + p, 8);
                        std::memcpy(&a, pk + p + 8, 8);
                        out.ad.push_back({uint32_t(a & 0xFF), d});
                    }
                    else if (reg == 2) { std::memcpy(st, w, 8); std::memcpy(&q, &w[2], 4); }
                    else if (reg == 1) for (int k = 0; k < 4; ++k) rgba[k] = w[k] & 0xFF;
                    else if (reg == 0xA) fog = (w[3] >> 4) & 0xFF;
                    else if (reg == 4 || reg == 5 || reg == 0xC || reg == 0xD)
                    {
                        SentVertex v{};
                        std::memcpy(v.xyz, w, 16);
                        v.reg = reg;
                        v.adc = reg >= 0xC || ((w[3] >> 15) & 1) != 0;
                        std::memcpy(v.st, st, 8);
                        v.q = q;
                        std::memcpy(v.rgba, rgba, 16);
                        v.fog = (reg == 4 || reg == 0xC) ? (w[3] >> 4) & 0xFF : fog;
                        out.v.push_back(v);
                    }
                }
            if ((lo >> 15) & 1)
                break;
        }
        off += size;
    }
    return out;
}

// What the GS takes from a captured packet stream (<u32 size><packet>...): GIF tags and, per PACKED register, only
// the bits the GS uses (ST's w, the unused bits of RGBAQ, XYZF2 and FOG words are left out). Equal results: the GS
// draws the same.
std::vector<uint64_t> gsVisible(const std::vector<uint8_t> &gif)
{
    std::vector<uint64_t> out;
    size_t off = 0;
    while (off + 4 <= gif.size())
    {
        uint32_t size = 0;
        std::memcpy(&size, gif.data() + off, 4);
        off += 4;
        const uint8_t *pk = gif.data() + off;
        size_t p = 0;
        while (p + 16 <= size)
        {
            uint64_t lo = 0, hi = 0;
            std::memcpy(&lo, pk + p, 8);
            std::memcpy(&hi, pk + p + 8, 8);
            p += 16;
            out.push_back(lo);
            out.push_back(hi);
            const uint32_t nloop = uint32_t(lo & 0x7FFF), nreg = uint32_t((lo >> 60) & 15) ? uint32_t((lo >> 60) & 15) : 16u;
            const uint32_t flg = uint32_t((lo >> 58) & 3);
            if (flg != 0)
            {
                const size_t bytes = flg == 1 ? ((nloop * nreg + 1) / 2) * 16 : nloop * 16;
                for (size_t b = 0; b + 8 <= bytes && p + b + 8 <= size; b += 8)
                {
                    uint64_t w = 0;
                    std::memcpy(&w, pk + p + b, 8);
                    out.push_back(w);
                }
                p += bytes;
                if ((lo >> 15) & 1) break;
                continue;
            }
            for (uint32_t l = 0; l < nloop; ++l)
                for (uint32_t r = 0; r < nreg && p + 16 <= size; ++r, p += 16)
                {
                    const uint32_t reg = uint32_t((hi >> (4 * r)) & 15);
                    uint32_t w[4];
                    uint64_t d = 0, a = 0;
                    std::memcpy(w, pk + p, 16);
                    std::memcpy(&d, pk + p, 8);
                    std::memcpy(&a, pk + p + 8, 8);
                    switch (reg)
                    {
                    case 0x1: out.push_back((w[0] & 0xFF) | (w[1] & 0xFF) << 8 | (w[2] & 0xFF) << 16 | uint64_t(w[3] & 0xFF) << 24); break;
                    case 0x2: out.push_back(d); out.push_back(w[2]); break;
                    case 0x3: out.push_back((w[0] & 0x3FFF) | uint64_t(w[1] & 0x3FFF) << 16); break;
                    case 0x4: case 0xC:
                        out.push_back((w[0] & 0xFFFF) | (w[1] & 0xFFFF) << 16 | uint64_t((w[2] >> 4) & 0xFFFFFF) << 32);
                        out.push_back(((w[3] >> 4) & 0xFF) | (reg == 4 ? (w[3] >> 15) & 1 : 0) << 8);
                        break;
                    case 0x5: case 0xD:
                        out.push_back((w[0] & 0xFFFF) | (w[1] & 0xFFFF) << 16 | uint64_t(w[2]) << 32);
                        out.push_back(reg == 5 ? (w[3] >> 15) & 1 : 0);
                        break;
                    case 0xA: out.push_back((w[3] >> 4) & 0xFF); break;
                    case 0xE: out.push_back(d); out.push_back(a & 0xFF); break;
                    case 0xF: break;
                    default: out.push_back(d); break;   // PRIM, TEX0, CLAMP: the low 64 bits
                    }
                }
            if ((lo >> 15) & 1)
                break;
        }
        off += size;
    }
    return out;
}

bool sameBatch(const ps2x::native::Batch &a, const ps2x::native::Batch &b)
{
    if (a.vertices.size() != b.vertices.size() || std::memcmp(&a.camera, &b.camera, sizeof(a.camera)) != 0 ||
        std::memcmp(a.light, b.light, sizeof(a.light)) != 0 || std::memcmp(a.lightColor, b.lightColor, sizeof(a.lightColor)) != 0 ||
        std::memcmp(a.ambient, b.ambient, sizeof(a.ambient)) != 0 || std::memcmp(a.maxColor, b.maxColor, sizeof(a.maxColor)) != 0 ||
        std::memcmp(a.header, b.header, sizeof(a.header)) != 0)
        return false;
    for (size_t i = 0; i < a.vertices.size(); ++i)
    {
        const auto &x = a.vertices[i], &y = b.vertices[i];
        if (std::memcmp(x.pos, y.pos, sizeof(x.pos)) || std::memcmp(x.normal, y.normal, sizeof(x.normal)) ||
            std::memcmp(x.uv, y.uv, sizeof(x.uv)) || std::memcmp(x.color, y.color, sizeof(x.color)) || x.noKick != y.noKick)
            return false;
    }
    return true;
}

// The registers a run can read (vf, vi, acc, q, p, i, r, mac, clip, status), as byte ranges of a state.
std::vector<std::pair<uint8_t *, size_t>> registers(VU1State &s)
{
    std::vector<std::pair<uint8_t *, size_t>> out;
    for (int r = 0; r < 32; ++r) out.push_back({reinterpret_cast<uint8_t *>(s.vf[r]), 16});
    for (int r = 0; r < 16; ++r) out.push_back({reinterpret_cast<uint8_t *>(&s.vi[r]), 4});
    out.push_back({reinterpret_cast<uint8_t *>(s.acc), 16});
    for (float *f : {&s.q, &s.p, &s.i}) out.push_back({reinterpret_cast<uint8_t *>(f), 4});
    for (uint32_t *u : {&s.r, &s.mac, &s.clip, &s.status}) out.push_back({reinterpret_cast<uint8_t *>(u), 4});
    return out;
}
std::string registerName(size_t r)
{
    if (r < 32) return "vf" + std::to_string(r);
    if (r < 48) return "vi" + std::to_string(r - 32);
    const char *rest[] = {"acc", "q", "p", "i", "r", "mac", "clip", "status"};
    return rest[r - 48];
}

// qword ranges where two data images differ, as "a-b" (qword addresses)
std::string differingRanges(const std::vector<uint8_t> &x, const std::vector<uint8_t> &y)
{
    std::string out;
    int start = -1;
    for (int q = 0; q <= 1024; ++q)
    {
        const bool d = q < 1024 && std::memcmp(&x[size_t(q) * 16], &y[size_t(q) * 16], 16) != 0;
        if (d && start < 0) start = q;
        if (!d && start >= 0)
        {
            char w[24];
            std::snprintf(w, sizeof(w), " %03x-%03x", start, q - 1);
            out += w;
            start = -1;
        }
    }
    return out;
}

void run(const std::string &prefix, int count)
{
    using ps2x::native::Kind;
    PS2Runtime rt;
    require(rt.memory().initialize(), "memory init");
    auto &vu = rt.vu1();
    uint8_t *data = rt.memory().getVU1Data();
    double lastExecNs = 0, execNs[5] = {}, decodeNs[4] = {};
    long execRuns[5] = {};
    const auto exec = [&](const std::vector<uint8_t> &code, const uint8_t *in, const VU1State &st, std::vector<uint8_t> &gif,
                          std::vector<uint8_t> &outData, VU1State &outState) {
        if (std::memcmp(rt.memory().getVU1Code(), code.data(), 16384) != 0)
        {
            std::memcpy(rt.memory().getVU1Code(), code.data(), 16384);
            rt.memory().write8(0x11008000u, code[0]);   // a new code generation: no translation cached for the old image
        }
        std::memcpy(data, in, 16384);
        vu.state() = st;
        gif.clear();
        vl::LiftAccess::captureGifForTest(vu, &gif);
        const auto t0 = std::chrono::steady_clock::now();
        vu.execute(rt.memory().getVU1Code(), 16384, data, 16384, rt.gs(), &rt.memory(), st.pc, st.top, st.itop, 2000000);
        lastExecNs = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
        vl::LiftAccess::captureGifForTest(vu, nullptr);
        outData.assign(data, data + 16384);
        outState = vu.state();
    };
    std::vector<uint8_t> realEndData, simData, simEndData, gifReal, gifSim;
    VU1State realEnd{}, sim{}, simEnd{};
    bool havePrev = false;
    long runs = 0, skipped[4] = {}, executed = 0, packetsSame = 0, packetsDiffer = 0, batchesSame = 0, batchesDiffer = 0;
    long stateDiffers = 0, exactBytes = 0;
    std::map<std::string, long> differByProgram, regGiven, programs, culprits, batchCulprits;
    const bool direct = std::getenv("PS2X_SKIPCHECK_DIRECT") != nullptr;
    long vertices[4] = {}, adc[4] = {}, adcNoKick[4] = {}, adcOther[4] = {}, noKickDrawn[4] = {}, empty[4] = {};
    int dumped[4] = {};
    struct { long runs = 0, failed = 0, countDiffers = 0, tagsSame = 0, clipSame = 0, vertices = 0, stSame = 0, rgbExact = 0, alphaSame = 0,
             xyExact = 0, fogAdcSame = 0, zWorst = 0; int rgbWorst = 0, xyWorst = 0; } build;
    long triDrawn[4] = {}, triDrawnNotInFront[4] = {}, triCulled[4] = {}, triBehind[4] = {}, triOffScreen[4] = {}, triOnScreen[4] = {},
         triAcrossNear[4] = {};
    std::map<std::string, long> adRegs;
    // Issue 139 (PS2X_SKIPCHECK_REPLACED=<game folder>,<stage file entry>): skip only what the game skips with STAGE
    // OBJECTS / STAGE GROUND FULL: object runs whose key is one of the stage file's models', and block ground patches
    // (layouts 3, 4); characters and everything else run. A skipped ground patch sends its header's
    // A+D writes (the decoder's skip info): compared with the registers its packet leaves.
    std::set<uint64_t> replacedKeys;
    const bool replaced = std::getenv("PS2X_SKIPCHECK_REPLACED") != nullptr;
    if (replaced)
    {
        const std::string arg = std::getenv("PS2X_SKIPCHECK_REPLACED");
        const size_t comma = arg.rfind(',');
        require(comma != std::string::npos, "PS2X_SKIPCHECK_REPLACED=<game folder>,<entry>");
        std::vector<uint8_t> file;
        dw5xl::stage_objects::Objects objs;
        require(dw5xl::stage_objects::readEntry(arg.substr(0, comma), std::atoi(arg.c_str() + comma + 1), file) &&
                    dw5xl::stage_objects::parse(file.data(), file.size(), objs), "stage file");
        for (const auto &m : objs.models)
            for (int l = 0; l < 2; ++l)
                for (uint64_t k : m.levels[l].runKeys) replacedKeys.insert(k);
        dw5xl::native_decoders::install();
    }
    bool groundPass = false, gridKept = false;
    long groundAdSame = 0, groundAdDiffer = 0, groundAdNone = 0, keptGrid = 0, objectsNotStage = 0;
    int shown = 0;
    const int maxShown = std::getenv("PS2X_SKIPCHECK_SHOW") ? std::atoi(std::getenv("PS2X_SKIPCHECK_SHOW")) : 10;
    // a bundle (<prefix> ending in .bundle: the F11 scene capture's one file) or one file per run
    const bool bundle = prefix.size() > 7 && prefix.compare(prefix.size() - 7, 7, ".bundle") == 0;
    std::ifstream bundleFile;
    if (bundle) bundleFile.open(prefix, std::ios::binary);
    std::vector<uint8_t> code;
    for (int capture = 0; capture < count; ++capture)
    {
        std::vector<uint8_t> image, stateBytes;
        if (bundle)
        {
            // "VUR1", u32 index, u64 field, u8 idle, u8 code included, u16 0, u32 code/data/state sizes, then the parts
            char head[32];
            if (!bundleFile.read(head, sizeof(head)) || std::memcmp(head, "VUR1", 4) != 0) break;
            uint32_t sizes[3];
            std::memcpy(sizes, head + 20, 12);
            if (head[17]) { code.resize(sizes[0]); bundleFile.read(reinterpret_cast<char *>(code.data()), sizes[0]); }
            image.resize(sizes[1]);
            stateBytes.resize(sizes[2]);
            bundleFile.read(reinterpret_cast<char *>(image.data()), sizes[1]);
            if (!bundleFile.read(reinterpret_cast<char *>(stateBytes.data()), sizes[2])) break;
        }
        else
        {
            const std::string stem = prefix + "." + std::to_string(capture);
            try
            {
                code = loadFile(stem + ".code");
                image = loadFile(stem + ".data");
                stateBytes = loadFile(stem + ".state");
            }
            catch (const std::exception &)
            {
                break;
            }
        }
        require(code.size() == 16384 && image.size() == 16384 && stateBytes.size() == sizeof(VU1State), "capture files");
        VU1State initial{};
        std::memcpy(&initial, stateBytes.data(), sizeof(initial));
        ++runs;
        // the skip world's inputs: what changed between the game's runs comes from the capture, the rest from the skip
        // world's last state
        if (!havePrev)
        {
            simData = image;
            sim = initial;
        }
        else
        {
            // a quadword the VIF wrote may keep some bytes the game's last run left (equal there by chance): a quadword
            // with any changed byte is taken whole (issue 139: byte by byte, such bytes kept the skip world's value)
            static const bool byBytes = std::getenv("PS2X_SKIPCHECK_BYTES") != nullptr;
            for (size_t q = 0; q < 16384; q += 16)
                if (std::memcmp(&image[q], &realEndData[q], 16) != 0)
                {
                    if (byBytes) { for (size_t a = q; a < q + 16; ++a) if (image[a] != realEndData[a]) simData[a] = image[a]; }
                    else std::memcpy(&simData[q], &image[q], 16);
                }
            VU1State next = initial, capCopy = initial, endCopy = realEnd, simCopy = simEnd;
            auto cap = registers(capCopy), end = registers(endCopy), s = registers(simCopy), n = registers(next);
            for (size_t r = 0; r < cap.size(); ++r)
                if (std::memcmp(cap[r].first, end[r].first, cap[r].second) == 0)   // not changed between the runs
                    std::memcpy(n[r].first, s[r].first, cap[r].second);
            sim = next;
        }
        const bool havePrevTrace = havePrev;
        const std::vector<uint8_t> prevEndTrace = havePrev ? realEndData : std::vector<uint8_t>();
        exec(code, image.data(), initial, gifReal, realEndData, realEnd);   // the game's run
        havePrev = true;
        Kind kind{};
        bool mine = false, groundRun = false;
        if (ps2x::native::isCharacterProgram(code.data(), initial.pc, uint64_t(capture) + 1u)) { kind = Kind::Character; mine = !replaced; }
        else if (ps2x::native::isWorldProgram(code.data(), initial.pc, uint64_t(capture) + 1u, kind)) mine = true;
        else if (replaced && ps2x::native::isGroundPatchProgram(code.data(), initial.pc, uint64_t(capture) + 1u, kind))
        {
            groundRun = true;
            ps2x::native::Kind k2{};
            const ps2x::native::ProgramDecoder *dec = ps2x::native::findProgramDecoder(code.data(), initial.pc, uint64_t(capture) + 1u, k2);
            ps2x::native::SkipInfo info;
            if (!groundPass) gridKept = false;   // a new ground pass
            groundPass = true;
            if (dec && dec->skipInfo && dec->skipInfo(image.data(), initial, kind, info))
            {
                if (info.groundLayout == 1 || info.groundLayout == 2) { gridKept = true; ++keptGrid; }   // grid patches run
                else
                {
                    mine = true;
                    // the registers the game's packet leaves (last value per A+D address) against the skip's writes
                    std::vector<uint8_t> g, d2;
                    VU1State s2{};
                    exec(code, image.data(), initial, g, d2, s2);
                    std::map<uint32_t, uint64_t> game, ours;
                    for (const auto &a : parse(g).ad) game[a.first] = a.second;
                    for (uint32_t i = 0; i < info.adCount; ++i) ours[uint32_t(info.ad[i][1] & 0xFF)] = info.ad[i][0];
                    (game == ours ? groundAdSame : groundAdDiffer)++;
                }
            }
            else ++groundAdNone;
        }
        if (!groundRun) groundPass = false;
        {   // PS2X_SKIPCHECK_REPLACED_ONLY=objects|ground: skip only that part
            static const char *only = std::getenv("PS2X_SKIPCHECK_REPLACED_ONLY");
            if (replaced && only && std::string(only) == (groundRun ? "objects" : "ground")) mine = false;
        }
        if (replaced && mine && !groundRun)
        {
            ps2x::native::Batch probe;
            const bool object = kind == Kind::Prop || kind == Kind::Building;
            mine = object && ps2x::native::decodeWorldBatch(image.data(), initial, kind, probe) && replacedKeys.count(probe.modelKey) != 0;
            if (!mine && object) ++objectsNotStage;
        }
        const auto decode = [&](const uint8_t *d, const VU1State &st, ps2x::native::Batch &b) {
            return kind == Kind::Character ? ps2x::native::decodeCharacterBatch(d, st, b)
                   : groundRun             ? ps2x::native::decodeGroundPatchBatch(d, st, kind, b)
                                           : ps2x::native::decodeWorldBatch(d, st, kind, b);
        };
        char name[32];
        std::snprintf(name, sizeof(name), "pc %04x%s", initial.pc, mine ? " (decoded kind)" : "");
        ++programs[name];
        if (std::getenv("PS2X_SKIPCHECK_TRACE"))
            std::cout << "trace " << capture << " " << name << " top " << std::hex << initial.top << " itop " << initial.itop << std::dec
                      << " vif-changed" << (havePrevTrace ? differingRanges(image, prevEndTrace) : std::string(" (first)"))
                      << " | wrote" << differingRanges(realEndData, image) << "\n";
        execNs[mine ? int(kind) & 3 : 4] += lastExecNs;
        ++execRuns[mine ? int(kind) & 3 : 4];
        ps2x::native::Batch real;
        const auto d0 = std::chrono::steady_clock::now();
        const bool decodedRun = mine && decode(image.data(), initial, real);
        if (mine) decodeNs[int(kind) & 3] += std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - d0).count();
        if (decodedRun)
        {
            const int k = int(kind) & 3;
            ++skipped[k];
            ps2x::native::Batch inSkip;
            const bool ok = decode(simData.data(), sim, inSkip) && sameBatch(real, inSkip);
            (ok ? batchesSame : batchesDiffer)++;
            if (!ok && shown++ < maxShown)
                std::cout << "run " << capture << " (" << name << ", top " << std::hex << initial.top << std::dec
                          << "): batch differs in the skip world; data differs at" << differingRanges(image, simData) << "\n";
            if (!ok)
            {
                VU1State x = initial, y = sim;
                auto a = registers(x), b = registers(y);
                std::string culprit;
                for (size_t r = 0; r < a.size(); ++r)
                {
                    if (std::memcmp(a[r].first, b[r].first, a[r].second) == 0) continue;
                    VU1State t = sim;
                    auto tr = registers(t);
                    std::memcpy(tr[r].first, a[r].first, a[r].second);
                    ps2x::native::Batch b2;
                    if (decode(simData.data(), t, b2) && sameBatch(real, b2)) culprit += registerName(r) + " ";
                }
                ps2x::native::Batch b3;
                if (culprit.empty()) culprit = decode(image.data(), sim, b3) && sameBatch(real, b3) ? "data " : "other ";
                ++batchCulprits[std::string(name) + ": " + culprit];
            }
            simEnd = sim;   // not executed: the skip world keeps its state, except the CLIP register a builder sets
            if (kind == Kind::Character)
            {
                std::vector<uint8_t> built;
                uint32_t clipB = sim.clip;
                if (ps2x::native::buildCharacterPacket(simData.data(), sim, built, clipB)) simEnd.clip = clipB;
                // the builder against the program, from the game's inputs
                uint32_t clipG = initial.clip;
                if (!ps2x::native::buildCharacterPacket(image.data(), initial, built, clipG)) ++build.failed;
                else
                {
                    std::vector<uint8_t> framed(4);
                    const uint32_t size = uint32_t(built.size());
                    std::memcpy(framed.data(), &size, 4);
                    framed.insert(framed.end(), built.begin(), built.end());
                    const Packet a = parse(gifReal), b = parse(framed);
                    ++build.runs;
                    build.clipSame += clipG == realEnd.clip;
                    build.tagsSame += a.ad == b.ad && a.prim == b.prim && a.prims == b.prims;
                    if (a.v.size() != b.v.size()) ++build.countDiffers;
                    else
                        for (size_t i = 0; i < a.v.size(); ++i)
                        {
                            const auto &x = a.v[i], &y = b.v[i];
                            ++build.vertices;
                            build.stSame += std::memcmp(x.st, y.st, 8) == 0 && x.q == y.q;
                            int dc = 0;
                            for (int ch = 0; ch < 3; ++ch) dc = std::max(dc, std::abs(int(x.rgba[ch]) - int(y.rgba[ch])));
                            build.rgbWorst = std::max(build.rgbWorst, dc);
                            build.rgbExact += dc == 0;
                            build.alphaSame += x.rgba[3] == y.rgba[3];
                            const auto d16 = [](uint32_t p, uint32_t q) { return std::abs(int(int16_t(p & 0xFFFF)) - int(int16_t(q & 0xFFFF))); };
                            const int dxy = std::max(d16(x.xyz[0], y.xyz[0]), d16(x.xyz[1], y.xyz[1]));
                            build.xyWorst = std::max(build.xyWorst, dxy);
                            build.xyExact += dxy == 0;
                            const long dz = std::labs(long((x.xyz[2] >> 4) & 0xFFFFFF) - long((y.xyz[2] >> 4) & 0xFFFFFF));
                            build.zWorst = std::max(build.zWorst, dz);
                            build.fogAdcSame += x.fog == y.fog && x.adc == y.adc;
                        }
                }
            }
            const Packet pk = parse(gifReal);
            if (pk.v.empty()) ++empty[k];
            for (const auto &a : pk.ad)
            {
                char reg[24];
                std::snprintf(reg, sizeof(reg), "%s 0x%02x", k == 0 ? "char" : k == 1 ? "terrain" : k == 2 ? "building" : "prop", a.first);
                ++adRegs[reg];
            }
            if (std::getenv("PS2X_SKIPCHECK_DUMP") && dumped[k] < 2 && pk.v.size() == real.vertices.size())
            {
                ++dumped[k];
                std::cout << "run " << capture << " kind " << k << " prim " << std::hex << pk.prim << std::dec << " A+D";
                for (const auto &a : pk.ad) std::cout << " " << std::hex << a.first << "=" << a.second << std::dec;
                std::cout << "\n";
                for (size_t i = 0; i < std::min<size_t>(pk.v.size(), 8); ++i)
                {
                    const auto &m = real.vertices[i];
                    const auto &v = pk.v[i];
                    std::cout << "  v" << i << " pos " << m.pos[0] << "," << m.pos[1] << "," << m.pos[2] << " uv " << m.uv[0] << ","
                              << m.uv[1] << " noKick " << m.noKick << " | xy " << (v.xyz[0] & 0xFFFF) / 16.0 << "," << (v.xyz[1] & 0xFFFF) / 16.0
                              << " z " << v.xyz[2] << " adc " << v.adc << " st " << v.st[0] << "," << v.st[1] << " q " << v.q << " rgba "
                              << v.rgba[0] << "," << v.rgba[1] << "," << v.rgba[2] << "," << v.rgba[3] << " fog " << v.fog << "\n";
                }
            }
            for (size_t i = 0; i < pk.v.size(); ++i)
            {
                ++vertices[k];
                const bool nk = i < real.vertices.size() && real.vertices[i].noKick;
                if (pk.v[i].adc) { ++adc[k]; (nk ? adcNoKick[k] : adcOther[k])++; }
                else if (nk) ++noKickDrawn[k];
            }
            // Milestone 2: the triangles the program leaves out (ADC on the vertex that would draw them), seen from the
            // decoded mesh: behind the camera, off screen, or on screen (a renderer drawing every triangle of the mesh
            // would show those). Screen: the camera's centre +-320 x +-128 pixels (a little more than the 640x224 field).
            if (pk.v.size() == real.vertices.size())
            {
                const uint32_t type = uint32_t(pk.prim & 7);
                const auto &cam = real.camera;
                for (size_t i = 2; i < pk.v.size(); ++i)
                {
                    if (type == 3 && i % 3 != 2) continue;   // a triangle list draws at every third vertex
                    const size_t a = type == 5 ? 0 : i - 2, b = i - 1;
                    if (k == 0 && (real.vertices[i].noKick || real.vertices[b].noKick)) continue;   // across two strips
                    const ps2x::native::Vertex *t[3] = {&real.vertices[a], &real.vertices[b], &real.vertices[i]};
                    int inFront = 0;
                    double lo[2] = {1e30, 1e30}, hi[2] = {-1e30, -1e30};
                    for (const auto *v : t)
                    {
                        if (v->pos[2] > 1.0f)
                        {
                            ++inFront;
                            const double x = cam.fx * v->pos[0] / v->pos[2] + cam.cx, y = cam.fy * v->pos[1] / v->pos[2] + cam.cy;
                            lo[0] = std::min(lo[0], x); hi[0] = std::max(hi[0], x);
                            lo[1] = std::min(lo[1], y); hi[1] = std::max(hi[1], y);
                        }
                    }
                    const bool onScreen = inFront > 0 && hi[0] >= cam.cx - 320 && lo[0] <= cam.cx + 320 && hi[1] >= cam.cy - 128 &&
                                          lo[1] <= cam.cy + 128;
                    if (!pk.v[i].adc)
                    {
                        ++triDrawn[k];
                        if (inFront < 3) ++triDrawnNotInFront[k];
                        continue;
                    }
                    ++triCulled[k];
                    if (inFront == 0) ++triBehind[k];
                    else if (!onScreen) ++triOffScreen[k];
                    else if (inFront == 3) ++triOnScreen[k];
                    else ++triAcrossNear[k];
                }
            }
        }
        else
        {
            ++executed;
            VU1State st{};
            exec(code, simData.data(), sim, gifSim, simEndData, st);
            const bool same = gsVisible(gifSim) == gsVisible(gifReal);
            exactBytes += gifSim == gifReal;
            (same ? packetsSame : packetsDiffer)++;
            if (!same)
            {
                ++differByProgram[name];
                {
                    const auto va = gsVisible(gifReal), vb = gsVisible(gifSim);
                    for (size_t w = 0; w < std::min(va.size(), vb.size()); ++w)
                        if (va[w] != vb[w])
                        {
                            if (shown < maxShown)
                                std::cout << "  first GS-visible difference at word " << w << " of " << va.size() << ": " << std::hex << va[w]
                                          << " vs " << vb[w] << std::dec << "\n";
                            if (shown < maxShown)   // issue 139: which A+D registers differ
                            {
                                const Packet pa = parse(gifReal), pb = parse(gifSim);
                                for (size_t i = 0; i < std::min(pa.ad.size(), pb.ad.size()); ++i)
                                    if (pa.ad[i] != pb.ad[i])
                                        std::cout << "    A+D " << std::hex << pa.ad[i].first << ": " << pa.ad[i].second << " vs " << pb.ad[i].first
                                                  << ": " << pb.ad[i].second << std::dec << "\n";
                            }
                            break;
                        }
                }
                VU1State x = initial, y = sim;
                auto a = registers(x), b = registers(y);
                for (size_t r = 0; r < a.size(); ++r)
                    if (std::memcmp(a[r].first, b[r].first, a[r].second) != 0) ++regGiven[registerName(r)];
                long bytes = 0;
                for (size_t q = 0; q < 16384; ++q) bytes += image[q] != simData[q];
                if (shown++ < maxShown)
                    std::cout << "run " << capture << " (" << name << "): packet differs (" << gifReal.size() << " vs " << gifSim.size()
                              << " bytes); data bytes different at its start " << bytes << " (top " << std::hex << initial.top << std::dec << "):"
                              << differingRanges(image, simData) << "\n";
                // which input makes the difference: one register at a time as in the game, then all registers, then the
                // data (each differing quadword alone)
                std::vector<uint8_t> g2, d2;
                VU1State s2{};
                std::string culprit;
                for (size_t r = 0; r < a.size(); ++r)
                {
                    if (std::memcmp(a[r].first, b[r].first, a[r].second) == 0) continue;
                    VU1State t = sim;
                    auto tr = registers(t);
                    std::memcpy(tr[r].first, a[r].first, a[r].second);
                    exec(code, simData.data(), t, g2, d2, s2);
                    if (gsVisible(g2) == gsVisible(gifReal)) culprit += registerName(r) + " ";
                }
                if (culprit.empty())
                {
                    exec(code, simData.data(), initial, g2, d2, s2);
                    if (gsVisible(g2) == gsVisible(gifReal)) culprit = "registers together ";
                    else
                    {
                        exec(code, image.data(), sim, g2, d2, s2);
                        if (gsVisible(g2) == gsVisible(gifReal))
                        {
                            // the fewest quadwords that must hold the game's values: start from all of them, put each back to
                            // the skip world's value while the packet stays the game's
                            culprit = "data:";
                            std::vector<uint8_t> t = image;
                            for (uint32_t qa = 0; qa < 1024; ++qa)
                            {
                                if (std::memcmp(&image[qa * 16], &simData[qa * 16], 16) == 0) continue;
                                std::memcpy(&t[qa * 16], &simData[qa * 16], 16);
                                exec(code, t.data(), sim, g2, d2, s2);
                                if (gsVisible(g2) != gsVisible(gifReal))
                                {
                                    std::memcpy(&t[qa * 16], &image[qa * 16], 16);   // needed
                                    char w[16];
                                    std::snprintf(w, sizeof(w), " %03x", qa);
                                    culprit += w;
                                }
                            }
                            culprit += " ";
                        }
                        else culprit = "registers and data ";
                    }
                }
                ++culprits[std::string(name) + ": " + culprit];
            }
            if (direct)
            {
                // only the skipped runs since the last executed one count: back to the game's state
                simData = realEndData;
                simEnd = realEnd;
            }
            else
            {
                simData = simEndData;
                simEnd = st;
            }
        }
        VU1State x = realEnd, y = simEnd;
        auto a = registers(x), b = registers(y);
        for (size_t r = 0; r < a.size(); ++r)
            if (std::memcmp(a[r].first, b[r].first, a[r].second) != 0) { ++stateDiffers; break; }
    }
    std::cout << "skipcheck: " << runs << " runs; skipped (decoded) characters/terrain/"
              << "buildings/props " << skipped[0] << "/" << skipped[1] << "/" << skipped[2] << "/" << skipped[3] << ", executed " << executed << "\n";
    for (const auto &p : programs) std::cout << "    " << p.first << ": " << p.second << " runs\n";
    std::cout << "  executed runs: packets as in the game (what the GS uses) " << packetsSame << ", different " << packetsDiffer
              << "; byte for byte the same " << exactBytes << "\n";
    for (const auto &d : differByProgram) std::cout << "    different: " << d.first << " x" << d.second << "\n";
    for (const auto &d : regGiven) std::cout << "    ... register given differently: " << d.first << " x" << d.second << "\n";
    for (const auto &d : culprits) std::cout << "    made the same by the game's " << d.first << " x" << d.second << "\n";
    std::cout << "  skipped runs: batches decoded as in the game " << batchesSame << ", different " << batchesDiffer << "\n";
    for (const auto &d : batchCulprits) std::cout << "    batch made the same by the game's " << d.first << " x" << d.second << "\n";
    std::cout << "  runs after which the skip world's registers differ from the game's: " << stateDiffers << "\n";
    const char *kn[4] = {"characters", "terrain", "buildings", "props"};
    for (int k = 0; k < 4; ++k)
        std::cout << "  " << kn[k] << ": " << vertices[k] << " vertices sent, ADC (not drawn) " << adc[k] << " (strip starts "
                  << adcNoKick[k] << ", others " << adcOther[k] << "), strip starts drawn " << noKickDrawn[k] << ", runs with no vertex "
                  << empty[k] << "\n";
    for (int k = 0; k < 4; ++k)
        std::cout << "  " << kn[k] << " triangles: drawn " << triDrawn[k] << " (not all in front of the camera " << triDrawnNotInFront[k]
                  << "), left out " << triCulled[k] << ": behind the camera " << triBehind[k] << ", off screen " << triOffScreen[k]
                  << ", on screen and in front " << triOnScreen[k] << ", across the camera plane with a part on screen " << triAcrossNear[k] << "\n";
    for (const auto &a : adRegs) std::cout << "    A+D " << a.first << " x" << a.second << "\n";
    std::cout << "  character builder against the program: " << build.runs << " runs (" << build.failed << " not built, "
              << build.countDiffers << " other vertex count), GIF tags and A+D the same " << build.tagsSame << ", CLIP left the same "
              << build.clipSame << "; " << build.vertices << " vertices: ST/Q the same " << build.stSame << ", RGB exact "
              << build.rgbExact << " (worst " << build.rgbWorst << "), alpha the same " << build.alphaSame << ", X/Y exact "
              << build.xyExact << " (worst " << build.xyWorst << "/16 px), Z worst " << build.zWorst << ", fog and ADC the same "
              << build.fogAdcSame << "\n";
    // timing on this machine (one thread, as the VU1 worker): the program run (lifted fast code) and the decode
    for (int k = 0; k < 5; ++k)
        std::cout << "  time " << (k < 4 ? kn[k] : "other programs") << ": runs " << execRuns[k] << ", program " << (execRuns[k] ? execNs[k] / execRuns[k] : 0)
                  << " ns/run" << (k < 4 ? ", decode " + std::to_string(execRuns[k] ? decodeNs[k] / execRuns[k] : 0) + " ns/run" : std::string()) << "\n";
    if (replaced)
        std::cout << "  replaced (issue 139): object runs of other models (run) " << objectsNotStage << ", grid patches (run) "
                  << keptGrid << ", skipped ground patches whose A+D writes leave the registers as their packet " << groundAdSame
                  << ", not " << groundAdDiffer << ", no skip info " << groundAdNone << "\n";
    std::cout << ((packetsDiffer == 0 && batchesDiffer == 0 && groundAdDiffer == 0) ? "SAME" : "DIFFERENT")
              << " (the remaining runs' packets and the skipped runs' batches as in the game)\n";
}
} // namespace skipcheck

// Issue 018: replays one saved run (PS2X_VU1_VERIFY_DUMP or PS2X_VU1_RUN_CAPTURE files) through the native code
// and the interpreter and compares registers, flags, VU memory and the cycle count. Returns false on a difference.
bool replayCaptured(const std::string &stem)
{
    const auto code = loadFile(stem + ".code"), image = loadFile(stem + ".data"), stateBytes = loadFile(stem + ".state");
    require(code.size() == 16384 && image.size() == 16384 && stateBytes.size() == sizeof(VU1State), "capture files");
    VU1State initial{};
    std::memcpy(&initial, stateBytes.data(), sizeof(initial));
    std::vector<uint8_t> endData[2];
    VU1State endState[2]{};
    for (int lifted : {1, 0})
    {
        PS2Runtime rt;
        require(rt.memory().initialize(), "replay memory init");
        std::memcpy(rt.memory().getVU1Code(), code.data(), 16384);
        uint8_t *data = rt.memory().getVU1Data();
        std::memcpy(data, image.data(), 16384);
        auto &vu = rt.vu1();
        vl::setEnabledOverride(lifted);
        vu.state() = initial;
        vu.execute(rt.memory().getVU1Code(), 16384, data, 16384, rt.gs(), &rt.memory(), initial.pc, initial.top, initial.itop, 100000);
        vl::setEnabledOverride(-1);
        endState[lifted] = vu.state();
        endData[lifted].assign(data, data + 16384);
    }
    const VU1State &a = endState[1], &b = endState[0];
    const bool same = std::memcmp(a.vf, b.vf, sizeof(a.vf)) == 0 && std::memcmp(a.vi, b.vi, sizeof(a.vi)) == 0 &&
                      a.mac == b.mac && a.status == b.status && a.clip == b.clip && a.pc == b.pc &&
                      endData[0] == endData[1] && a.cycles == b.cycles;
    std::cout << stem << ": native cycles " << (a.cycles - initial.cycles) << ", interpreter "
              << (b.cycles - initial.cycles) << (same ? " (identical)" : " (DIFFERENT)") << "\n";
    return same;
}

// Issue 129 step 0: every VU1 program of a capture (an F11 .bundle or one file per run), grouped by entry and a hash
// of its code (FNV-1a over 0x300 bytes from the entry): runs, vertices sent, which decoder knows it (character,
// weapon, terrain, building, prop, none) and the TEX0 values (TBP0, PSM) its own GIF output sets; each program's code
// image is written once to <outdir>/prog-<pc>-<hash>.code (game data: local only) for reading its microcode.
void programCensus(const std::string &prefix, int count, const std::string &outdir)
{
    const bool bundle = prefix.size() > 7 && prefix.compare(prefix.size() - 7, 7, ".bundle") == 0;
    std::ifstream bundleFile;
    if (bundle) bundleFile.open(prefix, std::ios::binary);
    std::vector<uint8_t> code;
    struct Program { uint32_t pc = 0; uint64_t hash = 0; std::string known; long runs = 0, vertices = 0, gifBytes = 0; std::map<uint64_t, long> tex0; };
    std::map<std::pair<uint32_t, uint64_t>, Program> programs;
    int total = 0;
    for (int capture = 0; capture < count; ++capture)
    {
        std::vector<uint8_t> image, stateBytes;
        if (bundle)
        {
            char head[32];
            if (!bundleFile.read(head, sizeof(head)) || std::memcmp(head, "VUR1", 4) != 0) break;
            uint32_t sizes[3];
            std::memcpy(sizes, head + 20, 12);
            if (head[17]) { code.resize(sizes[0]); bundleFile.read(reinterpret_cast<char *>(code.data()), sizes[0]); }
            image.resize(sizes[1]);
            stateBytes.resize(sizes[2]);
            bundleFile.read(reinterpret_cast<char *>(image.data()), sizes[1]);
            if (!bundleFile.read(reinterpret_cast<char *>(stateBytes.data()), sizes[2])) break;
        }
        else
        {
            const std::string stem = prefix + "." + std::to_string(capture);
            try { code = loadFile(stem + ".code"); image = loadFile(stem + ".data"); stateBytes = loadFile(stem + ".state"); }
            catch (const std::exception &) { break; }
        }
        require(code.size() == 16384 && image.size() == 16384 && stateBytes.size() == sizeof(VU1State), "capture files");
        VU1State initial{};
        std::memcpy(&initial, stateBytes.data(), sizeof(initial));
        ++total;
        const uint32_t pc = initial.pc & 0x3FF8u;
        uint64_t h = 1469598103934665603ull;
        for (uint32_t i = 0; i < 0x300u && pc * 8u / 8u + i < 16384u; ++i)
            h = (h ^ code[(pc + i) & 0x3FFFu]) * 1099511628211ull;
        Program &pr = programs[{initial.pc, h}];
        if (pr.runs++ == 0)
        {
            pr.pc = initial.pc;
            pr.hash = h;
            ps2x::native::Kind kind{};
            const uint64_t gen = uint64_t(capture) + 1u;
            pr.known = ps2x::native::isCharacterProgram(code.data(), initial.pc, gen) ? "character"
                       : ps2x::native::isWeaponProgram(code.data(), initial.pc, gen) ? "weapon"
                       : ps2x::native::isWorldProgram(code.data(), initial.pc, gen, kind)
                           ? (kind == ps2x::native::Kind::Terrain ? "terrain" : kind == ps2x::native::Kind::Building ? "building" : "prop")
                           : "-";
            char name[96];
            std::snprintf(name, sizeof(name), "/prog-%04x-%016llx.code", initial.pc, (unsigned long long)h);
            std::ofstream(outdir + name, std::ios::binary).write(reinterpret_cast<const char *>(code.data()), 16384);
        }
        PS2Runtime rt;
        require(rt.memory().initialize(), "memory init");
        std::memcpy(rt.memory().getVU1Code(), code.data(), 16384);
        uint8_t *data = rt.memory().getVU1Data();
        std::memcpy(data, image.data(), 16384);
        std::vector<uint8_t> gif;
        auto &vu = rt.vu1();
        vu.state() = initial;
        vl::LiftAccess::captureGifForTest(vu, &gif);
        vu.execute(rt.memory().getVU1Code(), 16384, data, 16384, rt.gs(), &rt.memory(), initial.pc, initial.top, initial.itop, 100000);
        vl::LiftAccess::captureGifForTest(vu, nullptr);
        pr.gifBytes += long(gif.size());
        size_t off = 0;
        while (off + 4 <= gif.size())
        {
            uint32_t size = 0;
            std::memcpy(&size, gif.data() + off, 4);
            off += 4;
            const uint8_t *pk = gif.data() + off;
            size_t p = 0;
            while (p + 16 <= size)
            {
                uint64_t lo = 0, hi = 0;
                std::memcpy(&lo, pk + p, 8);
                std::memcpy(&hi, pk + p + 8, 8);
                p += 16;
                const uint32_t nloop = uint32_t(lo & 0x7FFF), nreg = uint32_t((lo >> 60) & 15) ? uint32_t((lo >> 60) & 15) : 16u;
                const uint32_t flg = uint32_t((lo >> 58) & 3);
                if (flg != 0)
                {
                    p += flg == 1 ? ((nloop * nreg + 1) / 2) * 16 : nloop * 16;
                    if ((lo >> 15) & 1) break;
                    continue;
                }
                for (uint32_t l = 0; l < nloop; ++l)
                    for (uint32_t r = 0; r < nreg; ++r, p += 16)
                    {
                        if (p + 16 > size) break;
                        const uint32_t reg = uint32_t((hi >> (4 * r)) & 15);
                        uint64_t d0 = 0, d1 = 0;
                        std::memcpy(&d0, pk + p, 8);
                        std::memcpy(&d1, pk + p + 8, 8);
                        if (reg == 4 || reg == 0xC || reg == 5 || reg == 0xD)
                            ++pr.vertices;
                        else if (reg == 6 || reg == 7)
                            ++pr.tex0[d0 & ((1ull << 34) - 1)];   // TBP0, TBW, PSM, TW, TH (CBP etc. left out)
                        else if (reg == 0xE && ((d1 & 0xFF) == 0x06 || (d1 & 0xFF) == 0x07))
                            ++pr.tex0[d0 & ((1ull << 34) - 1)];
                    }
                if ((lo >> 15) & 1) break;
            }
            off += size;
        }
    }
    std::vector<const Program *> order;
    for (const auto &e : programs) order.push_back(&e.second);
    std::sort(order.begin(), order.end(), [](const Program *a, const Program *b) { return a->vertices > b->vertices; });
    std::cout << "programs: " << programs.size() << " in " << total << " runs\n";
    std::cout << "  pc    hash              decoder    runs  vertices  gif KB  textures (TBP0 PSM TWxTH: times set)\n";
    for (const Program *pr : order)
    {
        char line[160];
        std::snprintf(line, sizeof(line), "  %04x  %016llx  %-9s %5ld  %8ld  %6ld ", pr->pc, (unsigned long long)pr->hash,
                      pr->known.c_str(), pr->runs, pr->vertices, pr->gifBytes / 1024);
        std::cout << line;
        int shown = 0;
        for (const auto &t : pr->tex0)
        {
            if (shown++ == 8) { std::cout << " ..."; break; }
            const uint64_t v = t.first;
            std::snprintf(line, sizeof(line), " %04llx %02llx %ux%u:%ld", (unsigned long long)(v & 0x3FFF),
                          (unsigned long long)((v >> 20) & 0x3F), 1u << ((v >> 26) & 15), 1u << ((v >> 30) & 15), t.second);
            std::cout << line;
        }
        std::cout << "\n";
    }
}

} // namespace

int main(int argc, char **argv)
{
    try
    {
        if (argc >= 3 && std::string(argv[1]) == "replaycap")
        {
            bool all = true;
            for (int i = 2; i < argc; ++i)
                all = replayCaptured(argv[i]) && all;
            return all ? 0 : 1;
        }
        if (argc >= 4 && std::string(argv[1]) == "benchcap")
        {
            benchCaptured(argv[2], std::atoi(argv[3]), argc >= 5 ? std::atoi(argv[4]) : 2000, argc >= 6);
            return 0;
        }
        if (argc >= 4 && std::string(argv[1]) == "nativecheck")
        {
            nativeCheck(argv[2], std::atoi(argv[3]));
            return 0;
        }
        if (argc >= 6 && std::string(argv[1]) == "objectxform")
        {
            objectXform(argv[2], std::atoi(argv[3]), argv[4], std::atoi(argv[5]));
            return 0;
        }
        if (argc >= 5 && std::string(argv[1]) == "objectkeys")
        {
            objectKeys(argv[2], std::atoi(argv[3]), argv[4]);
            return 0;
        }
        if (argc >= 4 && std::string(argv[1]) == "groundspace")
        {
            groundSpace(argv[2], std::atoi(argv[3]));
            return 0;
        }
        if (argc >= 4 && std::string(argv[1]) == "worldcheck")
        {
            worldCheck(argv[2], std::atoi(argv[3]));
            return 0;
        }
        if (argc >= 5 && std::string(argv[1]) == "programs")
        {
            programCensus(argv[2], std::atoi(argv[3]), argv[4]);
            return 0;
        }
        if (argc >= 4 && std::string(argv[1]) == "weaponcheck")
        {
            weaponCheck(argv[2], std::atoi(argv[3]));
            return 0;
        }
        if (argc >= 4 && std::string(argv[1]) == "skipcheck")
        {
            skipcheck::run(argv[2], std::atoi(argv[3]));
            return 0;
        }
        if (argc >= 4 && std::string(argv[1]) == "benchfast")
        {
            benchFast(argv[2], std::atoi(argv[3]), argc >= 5 ? std::atoi(argv[4]) : 300);
            return 0;
        }
        if (argc >= 4 && std::string(argv[1]) == "benchimage")
        {
            benchSegment(argv[2], uint32_t(std::strtoul(argv[3], nullptr, 0)), argc >= 5 ? std::atoi(argv[4]) : 20000, argc >= 6);
            return 0;
        }
        if (argc >= 2 && std::string(argv[1]) == "bench")
        {
            benchSegment("da28291ffe0b3334", 0x0010,
                         argc >= 3 ? std::atoi(argv[2]) : 20000, argc >= 4);
            return 0;
        }
        if(argc==2 && (std::string(argv[1])=="dma-cancel-interpreter" || std::string(argv[1])=="dma-cancel-lift")) {
            testRealVuDmaCancellation(std::string(argv[1])=="dma-cancel-lift");
            std::cout << "Real VU DMA cancellation tests passed\n";
            return 0;
        }
        testRegistrations();

        // Each check below uses fresh runtimes; the translation lookup is cached per thread by code pointer and
        // generation, so two memories (possibly at the same address) must never share a generation (issue 023).
        {
            PS2Runtime first, second;
            require(first.memory().initialize() && second.memory().initialize(), "memories initialise");
            require(first.memory().getVU1CodeGeneration() != second.memory().getVU1CodeGeneration() &&
                        first.memory().getVU0CodeGeneration() != second.memory().getVU0CodeGeneration(),
                    "two memories must not share a VU code generation");
        }

        testSegment("1ad6eefff0c2e7e5",
                    0x1ad6eefff0c2e7e5ull, 0x0800, 0x0a78);

        testSegment("1ad6eefff0c2e7e5",
                    0x1ad6eefff0c2e7e5ull, 0x1000, 0x12b0);

        testSegment("1b91674603e323f2",
                    0x1b91674603e323f2ull, 0x0800, 0x0c48);

        testSegment("da28291ffe0b3334",
                    0xda28291ffe0b3334ull, 0x0010, 0x0950);

        // The translator's timing mirror must match the interpreter's decode,
        // or segments silently fall back to interpretation.
        require(vl::declinedSegments() == 0, "lifted segment timing differs from the interpreter decode");
        std::cout << "\n>>> ALL VU1 LIFT EQUIVALENCE TESTS PASSED! <<<\n" << std::endl;
        return 0;
    }
    catch (const std::exception &e)
    {
        std::cerr << "Test failed with exception: " << e.what() << std::endl;
        return 1;
    }
}
