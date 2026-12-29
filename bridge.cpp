// Small read-only libretro frontend. Input is a standard SNES joypad bitmask.
#include "libretro.h"
#include <cstdint>
#include <cstring>
#include <cstdio>
static unsigned buttons;
static int av;
static const void *pixels;
static size_t stride;
static unsigned w,h;
static bool env(unsigned cmd, void *data) {
    switch(cmd) {
        case RETRO_ENVIRONMENT_GET_INPUT_BITMASKS: return true;
        case RETRO_ENVIRONMENT_GET_AUDIO_VIDEO_ENABLE: *(int*)data=av; return true;
        case RETRO_ENVIRONMENT_SET_PIXEL_FORMAT: return *(int*)data==RETRO_PIXEL_FORMAT_RGB565;
        default: return false;
    }
}
static int16_t input(unsigned p,unsigned dev,unsigned idx,unsigned id) {
    if (p || idx || dev!=RETRO_DEVICE_JOYPAD) return 0;
    return id==RETRO_DEVICE_ID_JOYPAD_MASK ? buttons : (id<16 ? (buttons>>id)&1 : 0);
}
static void video(const void *p,unsigned width,unsigned height,size_t pitch) {
    if (p) {pixels=p;w=width;h=height;stride=pitch;}
}
extern "C" {
const uint8_t* start(const char* path,const char* bytes,size_t len) {
    av=2;
    retro_set_environment(env);
    retro_set_video_refresh(video);
    retro_set_audio_sample([](int16_t,int16_t){});
    retro_set_audio_sample_batch([](const int16_t*,size_t count){return count;});
    retro_set_input_poll([](){});
    retro_set_input_state(input);
    retro_init();
    retro_game_info game={path,bytes,len,nullptr};
    if (!retro_load_game(&game) || retro_get_memory_size(RETRO_MEMORY_SYSTEM_RAM)!=131072) return nullptr;
    return (const uint8_t*)retro_get_memory_data(RETRO_MEMORY_SYSTEM_RAM);
}
void run(int mask,int frames,int render) {
    buttons=mask;
    for(int i=0;i<frames;i++) {
        av=2 | (render==2 || (render==1 && i==frames-1));
        retro_run();
    }
}
bool screen(uint16_t* out) {
    if(!pixels || w!=256 || h<224) return false;
    for (int i=0;i<224;i++) memcpy(out+i*256,(const char*)pixels+i*stride,512);
    return true;
}
}

#include <cmath>
#include <algorithm>
static int word(const uint8_t *p){return int16_t(p[0]|(p[1]<<8));}
static float clip(float v){return std::clamp(v,-1.f,1.f);}
extern "C" void observe(const uint8_t *r,float *o,int previous) {
    // 0..15: HUD and position. 16..21: previous pad. 22..23: distances to edges.
    std::fill(o,o+112,0.f);
    int x=word(r+0x20a),y=word(r+0x20e);
    o[0]=(x-112)/100.f;o[1]=(y-128)/100.f;
    o[2]=r[0xb2]*.5f;o[3]=!!r[0xb4];o[4]=!!r[0xb6];o[5]=!!r[0xb8];
    o[6]=!!r[0xc2];o[7]=r[0x70]==6 && !r[0x202];
    o[8+(r[0xb0]&7)]=1;
    for(int k=0;k<6;k++) o[16+k]=(previous>>(k+4))&1;
    o[21]=previous&1;
    o[22]=std::max(0.f,1-std::abs(x-16)/35.f);
    o[23]=std::max(0.f,(std::abs(y-128)-58)/40.f);
    // 24..63: nearest pickup, target, threat, projectile and target in front.
    // 64..111: local directional occupancy, by distance, for ships and bullets.
    float best[5]={1e9f,1e9f,1e9f,1e9f,1e9f};
    for(int i=0x8c0;i<0x1400;i+=64) {
        auto p=r+i;
        if(!(p[1]&128)||!p[16])continue;
        int ex=word(p+10),ey=word(p+14);
        if(ex<0||ex>255||ey<16||ey>239) continue;
        bool cap=p[16]==5,bullet=p[16]==8;
        float dx=ex-x,dy=ey-y;
        float vx=word(p+25)/256.f,vy=word(p+29)/256.f;
        float d=std::sqrt(dx*dx+dy*dy);
        auto add=[&](int k,float dist){
            if(dist>=best[k])return;
            best[k]=dist;
            float *f=o+24+8*k;
            f[0]=1;f[1]=clip(dx/112);f[2]=clip(dy/96);
            f[3]=clip(dx/20);f[4]=clip(dy/16);
            f[5]=clip(vx/3);f[6]=clip(vy/3);f[7]=1.f/(1+d/40);
        };
        if(cap){add(0,d);continue;}
        if(bullet)add(3,d);
        else if (dx > 0) {
            // A single rounding keeps the same target ordering on arm64 and
            // x86-64, including when two weighted distances are equal.
            add(1, std::fma(.65f, std::abs(dy), dx));
            add(4, std::fma(.15f, dx, std::abs(dy)));
        }
        add(2,d);
        int sector=(int(std::floor(std::atan2(dy,dx)*1.27323954f+8.5f))&7);
        int j=64+(bullet?24:0)+sector+(d<28?0:d<62?8:16);
        o[j]=std::max(o[j],1/(1+d/96));
    }
}
