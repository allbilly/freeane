#include <cstdint>
#include <cstdio>
#include <dlfcn.h>
#include <fstream>
#include <string>
#include <vector>

struct ane_e5rt_program;
using Program = ane_e5rt_program *;
using Compile = Program (*)(const char *,const char *,uint64_t,const char * const *,const size_t *,
                            size_t,const char * const *,const size_t *,size_t);
using Set = int (*)(Program,const char *,const uint16_t *,size_t);
using Get = int (*)(Program,const char *,uint16_t *,size_t);
using Execute = int (*)(Program);
using Release = void (*)(Program);
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr,"failed: %s\n",#expr); return 1; } } while (0)

int main(int argc, char ** argv) {
    CHECK(argc == 2 || argc == 3);
    auto lib = dlopen(argv[1],RTLD_NOW | RTLD_LOCAL);
    CHECK(lib);
    auto compile = reinterpret_cast<Compile>(dlsym(lib,"ane_e5rt_program_compile"));
    auto set = reinterpret_cast<Set>(dlsym(lib,"ane_e5rt_program_set_input_fp16"));
    auto get = reinterpret_cast<Get>(dlsym(lib,"ane_e5rt_program_get_output_fp16"));
    auto run = reinterpret_cast<Execute>(dlsym(lib,"ane_e5rt_program_execute"));
    auto release = reinterpret_cast<Release>(dlsym(lib,"ane_e5rt_program_release"));
    CHECK(compile && set && get && run && release);
    CHECK(!compile(nullptr,nullptr,4,nullptr,nullptr,0,nullptr,nullptr,0));
    CHECK(run(nullptr) && set(nullptr,nullptr,nullptr,0) && get(nullptr,nullptr,nullptr,0));
    release(nullptr);
    if (argc == 3) {
        std::string dir(argv[2]), x, pos, y;
        size_t a,b,c;
        std::ifstream ports(dir+"/ports.txt");
        CHECK(ports >> x >> a >> pos >> b >> y >> c);
        CHECK(a == 240000 && b == c && c <= 1152000);
        const char * names[] = {x.c_str(),pos.c_str()};
        const char * out = y.c_str();
        size_t bytes[] = {a*2,b*2};
        auto path = dir+"/model.mil";
        CHECK(!compile(path.c_str(),nullptr,1,names,bytes,2,&out,bytes+1,1));
        CHECK(!compile(path.c_str(),nullptr,4,names,bytes,2,&out,bytes,1));
        auto p = compile(path.c_str(),nullptr,4,names,bytes,2,&out,bytes+1,1);
        CHECK(p);
        std::vector<uint16_t> input(a), positions(b), output(c);
        std::ifstream file(dir+"/pos.f16",std::ios::binary);
        CHECK(file.read(reinterpret_cast<char *>(positions.data()),2*b));
        CHECK(run(p) && get(p,out,output.data(),c));
        CHECK(set(p,names[1],positions.data(),b-1));
        CHECK(!set(p,names[1],positions.data(),b));
        CHECK(set(p,names[0],input.data(),a+1));
        CHECK(!set(p,names[0],input.data(),a));
        CHECK(!run(p));
        CHECK(get(p,out,output.data(),c-1));
        CHECK(!get(p,out,output.data(),c));
        bool nonzero = false;
        for (auto v : output) {
            CHECK((v & 0x7c00) != 0x7c00);
            nonzero |= (v & 0x7fff) != 0;
        }
        CHECK(nonzero);
        CHECK(run(p) && get(p,out,output.data(),c));
        release(p);
    }
    return dlclose(lib);
}
