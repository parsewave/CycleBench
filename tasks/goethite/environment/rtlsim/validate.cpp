// Use exactly the public loader for probe admission and work accounting.
#define PROGRAM_READER_ONLY
#include "harness/main.cpp"
int main() {
    try {
        program::Program p;
        std::ostringstream text;
        p.load(std::cin, &text);
        std::cout<<p.ops[0]<<' '<<p.ops[1]<<' '<<p.ops[2]<<'\n'<<text.str();
        return 0;
    } catch (const std::exception& ex) {
        std::cerr<<ex.what()<<'\n';
        return 1;
    }
}
