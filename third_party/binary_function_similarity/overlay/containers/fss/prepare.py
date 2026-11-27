"""Remove unused Dyninst/PE header dependencies from Python-only build.

No function bodies or hashing behavior change. The original CLI disassembler
still needs Dyninst; it is not part of the IDA-based experiment pipeline.
"""
from pathlib import Path

removals = {
    'searchbackend/functionsimhash.cpp': ['#include "InstructionDecoder.h"'],
    'searchbackend/functionsimhash.hpp': ['#include "CodeObject.h"'],
    'disassembly/flowgraphutil.cpp': ['#include "disassembly/disassembly.hpp"',
                                     '#include "disassembly/pecodesource.hpp"'],
    'util/util.cpp': ['#include "disassembly/disassembly.hpp"'],
}
for name, includes in removals.items():
    p = Path(name)
    text = p.read_text()
    for include in includes:
        assert text.count(include) == 1, (name, include)
        text = text.replace(include, '')
    if name == 'util/util.cpp':
        text = '#include <fstream>\n' + text
    p.write_text(text)
p = Path('pybindings/pybindings.cpp')
text = p.read_text()
assert text.count('char* temp = nullptr;') == 1
p.write_text(text.replace('char* temp = nullptr;', 'const char* temp = nullptr;'))

# Previously supplied transitively by the unused Dyninst headers.
p=Path("disassembly/flowgraph.hpp")
p.write_text("#include <cstdint>\n#include <string>\n" + p.read_text())
