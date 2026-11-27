"""Mark the NETGEAR R7000 libcrypto as soft-float for the lifter's ABI check, inside a COPY of its .i64.

The binary's e_flags are 0x05000002: EABI5 with neither EF_ARM_ABI_FLOAT_SOFT (0x200) nor _HARD (0x400).
Its .ARM.attributes have no Tag_FP_arch and no Tag_ABI_VFP_args, i.e. no VFP and base (soft-float) AAPCS,
so the frozen lifter (40a6e80) refuses it ("ARM float ABI unknown"). This sets 0x200 in the ELF header
mapped at the image base of a copy of the analysed .i64. IDA's analysis is the one already in the
database (the loader ran on the unmodified file); only the 4 header bytes the lifter reads change.
usage: patch_netgear_eflags.py SRC.i64 DST.i64
"""
import os
import shutil
import struct
import sys
import tempfile

import idapro  # noqa: F401  (must come first)
import ida_bytes
import ida_nalt

src, dst = sys.argv[1], sys.argv[2]
work = tempfile.mkdtemp(prefix="vuln_patch_")
local = os.path.join(work, os.path.basename(src))
shutil.copyfile(src, local)
assert idapro.open_database(local, False) == 0
base = ida_nalt.get_imagebase()
hdr = ida_bytes.get_bytes(base, 52)
assert hdr[:4] == b"\x7fELF" and hdr[4] == 1 and hdr[5] == 1, hdr[:8]
flags = struct.unpack_from("<I", hdr, 0x24)[0]
assert flags == 0x05000002, hex(flags)
ida_bytes.patch_dword(base + 0x24, flags | 0x200)
new = struct.unpack_from("<I", ida_bytes.get_bytes(base, 52), 0x24)[0]
print(f"imagebase={base:#x} e_flags {flags:#x} -> {new:#x}")
idapro.close_database(True)
os.makedirs(os.path.dirname(dst), exist_ok=True)
shutil.copyfile(local, dst + ".part")
os.replace(dst + ".part", dst)
shutil.rmtree(work, ignore_errors=True)
