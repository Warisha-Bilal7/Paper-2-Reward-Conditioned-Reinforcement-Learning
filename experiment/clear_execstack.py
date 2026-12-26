"""Clear the PF_X flag of PT_GNU_STACK (= `patchelf --clear-execstack`): jaxlib 0.4.25 will not load on glibc >= 2.41 otherwise."""
import struct, sys
for f in sys.argv[1:]:
    with open(f, "r+b") as h:
        e = h.read(64); off = struct.unpack_from("<Q", e, 32)[0]; sz, n = struct.unpack_from("<HH", e, 54)
        for i in range(n):
            h.seek(off + i * sz); t, fl = struct.unpack("<II", h.read(8))
            if t == 0x6474E551 and fl & 1:
                h.seek(off + i * sz + 4); h.write(struct.pack("<I", fl & ~1)); print("cleared", f)
