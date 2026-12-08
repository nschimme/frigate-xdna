import struct, sys
def sections(b):
    # axlf: 8 magic + 4 siglen + 28 reserved + 256 keyblock + 8 uniqueid = 0x130 header start; axlf_header: length(8) ts(8) fts(8) ver(2+2+2?) ...
    off = 0x130
    num_off = off + 8 + 8 + 8 + 4 * 2 + 8 + 16 + 64 + 16 + 16  # length, ts, feature-rom ts, versions(8), mode, interface uuid, vbnv, uuid, debug bin
    # find numSections by scanning: section headers start right after header; try the plausible offset and sanity-check
    for guess in range(0x1b0, 0x1f0, 4):
        n = struct.unpack_from("<I", b, guess)[0]
        if 1 <= n <= 32:
            secs = []
            base = guess + 4
            ok = True
            for i in range(n):
                kind, name, o, sz = struct.unpack_from("<I16sQQ", b, base + i * 40)
                if o + sz > len(b) or o < 0: ok = False; break
                secs.append((kind, name.split(b"\0")[0].decode("latin1"), o, sz))
            if ok: return secs
    return []
def main(a, c):
    A = open(a, "rb").read(); B = open(c, "rb").read()
    assert len(A) == len(B), (len(A), len(B))
    secs = sections(A)
    print("sections:", [(k, n, hex(o), sz) for k, n, o, sz in secs])
    diff = [i for i in range(len(A)) if A[i] != B[i]]
    print(f"{len(diff)} differing bytes")
    where = {}
    for i in diff:
        name = "HEADER/outside sections"
        for k, n, o, sz in secs:
            if o <= i < o + sz: name = f"section {n or k}"; break
        where.setdefault(name, []).append(i)
    for name, offs in where.items(): print(f"  {name}: {len(offs)} bytes, offsets {hex(offs[0])}..{hex(offs[-1])}")
main(sys.argv[1], sys.argv[2])
