#!/usr/bin/env python3
"""VU0/VU1 microcode disassembler (issue 129: reading the game's VU1 programs before decoding their input).

Usage: vu_disasm.py <code image (16 KB VU1 / 4 KB VU0)> <entry byte address, e.g. 0x0800> [--all]
Walks the code reachable from the entry (branches followed, a run ends after the instruction with the E bit and its
delay slot) and prints one line per 64-bit instruction: address, flags (I E M D T), upper op | lower op.
--all prints from the entry to the first E bit in address order without following branches.

Encoding as in the VU user's manual and PCSX2's VU disassembler (GPL-3.0; tables written from the manual's opcode
maps). Addresses are bytes (8 per instruction); branch targets = address + 8 + imm11 * 8.
"""
import struct, sys

XYZW = 'xyzw'


def dest(w):
    d = (w >> 21) & 15
    return ''.join(c for c, b in zip(XYZW, (8, 4, 2, 1)) if d & b)


def bc(w):
    return XYZW[w & 3]


UPPER = {}
for i, n in enumerate(['ADD', 'SUB', 'MADD', 'MSUB', 'MAX', 'MINI', 'MUL']):
    for k in range(4):
        UPPER[i * 4 + k] = (n, 'bc')
UPPER.update({0x1C: ('MULq', 'q'), 0x1D: ('MAXi', 'i'), 0x1E: ('MULi', 'i'), 0x1F: ('MINIi', 'i'), 0x20: ('ADDq', 'q'),
              0x21: ('MADDq', 'q'), 0x22: ('ADDi', 'i'), 0x23: ('MADDi', 'i'), 0x24: ('SUBq', 'q'), 0x25: ('MSUBq', 'q'),
              0x26: ('SUBi', 'i'), 0x27: ('MSUBi', 'i'), 0x28: ('ADD', '3'), 0x29: ('MADD', '3'), 0x2A: ('MUL', '3'),
              0x2B: ('MAX', '3'), 0x2C: ('SUB', '3'), 0x2D: ('MSUB', '3'), 0x2E: ('OPMSUB', '3'), 0x2F: ('MINI', '3')})
UPPER_SP = {}
for i, n in enumerate(['ADDA', 'SUBA', 'MADDA', 'MSUBA']):
    for k in range(4):
        UPPER_SP[i * 4 + k] = (n, 'bcA')
for k in range(4):
    UPPER_SP[0x18 + k] = ('MULA', 'bcA')
UPPER_SP.update({0x10: ('ITOF0', 'cv'), 0x11: ('ITOF4', 'cv'), 0x12: ('ITOF12', 'cv'), 0x13: ('ITOF15', 'cv'),
                 0x14: ('FTOI0', 'cv'), 0x15: ('FTOI4', 'cv'), 0x16: ('FTOI12', 'cv'), 0x17: ('FTOI15', 'cv'),
                 0x1C: ('MULAq', 'qA'), 0x1D: ('ABS', 'cv'), 0x1E: ('MULAi', 'iA'), 0x1F: ('CLIP', 'clip'),
                 0x20: ('ADDAq', 'qA'), 0x21: ('MADDAq', 'qA'), 0x22: ('ADDAi', 'iA'), 0x23: ('MADDAi', 'iA'),
                 0x24: ('SUBAq', 'qA'), 0x25: ('MSUBAq', 'qA'), 0x26: ('SUBAi', 'iA'), 0x27: ('MSUBAi', 'iA'),
                 0x28: ('ADDA', '3A'), 0x29: ('MADDA', '3A'), 0x2A: ('MULA', '3A'), 0x2C: ('SUBA', '3A'),
                 0x2D: ('MSUBA', '3A'), 0x2E: ('OPMULA', '3A'), 0x2F: ('NOP', 'none')})


def upper(u):
    op = u & 0x3F
    ft, fs, fd = (u >> 16) & 31, (u >> 11) & 31, (u >> 6) & 31
    d = dest(u)
    if op >= 0x3C:
        sp = (((u >> 6) & 31) << 2) | (u & 3)
        name, form = UPPER_SP.get(sp, (f'?up{sp:02x}', 'none'))
        if form == 'none':
            return name
        if form == 'clip':
            return f'CLIPw.xyz vf{fs}, vf{ft}w'
        if form == 'cv':
            return f'{name}.{d} vf{ft}, vf{fs}'
        if form == 'bcA':
            return f'{name}{bc(u)}.{d} ACC, vf{fs}, vf{ft}{bc(u)}'
        if form in ('qA', 'iA'):
            return f'{name}.{d} ACC, vf{fs}, {form[0].upper()}'
        return f'{name}.{d} ACC, vf{fs}, vf{ft}'
    name, form = UPPER.get(op, (f'?up{op:02x}', 'none'))
    if form == 'bc':
        return f'{name}{bc(u)}.{d} vf{fd}, vf{fs}, vf{ft}{bc(u)}'
    if form in ('q', 'i'):
        return f'{name}.{d} vf{fd}, vf{fs}, {form.upper()}'
    if form == '3':
        return f'{name}.{d} vf{fd}, vf{fs}, vf{ft}'
    return name


LOWER_SP = {0x30: 'MOVE', 0x31: 'MR32', 0x34: 'LQI', 0x35: 'SQI', 0x36: 'LQD', 0x37: 'SQD', 0x38: 'DIV', 0x39: 'SQRT',
            0x3A: 'RSQRT', 0x3B: 'WAITQ', 0x3C: 'MTIR', 0x3D: 'MFIR', 0x3E: 'ILWR', 0x3F: 'ISWR', 0x40: 'RNEXT',
            0x41: 'RGET', 0x42: 'RINIT', 0x43: 'RXOR', 0x64: 'MFP', 0x68: 'XTOP', 0x69: 'XITOP', 0x6C: 'XGKICK',
            0x70: 'ESADD', 0x71: 'ERSADD', 0x72: 'ELENG', 0x73: 'ERLENG', 0x74: 'EATANxy', 0x75: 'EATANxz',
            0x76: 'ESUM', 0x78: 'ESQRT', 0x79: 'ERSQRT', 0x7A: 'ERCPR', 0x7B: 'WAITP', 0x7C: 'ESIN', 0x7D: 'EATAN',
            0x7E: 'EEXP'}
BRANCH = {0x20: 'B', 0x21: 'BAL', 0x28: 'IBEQ', 0x29: 'IBNE', 0x2C: 'IBLTZ', 0x2D: 'IBGTZ', 0x2E: 'IBLEZ', 0x2F: 'IBGEZ'}


def s11(l):
    v = l & 0x7FF
    return v - 0x800 if v & 0x400 else v


def lower(l, addr):
    """text, branch target or None, is a jump register (end of known flow)"""
    op = l >> 25
    it, is_, id_ = (l >> 16) & 31, (l >> 11) & 31, (l >> 6) & 31
    ft, fs = it, is_
    d = dest(l)
    fsf, ftf = XYZW[(l >> 21) & 3], XYZW[(l >> 23) & 3]
    if op == 0x40:
        o6 = l & 0x3F
        if o6 == 0x30: return f'IADD vi{id_}, vi{is_}, vi{it}', None, False
        if o6 == 0x31: return f'ISUB vi{id_}, vi{is_}, vi{it}', None, False
        if o6 == 0x32:
            imm = (l >> 6) & 31
            imm = imm - 32 if imm & 16 else imm
            return f'IADDI vi{it}, vi{is_}, {imm}', None, False
        if o6 == 0x34: return f'IAND vi{id_}, vi{is_}, vi{it}', None, False
        if o6 == 0x35: return f'IOR vi{id_}, vi{is_}, vi{it}', None, False
        if o6 >= 0x3C:
            sp = (((l >> 6) & 31) << 2) | (l & 3)
            n = LOWER_SP.get(sp, f'?lo{sp:02x}')
            if n == 'MOVE' or n == 'MR32': return f'{n}.{d} vf{ft}, vf{fs}', None, False
            if n == 'LQI': return f'LQI.{d} vf{ft}, (vi{is_}++)', None, False
            if n == 'SQI': return f'SQI.{d} vf{fs}, (vi{it}++)', None, False
            if n == 'LQD': return f'LQD.{d} vf{ft}, (--vi{is_})', None, False
            if n == 'SQD': return f'SQD.{d} vf{fs}, (--vi{it})', None, False
            if n in ('DIV', 'RSQRT'): return f'{n} Q, vf{fs}{fsf}, vf{ft}{ftf}', None, False
            if n == 'SQRT': return f'SQRT Q, vf{ft}{ftf}', None, False
            if n == 'MTIR': return f'MTIR vi{it}, vf{fs}{fsf}', None, False
            if n == 'MFIR': return f'MFIR.{d} vf{ft}, vi{is_}', None, False
            if n in ('ILWR', 'ISWR'): return f'{n}.{d} vi{it}, (vi{is_})', None, False
            if n in ('XTOP', 'XITOP', 'RGET', 'RNEXT'): return f'{n} vi{it}' if n[0] == 'X' else f'{n}.{d} vf{ft}, R', None, False
            if n == 'XGKICK': return f'XGKICK vi{is_}', None, False
            if n == 'MFP': return f'MFP.{d} vf{ft}, P', None, False
            if n in ('ESADD', 'ERSADD', 'ELENG', 'ERLENG', 'ESUM'): return f'{n} P, vf{fs}', None, False
            if n in ('ESQRT', 'ERSQRT', 'ERCPR', 'ESIN', 'EATAN', 'EEXP'): return f'{n} P, vf{fs}{fsf}', None, False
            if n in ('RINIT', 'RXOR'): return f'{n} R, vf{fs}{fsf}', None, False
            return n, None, False
        return f'?lo40.{o6:02x}', None, False
    if op == 0x00: return f'LQ.{d} vf{ft}, {s11(l)}(vi{is_})', None, False
    if op == 0x01: return f'SQ.{d} vf{fs}, {s11(l)}(vi{it})', None, False
    if op == 0x04: return f'ILW.{d} vi{it}, {s11(l)}(vi{is_})', None, False
    if op == 0x05: return f'ISW.{d} vi{it}, {s11(l)}(vi{is_})', None, False
    if op in (0x08, 0x09):
        imm = ((l >> 10) & 0x7800) | (l & 0x7FF)
        return f'{"IADDIU" if op == 8 else "ISUBIU"} vi{it}, vi{is_}, {imm}', None, False
    if op in (0x10, 0x11, 0x12, 0x13):
        return f'{["FCEQ", "FCSET", "FCAND", "FCOR"][op - 0x10]} vi1, 0x{l & 0xFFFFFF:06x}', None, False
    if op in (0x14, 0x15, 0x16, 0x17):
        imm = (((l >> 21) & 1) << 11) | (l & 0x7FF)
        return f'{["FSEQ", "FSSET", "FSAND", "FSOR"][op - 0x14]} vi{it}, 0x{imm:03x}', None, False
    if op in (0x18, 0x1A, 0x1B):
        return f'{ {0x18: "FMEQ", 0x1A: "FMAND", 0x1B: "FMOR"}[op]} vi{it}, vi{is_}', None, False
    if op == 0x1C: return f'FCGET vi{it}', None, False
    if op in BRANCH:
        target = (addr + 8 + s11(l) * 8) & 0x3FFF
        n = BRANCH[op]
        if n == 'B': return f'B 0x{target:04x}', target, False
        if n == 'BAL': return f'BAL vi{it}, 0x{target:04x}', target, False
        if n in ('IBEQ', 'IBNE'): return f'{n} vi{it}, vi{is_}, 0x{target:04x}', target, False
        return f'{n} vi{is_}, 0x{target:04x}', target, False
    if op == 0x24: return f'JR vi{is_}', None, True
    if op == 0x25: return f'JALR vi{it}, vi{is_}', None, True
    return f'?lo{op:02x}', None, False


def decode(code, addr):
    lo, hi = struct.unpack_from('<II', code, addr)
    flags = ''.join(c if hi & (1 << b) else '-' for c, b in zip('IEMDT', (31, 30, 29, 28, 27)))
    up = upper(hi & 0x07FFFFFF | (hi & 0 ))
    if hi & (1 << 31):
        lt, target, jr = f'LOI {struct.unpack("<f", struct.pack("<I", lo))[0]:.6g} (0x{lo:08x})', None, False
    else:
        lt, target, jr = lower(lo, addr)
    return flags, up, lt, target, jr, bool(hi & (1 << 30))


def walk(code, entry, follow=True):
    seen, todo, size = {}, [entry], len(code)
    while todo:
        a = todo.pop()
        while 0 <= a < size and a not in seen:
            flags, up, lt, target, jr, end = decode(code, a)
            seen[a] = (flags, up, lt)
            if target is not None and follow:
                todo.append(target)
            if end or jr or lt.startswith('B '):
                d = a + 8   # the delay slot
                if d < size and d not in seen:
                    f2, u2, l2, t2, j2, e2 = decode(code, d)
                    seen[d] = (f2, u2, l2)
                break
            a += 8
    return seen


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    code = open(sys.argv[1], 'rb').read()
    entry = int(sys.argv[2], 0)
    seen = walk(code, entry, '--all' not in sys.argv)
    for a in sorted(seen):
        f, u, l = seen[a]
        print(f'{a:04x}  {f}  {u:34s} | {l}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
