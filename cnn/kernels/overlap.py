"""Batched NTAS1 kernel for the final 1168-parameter c3 network.

One launch infers B=16 images: 9 conv warps (thread = image, pooled row, pair of
pooled columns) plus one loader warp. Phases are separated by BAR.SYNC:

  L  LUT[v] = (fl(v/255) - mean) * inv_std for v = 0..255, built on the GPU;
     fl(v/255) uses FMUL + two FFMA corrections and is exact for all 256 bytes.
     Conv weights are staged into shared memory.
  C  7x11 uint8 tile per thread -> LUT values -> two pooled outputs x 3
     channels; the loader warp copies the dense weights from L2 to shared.
  D  thread = (image, class): one logit chain of 108 terms.
  A  argmax with strict > (first index wins ties), uint8 predictions stored.

Every conv output and logit keeps the reference order: bias first, then
separate FP32 FMUL and FADD per term, no FMA. Pooling uses FMNMX(max) and a
final FMNMX with +0, which equals the reference `best=0; if(sum>best)`.
"""
import struct

import numpy as np

B_DEFAULT = 16
LUT, CW, DW = 0, 1024, 1344          # shared-memory byte offsets
CW_BYTES = 320                       # 75 conv weights + 3 biases + 2 zero pad
DW_BYTES = 4608                      # 1080 dense weights + 10 biases, zero padded to 9*512
PARAMS = [('region', 'uint*'), ('dense', 'float*'), ('pred', 'uint*'), ('logits', 'float*')]


def bits(x):
    return struct.unpack('<I', struct.pack('<f', float(np.float32(x))))[0]


def shared_layout(B):
    feat = DW + DW_BYTES
    logit = feat + B*432
    return feat, logit, logit + B*48


def generate(mean, inv_std, B=B_DEFAULT, emit_logits=False):
    """Return (NTAS1 text, threads per CTA, dynamic shared bytes).

    Global inputs (params): region = B*784 uint8 pixels followed by CW_BYTES of
    conv weights, dense = DW_BYTES of dense weights, pred = B uint8 outputs,
    logits = B*10 floats (written only when emit_logits, for verification).
    """
    conv_threads = 18*B
    if conv_threads % 32:
        raise ValueError('B*18 must fill whole warps')
    threads = conv_threads + 32
    feat, logit_base, smem = shared_layout(B)
    lines = []
    a = lines.append
    bank01 = [r for r in range(256) if r % 4 in (0, 1)]
    # Register map: pixels/accumulators in banks 0/1, weights and the product
    # temporary in banks 2/3, so FMUL and FADD never read two operands from one bank.
    PIX = [[bank01[y*7 + s] for s in range(7)] for y in range(7)]
    ACC = [[bank01[49 + c*4 + w] for w in range(4)] for c in range(3)]
    WORD = []          # even rows load (W0,W1) as one 64-bit pair, odd rows (W1,W2)
    for y in range(7):
        r = 168 + 4*y
        WORD.append((r, r + 1, r + 2) if y % 2 == 0 else (r, r + 2, r + 3))
    IDX, MASK = 128, 129
    C2, C6, C14, C22 = 132, 133, 136, 137
    TID, FA = 140, 141
    REG, DWT, PRED, LOG = 144, 148, 152, 156       # 64-bit pointer pairs, high word 0
    DWA, DWS = 160, 164
    Q = 196
    T = 158
    W = [4*(i//2) + 2 + (i % 2) for i in range(78)]

    a('S2R R%d, RZ, RZ, 0, 0' % TID)
    a('LDC R%d, [RZ+0], 32, 0' % REG)
    for reg, val in ((C2, 2), (C6, 6), (C14, 14), (C22, 22), (MASK, 0x3FC)):
        a('MOV32I R%d, %d, 0' % (reg, val))

    # ---- phase L: LUT (tid < 256) and conv-weight staging (tid < 20) ----
    a('MOV32I R0, 256, 0')
    a('SETP R1, R%d, R0, 18, 3' % TID)
    a('@!P1 BRA lut_done')
    a('MOV32I R8, 0x4B000000, 0')
    a('IADD R9, R8, R%d, 0, 0' % TID)
    a('FSUB R9, R9, R8, 0, 0')                        # float(v), exact
    a('MOV32I R12, 0x%08x, 0' % bits(np.float32(1)/np.float32(255)))
    a('FMUL R13, R9, R12, 0, 0')                      # q = v * fl(1/255)
    a('MOV R16, R9, RZ, 0, 0')
    a('MOV32I R17, 0x%08x, 0' % bits(-255.0))
    a('FFMA R16, R13, R17, 0, 0')                     # e = fma(q, -255, v)
    a('FFMA R13, R16, R12, 0, 0')                     # q = fma(e, r, q) = fl(v/255)
    a('MOV32I R20, 0x%08x, 0' % bits(mean))
    a('FSUB R13, R13, R20, 0, 0')
    a('MOV32I R21, 0x%08x, 0' % bits(inv_std))
    a('FMUL R13, R13, R21, 0, 0')
    a('SHL R24, R%d, R%d, 0, 0' % (TID, C2))
    a('ST R13, [R24+%d], 57, 0' % LUT)
    a('MOV32I R0, 20, 0')
    a('SETP R2, R%d, R0, 18, 3' % TID)
    a('SHL R26, R24, R%d, 0, 0' % C2)                 # tid*16
    a('MOV32I R27, 0, 0')
    a('IADD R4, R%d, R26, 0, 0' % REG)
    a('MOV32I R5, 0, 0')
    a('@P2 LD128 R0, [R4+%d], 80, 0' % (B*784))
    a('@P2 ST128 R0, [R26+%d], 81, 0' % CW)
    a('lut_done:')
    a('BAR RZ, RZ, RZ, 0, 0')

    # ---- phase C: conv warps; the last warp copies dense weights L2 -> shared ----
    a('MOV32I R0, %d, 0' % conv_threads)
    a('SETP R1, R%d, R0, 18, 3' % TID)
    a('@!P1 BRA loader')
    a('MOV32I R0, 3641, 0')
    a('IMUL R1, R%d, R0, 0, 0' % TID)
    a('MOV32I R0, 16, 0')
    a('SHR R1, R1, R0, 0, 0')                         # b = tid/18
    a('MOV32I R0, 18, 0')
    a('IMUL R4, R1, R0, 0, 0')
    a('ISUB R4, R%d, R4, 0, 0' % TID)                 # r = tid%18
    a('MOV32I R0, 43691, 0')
    a('IMUL R5, R4, R0, 0, 0')
    a('MOV32I R0, 17, 0')
    a('SHR R5, R5, R0, 0, 0')                         # py = r/3
    a('MOV32I R0, 3, 0')
    a('IMUL R8, R5, R0, 0, 0')
    a('ISUB R8, R4, R8, 0, 0')                        # pp = r%3 (pooled columns 2pp, 2pp+1)
    a('MOV32I R0, 784, 0')
    a('IMUL R9, R1, R0, 0, 0')
    a('IADD R%d, R%d, R9, 0, 0' % (REG, REG))
    a('MOV32I R0, 112, 0')
    a('IMUL R9, R5, R0, 0, 0')
    a('IADD R%d, R%d, R9, 0, 0' % (REG, REG))
    a('MOV32I R0, 3, 0')
    a('SHL R9, R8, R0, 0, 0')
    a('IADD R%d, R%d, R9, 0, 0' % (REG, REG))         # tile row 0, 8-byte aligned
    a('MOV32I R0, 432, 0')
    a('IMUL R9, R1, R0, 0, 0')
    a('MOV32I R0, 24, 0')
    a('IMUL R12, R5, R0, 0, 0')
    a('IADD R9, R9, R12, 0, 0')
    a('MOV32I R0, 3, 0')
    a('SHL R12, R8, R0, 0, 0')
    a('IADD R%d, R9, R12, 0, 0' % FA)                 # feature byte offset, channel 0
    for m in range(39):
        a('LD R%d, [RZ+%d], 49, 0' % (W[2*m], CW + 8*m))

    shifts = {0: ('SHL', C2), 1: ('SHR', C6), 2: ('SHR', C14), 3: ('SHR', C22)}

    def convert(word, k, dst):
        # LUT byte offset 4*v from byte k of word, then one shared load.
        op, sh = shifts[k]
        a('%s R%d, R%d, R%d, 0, 0' % (op, IDX, word, sh))
        a('LOP R%d, R%d, R%d, 0, 0' % (IDX, IDX, MASK))
        a('LD R%d, [RZ+R%d], 57, 0' % (dst, IDX))

    def slot(item, col):
        c = col + 4*item
        return c if c <= 6 else c - 7       # item 1 reuses columns 4..6 of item 0

    def prep(item, y):
        w0, w1, w2 = WORD[y]
        off = 28*y
        if item == 0:
            if y % 2 == 0:
                a('LD R%d, [R%d+%d], 48, 0' % (w0, REG, off))
                a('LD R%d, [R%d+%d], 32, 0' % (w2, REG, off + 8))
            else:
                a('LD R%d, [R%d+%d], 32, 0' % (w0, REG, off))
                a('LD R%d, [R%d+%d], 48, 0' % (w1, REG, off + 4))
            for k in range(4):
                convert(w0, k, PIX[y][k])
            for k in range(3):
                convert(w1, k, PIX[y][4 + k])
        else:
            convert(w1, 3, PIX[y][slot(1, 3)])
            for k in range(3):
                convert(w2, k, PIX[y][slot(1, 4 + k)])

    for item in range(2):
        # A row is converted just before the first tap that reads it (ky and ky+2).
        for y in range(3):
            prep(item, y)
        for ky in range(5):
            if ky:
                prep(item, ky + 2)
            for kx in range(5):
                for c in range(3):
                    w = W[c*25 + ky*5 + kx]
                    for win, (dy, dx) in enumerate(((0, 0), (0, 2), (2, 0), (2, 2))):
                        acc = ACC[c][win]
                        a('FMUL R%d, R%d, R%d, 0, 0' % (T, PIX[dy + ky][slot(item, dx + kx)], w))
                        src = W[75 + c] if ky == 0 and kx == 0 else acc
                        a('FADD R%d, R%d, R%d, 0, 0' % (acc, src, T))
        for c in range(3):
            s = ACC[c]
            a('FMNMX R%d, R%d, R%d, 1, 0' % (s[0], s[0], s[1]))
            a('FMNMX R%d, R%d, R%d, 1, 0' % (s[0], s[0], s[2]))
            a('FMNMX R%d, R%d, R%d, 1, 0' % (s[0], s[0], s[3]))
            a('FMNMX R%d, R%d, RZ, 1, 0' % (s[0], s[0]))
            a('ST R%d, [R%d+%d], 57, 0' % (s[0], FA, feat + c*144 + item*4))
    a('BRA conv_done')
    # Loader: instruction i, lane l copies 16 bytes of sector i+9*(l>>1), so each
    # .CG load spreads 16 sectors over the memory partitions.
    a('loader:')
    a('LDC R%d, [RZ+8], 32, 0' % DWT)
    a('MOV32I R0, 31, 0')
    a('LOP R1, R%d, R0, 0, 0' % TID)
    a('MOV32I R0, 1, 0')
    a('SHR R4, R1, R0, 0, 0')
    a('LOP R5, R1, R0, 0, 0')
    a('MOV32I R0, 288, 0')
    a('IMUL R4, R4, R0, 0, 0')
    a('MOV32I R0, 4, 0')
    a('SHL R5, R5, R0, 0, 0')
    a('IADD R%d, R4, R5, 0, 0' % DWS)
    a('MOV32I R%d, 0, 0' % (DWS + 1))
    a('IADD R%d, R%d, R%d, 0, 0' % (DWA, DWT, DWS))
    a('MOV32I R%d, 0, 0' % (DWA + 1))
    for i in range(DW_BYTES//512):
        a('LD128 R%d, [R%d+%d], 80, 1' % (Q, DWA, 32*i))
        a('ST128 R%d, [R%d+%d], 81, 0' % (Q, DWS, DW + 32*i))
    a('conv_done:')
    a('BAR RZ, RZ, RZ, 0, 0')

    # ---- phase D: thread = (image b, class k) ----
    dense_threads = 10*B
    a('MOV32I R0, %d, 0' % ((dense_threads + 31)//32*32))
    a('SETP R1, R%d, R0, 18, 3' % TID)
    a('@!P1 BRA dense_done')
    a('MOV32I R0, %d, 0' % dense_threads)
    a('SETP R2, R%d, R0, 18, 3' % TID)
    a('MOV32I R0, 6554, 0')
    a('IMUL R16, R%d, R0, 0, 0' % TID)
    a('MOV32I R0, 16, 0')
    a('SHR R16, R16, R0, 0, 0')                       # b = tid/10
    a('MOV32I R0, 10, 0')
    a('IMUL R17, R16, R0, 0, 0')
    a('ISUB R17, R%d, R17, 0, 0' % TID)               # k = tid%10
    a('MOV32I R0, 432, 0')
    a('IMUL R20, R16, R0, 0, 0')
    a('MOV32I R21, 0, 0')
    a('IMUL R22, R17, R0, 0, 0')
    a('MOV32I R23, 0, 0')
    a('SHL R18, R17, R%d, 0, 0' % C2)
    a('@P2 LD R12, [R18+%d], 57, 0' % (DW + 4320))    # bias_k starts the chain
    for q in range(27):
        a('@P2 LD128 R0, [R20+%d], 81, 0' % (feat + 16*q))
        a('@P2 LD128 R6, [R22+%d], 81, 0' % (DW + 16*q))
        for i in range(4):
            a('@P2 FMUL R14, R%d, R%d, 0, 0' % (i, 6 + i))
            a('@P2 FADD R12, R12, R14, 0, 0')
    a('MOV32I R0, 12, 0')
    a('IMUL R24, R16, R0, 0, 0')
    a('IADD R24, R24, R17, 0, 0')
    a('SHL R24, R24, R%d, 0, 0' % C2)
    a('@P2 ST R12, [R24+%d], 57, 0' % logit_base)
    if emit_logits:
        a('LDC R%d, [RZ+24], 32, 0' % LOG)
        a('SHL R26, R%d, R%d, 0, 0' % (TID, C2))
        a('IADD R26, R%d, R26, 0, 0' % LOG)
        a('@P2 ST R12, [R26+0], 56, 0')
    a('dense_done:')
    a('BAR RZ, RZ, RZ, 0, 0')

    # ---- phase A: argmax with strict >, tid < B ----
    a('MOV32I R0, 32, 0')
    a('SETP R1, R%d, R0, 18, 3' % TID)
    a('@!P1 BRA done')
    a('LDC R%d, [RZ+16], 32, 0' % PRED)
    a('MOV32I R0, %d, 0' % B)
    a('SETP R2, R%d, R0, 18, 3' % TID)
    a('MOV32I R0, 48, 0')
    a('IMUL R20, R%d, R0, 0, 0' % TID)
    a('MOV32I R21, 0, 0')
    a('@P2 LD128 R0, [R20+%d], 81, 0' % logit_base)
    a('@P2 LD128 R4, [R20+%d], 81, 0' % (logit_base + 16))
    a('@P2 LD R8, [R20+%d], 49, 0' % (logit_base + 32))
    a('MOV R12, R0, RZ, 0, 0')
    a('MOV32I R13, 0, 0')
    for k in range(1, 10):
        a('SETP R3, R%d, R12, 36, 3' % k)             # F32 GT
        a('@P3 MOV R12, R%d, RZ, 0, 0' % k)
        a('@P3 MOV32I R13, %d, 0' % k)
    a('IADD R16, R%d, R%d, 0, 0' % (PRED, TID))
    a('@P2 ST R13, [R16+0], 0, 0')                    # uint8 prediction
    a('done:')
    a('EXIT')
    return '\n'.join(lines) + '\n', threads, smem
