"""Named H13G register constants, in the style of ~/ane/examples `reg`.

Block bases are byte addresses of register-write packets; word indices
are positions inside a block's word list. Values are candidate-decoded
from observed H13G probes (see docs/h13g-linear.md); hardware semantics
are pending Asahi proof. Keep unwritten bits at 0.
"""

# --- Block bases (packet addresses) ---
COMMON = 0x0000
L2 = 0x4800
PE = 0x8800
NE = 0xC800
SRC_DMA = 0x13800
DST_DMA = 0x17800
KDMA = 0x1F800
KDMA_BIAS_TAIL = 0x1F8C8  # second KDMA packet (enable words)

# --- Common word indices ---
COMMON_IN_DIM = 0
COMMON_DIN = 1
COMMON_CHANNELS = 2
COMMON_CIN = 3
COMMON_COUT = 4
COMMON_OUT_DIM = 5
COMMON_DOUT = 6
COMMON_CONV = 7
COMMON_CONV3D = 8
COMMON_GROUPS = 9
COMMON_TILE = 10      # 0x0028: tile_height [14:0], overlap/pads
COMMON_PATCH_EXP = 11  # 0x002c: patch_w_exp [3:0], patch_h_exp [7:4]
COMMON_PE_FLAGS = 12   # 0x0030: Src1/Src2 broadcast + transpose flags
COMMON_CONFIG = 13
COMMON_TASK_INFO = 14
COMMON_DPE = 15

# --- L2 word indices ---
L2_CONFIG = 0
L2_SOURCE = 1
L2_SOURCE_BASE = 2
L2_SOURCE_CHANNEL_STRIDE = 3
L2_SOURCE_ROW_STRIDE = 4
L2_SOURCE_SPAN_A = 5
L2_SOURCE_SPAN_B = 6
L2_SECOND_BASE = 7
L2_SECOND_CHANNEL_STRIDE = 8
L2_SECOND_ROW_STRIDE = 9   # 0x4824: signed 17-bit stride in [20:4], 16 B units
L2_SECOND_SPAN_A = 10
L2_SECOND_SPAN_B = 11
L2_RESULT = 12
L2_RESULT_BASE = 13
L2_RESULT_CHANNEL_STRIDE = 14
L2_RESULT_ROW_STRIDE = 15
L2_RESULT_SPAN_A = 16
L2_RESULT_SPAN_B = 17

# --- PE word indices ---
PE_CONFIG = 0
PE_BIAS_SCALE = 1
PE_PRESCALE = 2
PE_FINAL_SCALE = 3

# --- NE word indices ---
NE_KERNEL = 0
NE_MAC = 1
NE_MATRIX_VECTOR_BIAS = 2
NE_ACC_BIAS = 3
NE_POST_SCALE = 4

# --- SrcDMA word indices ---
SRC_DMA_CONFIG = 0
SRC_DMA_SECOND_CONFIG = 1
SRC_DMA_BASE = 2
SRC_DMA_ROW = 3
SRC_DMA_PLANE = 4
SRC_DMA_DEPTH = 5
SRC_DMA_GROUP = 6
SRC_DMA_SECOND_BASE = 7
SRC_DMA_SECOND_ROW = 8
SRC_DMA_SECOND_PLANE = 9
SRC_DMA_SECOND_DEPTH = 10
SRC_DMA_SECOND_GROUP = 11
SRC_DMA_FORMAT = 14
SRC_DMA_SECOND_FORMAT = 15

# --- DstDMA word indices ---
DST_DMA_CONFIG = 0
DST_DMA_BASE = 1
DST_DMA_ROW = 2
DST_DMA_PLANE = 3
DST_DMA_DEPTH = 4
DST_DMA_GROUP = 5
DST_DMA_FORMAT = 6

# --- Scalar constants ---
HALF_ONE = 0x3C00       # float16(1.0)
FLOAT_ONE = 0x3F800000  # float32(1.0)
COMMON_PAD2 = 0x2041    # Common Conv3d observed value (candidate)
SRC_DMA_ACTIVE = 0x8880  # SrcDMA config: active read
L2_STREAM = 0x500170     # L2 Result: streamed result
L2_LINEAR = 0x500172     # L2 Source: linear source
