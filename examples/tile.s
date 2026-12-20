; Один тайл вручную: Y = requant(relu(A·W + bias)) на массиве 4x4.
;
;   W (4x4, int8)         A (2 строки)      bias (int32)
;   [ 1  2  3  4]         [ 1  2  3  4]     [1 -1 0 10]
;   [-1  0  1  2]         [-1  1 -1  1]
;   [ 2 -2  2 -2]
;   [ 0  1  0  1]
;
; A·W      = [[5 0 11 6], [-4 1 -4 1]]
; + bias   = [[6 -1 11 16], [-3 0 -4 11]]
; relu     = [[6 0 11 16], [0 0 0 11]]
; * 0.5    = [[3 0 6 8], [0 0 0 6]]      (mult/2^shift = 2^30 / 2^31, округление half-up)
;
; Запуск:
;   npu asm examples/tile.s -o /tmp/tile.npub
;   npu run /tmp/tile.npub --trace --dump i8

.config array=4 sram=4096 acc_rows=16 dram=65536 dma_bw=8 dma_setup=10 vpu_lat=3

.dram8  0x000,  1, 2, 3, 4,  -1, 0, 1, 2,  2, -2, 2, -2,  0, 1, 0, 1     ; веса W
.dram8  0x040,  1, 2, 3, 4,  -1, 1, -1, 1                                 ; активации A
.dram32 0x080,  1, -1, 0, 10                                              ; bias
.output 0x100, 8

dma.ld  sram=0x000 dram=0x000 len=16      ; веса -> SRAM
dma.ld  sram=0x040 dram=0x040 len=8       ; активации -> SRAM (DMA-блок один: передачи идут друг за другом)
dma.ld  sram=0x080 dram=0x080 len=16      ; bias -> SRAM
ldw     bank=0 sram=0x000 stride=4        ; тайл весов -> систолический массив
matmul  bank=0 a=0x040 stride=4 acc=0 rows=2
vepi    dst=0x100 stride=4 acc=0 rows=2 bias=0x080 mult=1073741824 shift=31 relu   ; bias+relu+requant за 1 проход
dma.st  dram=0x100 sram=0x100 len=8       ; результат -> DRAM
halt
