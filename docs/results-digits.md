# Результаты: набор `digits`

## Точность и производительность (оптимизированная программа)

```
model            : input[64] -> dense(64x48)+relu -> dense(48x32)+relu -> dense(32x10)
machine          : 16x16 systolic array, SRAM 256 KiB, ACC 2048 rows, DMA 16 B/cycle
compiler options : fuse=true tile=true batch=16
program          : 76 instructions
samples          : 360
accuracy float32 : 95.56 %  (344/360)
accuracy int8 CPU: 95.83 %  (345/360)
accuracy simulator: 95.83 %  (345/360)
simulator vs CPU : 0 of 360 logit vectors differ (bit-exact)
cycles / batch   : 1531   (95.7 cycles per sample)

--- performance report (one batch) ---
cycles             : 1531
instructions       : 76
  by opcode        : dma.ld 27, dma.st 1, halt 1, ldw 20, matmul 20, sync 1, vepi 6
engine utilization :
  DMA              :  67.41 %  (1032 busy cycles)
  WLD              :  20.90 %  (320 busy cycles)
  MXU              :  20.90 %  (320 busy cycles)
  VPU              :   6.27 %  (96 busy cycles)
MXU MAC utilization: 20.90 %  (81920 MACs executed, 53.5 MAC/cycle of 256 peak)
frontend stalls    : waiting for engine 83, waiting for data 1289, sync 83 cycles
memory traffic     :
  DRAM -> SRAM     : 6528 B
  SRAM -> DRAM     : 1024 B
  SRAM -> MXU      : 10240 B (activations + weights)
  ACC read/write   : 20480 B / 20480 B
  VPU -> SRAM      : 2304 B in 6 vector passes
```

## Вклад оптимизаций (fusion, tiling + double buffering)

```
model: input[64] -> dense(64x48)+relu -> dense(48x32)+relu -> dense(32x10)
machine: 16x16 array, batch 16

variant                                       cycles  speedup  MAC util  VPU pass   instrs
naive (no fusion, no tiling pipeline)           2660    1.00x     12.0%        17      113
+ fusion (bias+relu+requant in 1 pass)          2440    1.09x     13.1%         6      102
+ tiling with double buffering                  1531    1.74x     20.9%         6       76
```

## Масштабирование по размеру массива и батча

```
array=8x8 batch=16
+ tiling with double buffering                  3201    1.95x     40.0%        12      268
array=8x8 batch=64
+ tiling with double buffering                  6666    1.82x     76.8%        12      268
array=16x16 batch=16
+ tiling with double buffering                  1531    1.74x     20.9%         6       76
array=16x16 batch=64
+ tiling with double buffering                  2468    1.95x     51.9%         6       76
array=32x32 batch=16
+ tiling with double buffering                  1388    1.40x      8.1%         4       33
array=32x32 batch=64
+ tiling with double buffering                  2204    1.53x     20.3%         4       33
```
