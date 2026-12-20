# NPU: компилятор тензорных программ и цикл-точный симулятор AI-ускорителя

Персональный проект по курсу (ИТМО, осень 2026). Автор: Паночко Антон Васильевич, группа P3211.

Проект находится на стыке архитектуры компьютера и искусственного интеллекта: небольшая нейросеть для распознавания рукописных цифр
(MNIST) компилируется в программу для **собственного AI-ускорителя (NPU) с собственной системой команд**, которая выполняется
на **цикл-точном симуляторе** с отчётом о производительности. Язык проекта — **Rust**, внешних зависимостей нет.

```
ONNX ──▶ IR графа ──▶ квантизация int8 ──▶ fusion + tiling + double buffering ──▶ программа NPU ──▶ симулятор
                                                                                                        │
                                              эталонный расчёт на CPU ◀── совпадение бит в бит ◀────────┘
```

## Что внутри

| Требование | Где |
|---|---|
| Спецификация ISA ускорителя (векторные и матричные инструкции) | [`docs/ISA.md`](docs/ISA.md), [`src/isa.rs`](src/isa.rs) |
| Ассемблер и загрузчик программ | [`src/asm.rs`](src/asm.rs), [`src/image.rs`](src/image.rs) (формат образа `.npub`) |
| Цикл-точный симулятор с отчётом: циклы, утилизация блоков, объём передачи данных между памятью и вычислителем | [`src/sim.rs`](src/sim.rs), [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) |
| Systolic array и иерархия памяти (DRAM → SRAM → банки весов → ACC) | [`docs/ISA.md`](docs/ISA.md) §1 |
| IR графа вычислений, импорт подмножества ONNX | [`src/frontend.rs`](src/frontend.rs), [`src/onnx.rs`](src/onnx.rs) |
| Оптимизации компилятора: fusion и tiling | [`src/compiler.rs`](src/compiler.rs) |
| Квантизация int8 | [`src/quant.rs`](src/quant.rs) |
| Компилятор нейросети для MNIST (MLP) | `npu compile`, [`tools/train_mlp.py`](tools/train_mlp.py) |
| Тесты корректности: результат симулятора совпадает с эталонным расчётом на CPU | [`src/reference.rs`](src/reference.rs), [`tests/e2e.rs`](tests/e2e.rs), `npu eval` |
| Git, CI, документация | [`.github/workflows/ci.yml`](.github/workflows/ci.yml), `docs/` |

## Быстрый старт

Нужны Rust (stable) и Python 3 с `numpy` и `onnx` (`pip install numpy onnx`; для офлайн-проверки ещё `scikit-learn`).

```bash
make test                 # 35 юнит-тестов + 7 сквозных, сверка симулятора с CPU
make mnist DOWNLOAD=1     # MNIST: загрузка → обучение MLP → ONNX → компиляция → симулятор → отчёт
make demo                 # распознавание 8 картинок на «железе»
```

`make mnist` кладёт отчёт в `docs/results-mnist.md`, ассемблерный листинг скомпилированной сети — в `build/mnist.s`.
Если MNIST уже скачан, положите четыре стандартных файла (`train-images-idx3-ubyte[.gz]` и т. д.) в `data/mnist/` и запустите `make mnist` без `DOWNLOAD`.

Проверка конвейера без сети на небольшом наборе 8×8 из scikit-learn (**это не MNIST**): `make digits`.

### Команды CLI

```
npu asm     prog.s -o prog.npub                      ассемблер
npu disasm  prog.npub                                 дизассемблер
npu run     prog.npub [--trace] [--dump i8|i32]       выполнить образ, отчёт о производительности
npu compile model.onnx --calib train.npud -o m.npub --asm m.s
npu eval    model.onnx --calib train.npud --data test.npud     компиляция + прогон + сверка с CPU
npu compare model.onnx --calib train.npud                     наивная программа vs fusion vs tiling
npu demo    model.onnx --calib train.npud --data test.npud     показать распознавание
```

Параметры машины: `--array 16 --sram 262144 --acc_rows 2048 --dma_bw 16 --dma_setup 20 --vpu_lat 4`.

### Пример: ассемблер вручную

[`examples/tile.s`](examples/tile.s) — один тайл `Y = requant(relu(A·W + b))` на массиве 4×4, 8 инструкций. Трасса выполнения и расчёт таймингов — в [`docs/ISA.md`](docs/ISA.md) §6.

## Результаты

Ниже — измерения конвейера на офлайн-наборе **digits 8×8 из scikit-learn** (1437 обучающих, 360 тестовых образцов; MLP 64→48→32→10), машина 16×16.
Это проверка конвейера, **не результат на MNIST**; результаты на MNIST воспроизводятся командой `make mnist` и записываются в `docs/results-mnist.md`.

| | float32 | int8 на CPU | симулятор NPU |
|---|---|---|---|
| точность | 95.56 % | 95.83 % | 95.83 % |

Логиты симулятора и CPU-эталона **совпали бит в бит на всех 360 образцах**.

Вклад оптимизаций (батч 16, массив 16×16, [`docs/results-digits.md`](docs/results-digits.md)):

| вариант | такты | ускорение | загрузка MAC | проходов VPU | инструкций |
|---|---|---|---|---|---|
| наивный (без fusion, `sync` после каждого тайла) | 2660 | 1.00× | 12.0 % | 17 | 113 |
| + fusion (bias+ReLU+реквантизация за 1 проход) | 2440 | 1.09× | 13.1 % | 6 | 102 |
| + tiling с двойной буферизацией | 1531 | 1.74× | 20.9 % | 6 | 76 |

Выводы из отчёта симулятора:

* Программа ограничена **DMA** (67 % времени блок занят, MXU — 21 %): веса загружаются из DRAM на каждый блок батча, а на маленькой сети вычислений мало.
* Увеличение батча с 16 до 64 повышает загрузку массива с 20.9 % до 51.9 %: загруженные веса переиспользуются на большем числе строк.
* Массив 32×32 для сети с 48/32/10 нейронами хуже 16×16 по загрузке (8.1 % против 20.9 % при батче 16): тайлы дополняются нулями до размера массива.

## Структура репозитория

```
src/        isa, asm, image, sim, onnx, frontend, quant, compiler, reference, main (CLI)
tests/      сквозные тесты
examples/   пример программы на ассемблере
tools/      подготовка данных, обучение MLP (numpy → ONNX), конвейер, генератор видео
docs/       ISA.md, ARCHITECTURE.md, VIDEO_SCRIPT.md, results-*.md
```

## Ограничения

Поддерживаются полносвязные сети (MLP) — свёртки (CNN) не реализованы; квантизация симметричная per-tensor; модель DMA не учитывает конфликты банков DRAM.
Подробности — в [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) §4.

## Видеодемонстрация

Сценарий записи — [`docs/VIDEO_SCRIPT.md`](docs/VIDEO_SCRIPT.md); черновик ролика из реального вывода команд собирается `make video`.
