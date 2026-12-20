.PHONY: build test lint mnist digits demo video clean

build:
	cargo build --release

test:
	cargo test --release

lint:
	cargo fmt --check
	cargo clippy --release --all-targets -- -D warnings

# Настоящий MNIST: положите 4 файла в data/mnist/ или добавьте DOWNLOAD=1 для загрузки с зеркал.
mnist:
	tools/run_pipeline.sh mnist $(if $(DOWNLOAD),download,)

# Проверка конвейера без сети (8x8 цифры из scikit-learn, это НЕ MNIST).
digits:
	tools/run_pipeline.sh digits

# Показать распознавание на 8 картинках MNIST (нужен предварительный `make mnist`).
demo: build
	./target/release/npu demo models/mnist_mlp.onnx --calib data/mnist/train.npud --data data/mnist/test.npud --count 8

# Видеодемонстрация (mp4) из реального вывода команд; нужен `make mnist`.
video: build
	python3 tools/make_demo_video.py --set mnist --out build/demo.mp4

clean:
	cargo clean
	rm -rf build
