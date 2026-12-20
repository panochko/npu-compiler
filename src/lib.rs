//! NPU toolchain: ISA, ассемблер, цикл-точный симулятор и компилятор нейросетей
//! (ONNX -> int8 -> программа для собственного AI-ускорителя).

pub mod asm;
pub mod compiler;
pub mod data;
pub mod error;
pub mod frontend;
pub mod image;
pub mod isa;
pub mod onnx;
pub mod quant;
pub mod reference;
pub mod sim;
pub mod util;

pub use error::{Error, Result};
