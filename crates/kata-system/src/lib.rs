//! The one place in Rust that knows the operating system: where files go, what programs and libraries are called, and
//! how a program is started and stopped. `kata/system.py` is the same for Python.
pub mod files;
pub mod process;
pub mod programs;
pub mod vulkan;
