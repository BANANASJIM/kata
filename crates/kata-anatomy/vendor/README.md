# cuBQL

NVIDIA [cuBQL](https://github.com/NVIDIA/cuBQL/tree/c46ce5d05c4d8e3ed8bdffb835ee7dc01357c4f1)
at `c46ce5d05c4d8e3ed8bdffb835ee7dc01357c4f1`, [Apache 2.0](cuBQL/LICENSE).

Only the headers used by the CUDA worker and their transitive includes are vendored.
They are unmodified so a clean Cargo build can use nvcc offline. The upstream
root LICENSE is stored next to the headers. When updating, compile with
`nvcc -M -I<upstream-root>` and the flags in `build.rs` to check the header list.
