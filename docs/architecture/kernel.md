# Kernel

Detail for the [architecture map](../architecture.md): what each system owns, its shared state
and its events.

- **Format kernel** (`kernel/eaw_formats/`, tests in `kernel/tests/`) owns parsing, editing and byte-exact writing of `.ted`/`.tec` maps and the other game file formats (MEG, DAT, MTD, LUP, REC, ALA, XML). `tededit/kernel.py` is the only seam: `locate_kernel()` uses the frozen bundle's kernel when frozen and the repository's `kernel/` folder when run from source, and modules load lazily through `import_kernel_module()`. `packaging/build.py` stages `kernel/eaw_formats` into the bundle with `KERNEL_VERSION` (the last commit that changed `kernel/`). No events.

- **Native TED accelerator** (`kernel/native/ted_native/`, `kernel/eaw_formats/_native.py`) speeds up sealed and writable `.ted` parsing, `.ted` encoding (`to_bytes`/`encode_chunk`, falling back to the Python writer on nodes it does not know) and the terrain-shadow march and blur. The loader checks parsing against the Python reader. `TED_NATIVE=0` selects the kernel fallbacks. Each CPython minor version gets its own tagged build, and the test gates build and require it with `TED_NATIVE=1`.
