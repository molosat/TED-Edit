//! Builds the TED reader's existing Python nodes under the GIL.
//! The Python kernel assembles TedFile, collects degradations and seals the file.

mod encode;

use std::collections::HashMap;
use std::mem::{align_of, size_of};
use std::ptr;

use pyo3::exceptions::PyValueError;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyAny, PyBytes, PyDict, PyList, PyTuple, PyType};

mod shadow;

const WORD_BYTES: usize = size_of::<u32>();
const CHUNK_HEADER_BYTES: usize = WORD_BYTES + WORD_BYTES;
const MINI_HEADER_BYTES: usize = 2;
const SIZE_MASK: u32 = 0x7fff_ffff;
// The wildcard type id ted_format.ANY puts last in a grammar pattern.
const ANY: i64 = -1;
// The V1 grammar is much shallower. Bound the native stack even for direct callers.
const MAX_GRAMMAR_DEPTH: usize = 64;

// Cache only the CPython function pointer. Creating a Python type per parse
// would leave cyclic type objects behind while parse() pauses the collector.
static PYTHON_SUBTYPE_DEALLOC: PyOnceLock<ffi::destructor> = PyOnceLock::new();

type Object<'py> = Bound<'py, PyAny>;
type Roots<'py> = (Option<Bound<'py, PyList>>, usize);
type GrammarTable = HashMap<Vec<i64>, BodyKind>;

#[derive(Clone, Copy)]
enum BodyKind {
    Raw,
    Chunks,
    Minis,
}

#[derive(FromPyObject)]
struct ParseContext<'py> {
    chunk_node: Bound<'py, PyType>,
    chunk_body: Bound<'py, PyType>,
    mini_node: Bound<'py, PyType>,
    mini_body: Bound<'py, PyType>,
    raw_body: Bound<'py, PyType>,
    src_span: Bound<'py, PyType>,
    rel_span: Bound<'py, PyType>,
    sealed_tuple: Option<Bound<'py, PyType>>,
    relative_to: Object<'py>,
    grammar: Vec<(Vec<i64>, String)>,
}

struct SlotType<'py, const COUNT: usize> {
    class: Bound<'py, PyType>,
    offsets: [usize; COUNT],
}

fn invalid_layout(class: &Bound<'_, PyType>, detail: &str) -> PyErr {
    PyValueError::new_err(format!("Unsupported TED layout for {class}: {detail}"))
}

fn check_heap_layout(
    class: &Bound<'_, PyType>,
    dealloc: ffi::destructor,
    base: &Bound<'_, PyType>,
) -> PyResult<()> {
    if class.is(base) {
        return Err(invalid_layout(class, "expected a subclass"));
    }
    // SAFETY: Bound<PyType> keeps each initialized type alive under the GIL.
    // Only follow CPython's tp_base pointers up to the required built-in base.
    unsafe {
        let mut current: *mut ffi::PyTypeObject = class.as_type_ptr();
        let base: *mut ffi::PyTypeObject = base.as_type_ptr();
        while current != base {
            if current.is_null() {
                return Err(invalid_layout(class, "unexpected base class"));
            }
            let layout: &ffi::PyTypeObject = &*current;
            let uses_python_dealloc: bool = layout
                .tp_dealloc
                .is_some_and(|candidate| ptr::fn_addr_eq(candidate, dealloc));
            if !uses_python_dealloc || layout.tp_flags & ffi::Py_TPFLAGS_HEAPTYPE == 0 {
                return Err(invalid_layout(class, "expected a Python heap class"));
            }
            current = layout.tp_base;
        }
    }
    Ok(())
}

impl<'py, const COUNT: usize> SlotType<'py, COUNT> {
    fn read(
        class: Bound<'py, PyType>,
        names: [&str; COUNT],
        dealloc: ffi::destructor,
    ) -> PyResult<Self> {
        let py: Python<'py> = class.py();
        check_heap_layout(&class, dealloc, &py.get_type::<PyAny>())?;
        // SAFETY: the class is a live CPython type and the GIL holds its layout stable.
        let (basic_size, item_size): (usize, isize) = unsafe {
            let layout: &ffi::PyTypeObject = &*class.as_type_ptr();
            (layout.tp_basicsize as usize, layout.tp_itemsize)
        };
        if item_size != 0 {
            return Err(invalid_layout(&class, "expected a fixed-size object"));
        }

        let mut offsets: [usize; COUNT] = [0; COUNT];
        for (index, name) in names.into_iter().enumerate() {
            let descriptor: Object<'py> = class.getattr(name)?;
            // SAFETY: check the actual type before casting the descriptor. Its
            // PyMemberDef lives with the descriptor's owning type.
            let offset: usize = unsafe {
                if ffi::Py_TYPE(descriptor.as_ptr()) != &raw mut ffi::PyMemberDescr_Type {
                    return Err(invalid_layout(
                        &class,
                        &format!("{name} is not a member descriptor"),
                    ));
                }
                let member: &ffi::PyMemberDescrObject = &*descriptor.as_ptr().cast();
                if ffi::PyType_IsSubtype(class.as_type_ptr(), member.d_common.d_type) == 0 {
                    return Err(invalid_layout(
                        &class,
                        &format!("{name} belongs to another class"),
                    ));
                }
                let definition: &ffi::PyMemberDef = &*member.d_member;
                if definition.type_code != ffi::Py_T_OBJECT_EX {
                    return Err(invalid_layout(
                        &class,
                        &format!("{name} is not an object slot"),
                    ));
                }
                definition.offset as usize
            };

            let fits_object: bool = offset >= size_of::<ffi::PyObject>()
                && offset <= basic_size.saturating_sub(size_of::<*mut ffi::PyObject>());
            let is_aligned: bool = offset.is_multiple_of(align_of::<*mut ffi::PyObject>());
            if !fits_object || !is_aligned || offsets.contains(&offset) {
                return Err(invalid_layout(
                    &class,
                    &format!("{name} has an invalid offset"),
                ));
            }
            offsets[index] = offset;
        }
        Ok(Self { class, offsets })
    }

    fn create(&self, values: [Object<'py>; COUNT]) -> PyResult<Object<'py>> {
        let py: Python<'py> = self.class.py();
        // SAFETY: read() checked the Python heap class and each distinct
        // object slot. GenericAlloc zeroes them. Move the owned references in
        // before any operation that can run Python or expose the instance.
        unsafe {
            let object: Object<'py> = Bound::from_owned_ptr_or_err(
                py,
                ffi::PyType_GenericAlloc(self.class.as_type_ptr(), 0),
            )?;
            for (offset, value) in self.offsets.into_iter().zip(values) {
                object
                    .as_ptr()
                    .cast::<u8>()
                    .add(offset)
                    .cast::<*mut ffi::PyObject>()
                    .write(value.into_ptr());
            }
            Ok(object)
        }
    }
}

struct TupleType<'py>(Bound<'py, PyType>);

impl<'py> TupleType<'py> {
    fn read(class: Bound<'py, PyType>, dealloc: ffi::destructor) -> PyResult<Self> {
        let base: Bound<'py, PyType> = class.py().get_type::<PyTuple>();
        check_heap_layout(&class, dealloc, &base)?;
        // SAFETY: both pointers are live CPython types. Match tuple's fixed
        // prefix and element size so PyTuple_SET_ITEM can use its C layout.
        let same_layout: bool = unsafe {
            let layout: &ffi::PyTypeObject = &*class.as_type_ptr();
            let tuple_layout: &ffi::PyTypeObject = &*base.as_type_ptr();
            layout.tp_basicsize == tuple_layout.tp_basicsize
                && layout.tp_itemsize == tuple_layout.tp_itemsize
        };
        if !same_layout {
            return Err(invalid_layout(
                &class,
                "expected a tuple subclass without extra slots",
            ));
        }
        Ok(Self(class))
    }

    fn create(&self, values: impl ExactSizeIterator<Item = Object<'py>>) -> PyResult<Object<'py>> {
        let py: Python<'py> = self.0.py();
        let count: isize = isize::try_from(values.len())
            .map_err(|_| PyValueError::new_err("too many TED tuple items"))?;
        // SAFETY: read() checked the tuple layout. GenericAlloc reserves count
        // entries. Each write transfers one owned item to an empty entry.
        unsafe {
            let tuple: Object<'py> = Bound::from_owned_ptr_or_err(
                py,
                ffi::PyType_GenericAlloc(self.0.as_type_ptr(), count),
            )?;
            for (index, value) in values.enumerate() {
                ffi::PyTuple_SET_ITEM(tuple.as_ptr(), index as isize, value.into_ptr());
            }
            Ok(tuple)
        }
    }
}

struct NodeTypes<'py> {
    chunk_node: SlotType<'py, 4>,
    chunk_body: SlotType<'py, 1>,
    mini_node: SlotType<'py, 3>,
    mini_body: SlotType<'py, 1>,
    raw_body: SlotType<'py, 1>,
    src_span: TupleType<'py>,
    rel_span: TupleType<'py>,
    sealed_tuple: Option<TupleType<'py>>,
    relative_to: Object<'py>,
}

impl<'py> NodeTypes<'py> {
    fn read(context: ParseContext<'py>) -> PyResult<Self> {
        let dealloc: ffi::destructor = *PYTHON_SUBTYPE_DEALLOC
            .get_or_try_init(context.chunk_node.py(), || {
                read_subtype_dealloc(context.chunk_node.py())
            })?;

        Ok(Self {
            chunk_node: SlotType::read(
                context.chunk_node,
                ["type_id", "raw_size_word", "body", "src_span"],
                dealloc,
            )?,
            chunk_body: SlotType::read(context.chunk_body, ["children"], dealloc)?,
            mini_node: SlotType::read(
                context.mini_node,
                ["mini_id", "payload", "rel_span"],
                dealloc,
            )?,
            mini_body: SlotType::read(context.mini_body, ["minis"], dealloc)?,
            raw_body: SlotType::read(context.raw_body, ["payload"], dealloc)?,
            src_span: TupleType::read(context.src_span, dealloc)?,
            rel_span: TupleType::read(context.rel_span, dealloc)?,
            sealed_tuple: context
                .sealed_tuple
                .map(|class| TupleType::read(class, dealloc))
                .transpose()?,
            relative_to: context.relative_to,
        })
    }
}

fn read_subtype_dealloc(py: Python<'_>) -> PyResult<ffi::destructor> {
    // A plain Python class supplies CPython's subtype deallocator so
    // layout checks can reject types with a native instance lifecycle.
    let namespace: Bound<'_, PyDict> = PyDict::new(py);
    namespace.set_item("__slots__", PyTuple::empty(py))?;
    let witness: Bound<'_, PyType> = py
        .get_type::<PyType>()
        .call1(("_TedLayoutWitness", PyTuple::empty(py), namespace))?
        .cast_into()?;
    // SAFETY: the live type's deallocator is a CPython function that
    // survives the type instance and is shared across interpreters.
    unsafe { (*witness.as_type_ptr()).tp_dealloc }
        .ok_or_else(|| invalid_layout(&witness, "missing subtype deallocator"))
}

fn read_grammar(entries: Vec<(Vec<i64>, String)>) -> PyResult<GrammarTable> {
    entries
        .into_iter()
        .map(|(pattern, name)| {
            if pattern.len() > MAX_GRAMMAR_DEPTH {
                return Err(PyValueError::new_err(
                    "TED grammar exceeds native depth limit",
                ));
            }
            let kind: BodyKind = match name.as_str() {
                "raw" => BodyKind::Raw,
                "chunks" => BodyKind::Chunks,
                "minis" => BodyKind::Minis,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown TED body kind: {name}"
                    )));
                }
            };
            Ok((pattern, kind))
        })
        .collect()
}

struct ChunkFrame {
    type_id: u32,
    raw_word: u32,
    header: usize,
    end: usize,
}

impl ChunkFrame {
    fn body_start(&self) -> usize {
        self.header + CHUNK_HEADER_BYTES
    }
}

struct MiniFrame {
    mini_id: u8,
    header: usize,
    end: usize,
}

struct Parser<'py, 'bytes> {
    py: Python<'py>,
    bytes: &'bytes [u8],
    types: NodeTypes<'py>,
    grammar: GrammarTable,
}

impl<'py> Parser<'py, '_> {
    fn kind_for(&self, path: &mut [i64]) -> BodyKind {
        // A final wildcard must lose even to an explicit raw entry.
        if let Some(kind) = self.grammar.get(path) {
            return *kind;
        }
        let last: usize = path.len() - 1;
        let type_id: i64 = std::mem::replace(&mut path[last], ANY);
        let kind: BodyKind = self.grammar.get(path).copied().unwrap_or(BodyKind::Raw);
        path[last] = type_id;
        kind
    }

    fn read_chunk(&self, header: usize, limit: usize) -> Option<ChunkFrame> {
        if limit - header < CHUNK_HEADER_BYTES {
            return None;
        }
        let body_start: usize = header + CHUNK_HEADER_BYTES;
        let type_id: u32 =
            u32::from_le_bytes(self.bytes[header..header + WORD_BYTES].try_into().unwrap());
        let raw_word: u32 = u32::from_le_bytes(
            self.bytes[header + WORD_BYTES..body_start]
                .try_into()
                .unwrap(),
        );
        // Bit 31 is kept verbatim. Only the grammar decides a body's kind.
        let body_size: usize = (raw_word & SIZE_MASK) as usize;
        if body_size > limit - body_start {
            return None;
        }
        Some(ChunkFrame {
            type_id,
            raw_word,
            header,
            end: body_start + body_size,
        })
    }

    fn tile_chunks(&self, mut position: usize, limit: usize) -> Option<Vec<ChunkFrame>> {
        let mut frames: Vec<ChunkFrame> = Vec::new();
        while position < limit {
            let frame: ChunkFrame = self.read_chunk(position, limit)?;
            position = frame.end;
            frames.push(frame);
        }
        Some(frames)
    }

    fn tile_minis(&self, mut position: usize, limit: usize) -> Option<Vec<MiniFrame>> {
        let mut frames: Vec<MiniFrame> = Vec::new();
        while position < limit {
            if limit - position < MINI_HEADER_BYTES {
                return None;
            }
            let end: usize = position + MINI_HEADER_BYTES + usize::from(self.bytes[position + 1]);
            if end > limit {
                return None;
            }
            frames.push(MiniFrame {
                mini_id: self.bytes[position],
                header: position,
                end,
            });
            position = end;
        }
        Some(frames)
    }

    fn make_int(&self, value: usize) -> PyResult<Object<'py>> {
        // SAFETY: the GIL is held. The constructor returns a new reference or
        // a null pointer with a Python exception.
        unsafe { Bound::from_owned_ptr_or_err(self.py, ffi::PyLong_FromSize_t(value)) }
    }

    fn make_payload(&self, start: usize, end: usize) -> PyResult<Object<'py>> {
        let payload: &[u8] = &self.bytes[start..end];
        // SAFETY: CPython copies this live slice. Its length fits Py_ssize_t
        // because the slice comes from the input PyBytes.
        unsafe {
            Bound::from_owned_ptr_or_err(
                self.py,
                ffi::PyBytes_FromStringAndSize(payload.as_ptr().cast(), payload.len() as isize),
            )
        }
    }

    fn make_sequence(&self, items: Vec<Object<'py>>) -> PyResult<Object<'py>> {
        match &self.types.sealed_tuple {
            Some(class) => class.create(items.into_iter()),
            None => Ok(PyList::new(self.py, items)?.into_any()),
        }
    }

    fn build_mini(&self, frame: MiniFrame, chunk_header: usize) -> PyResult<Object<'py>> {
        let span: Object<'py> = self.types.rel_span.create(
            [
                self.make_int(frame.header - chunk_header)?,
                self.make_int(frame.end - frame.header)?,
                self.types.relative_to.clone(),
            ]
            .into_iter(),
        )?;
        self.types.mini_node.create([
            self.make_int(usize::from(frame.mini_id))?,
            self.make_payload(frame.header + MINI_HEADER_BYTES, frame.end)?,
            span,
        ])
    }

    fn build_body(&self, frame: &ChunkFrame, path: &mut Vec<i64>) -> PyResult<Object<'py>> {
        let start: usize = frame.body_start();
        let end: usize = frame.end;
        // Settle the whole body's framing before visiting any of its records.
        match self.kind_for(path) {
            BodyKind::Chunks => {
                if let Some(frames) = self.tile_chunks(start, end) {
                    let children: Vec<Object<'py>> = frames
                        .into_iter()
                        .map(|child| self.build_chunk(child, path))
                        .collect::<PyResult<_>>()?;
                    return self
                        .types
                        .chunk_body
                        .create([self.make_sequence(children)?]);
                }
            }
            BodyKind::Minis => {
                if let Some(frames) = self.tile_minis(start, end) {
                    let minis: Vec<Object<'py>> = frames
                        .into_iter()
                        .map(|mini| self.build_mini(mini, frame.header))
                        .collect::<PyResult<_>>()?;
                    return self.types.mini_body.create([self.make_sequence(minis)?]);
                }
            }
            BodyKind::Raw => {}
        }
        self.types.raw_body.create([self.make_payload(start, end)?])
    }

    fn build_chunk(&self, frame: ChunkFrame, path: &mut Vec<i64>) -> PyResult<Object<'py>> {
        path.push(i64::from(frame.type_id));
        let body: Object<'py> = self.build_body(&frame, path)?;
        path.pop();
        let span: Object<'py> = self.types.src_span.create(
            [
                self.make_int(frame.header)?,
                self.make_int(frame.end - frame.header)?,
            ]
            .into_iter(),
        )?;
        self.types.chunk_node.create([
            self.make_int(frame.type_id as usize)?,
            self.make_int(frame.raw_word as usize)?,
            body,
            span,
        ])
    }

    fn parse_roots(&self) -> PyResult<Roots<'py>> {
        let roots: Bound<'py, PyList> = PyList::empty(self.py);
        let mut path: Vec<i64> = Vec::new();
        let mut position: usize = 0;
        // Fewer than one full header at the root is a preserved tail.
        while self.bytes.len() - position >= CHUNK_HEADER_BYTES {
            let Some(frame) = self.read_chunk(position, self.bytes.len()) else {
                return Ok((None, position));
            };
            position = frame.end;
            roots.append(self.build_chunk(frame, &mut path)?)?;
        }
        Ok((Some(roots), position))
    }
}

/// Returns (roots, tail offset) or (None, offset of the overrunning root).
#[pyfunction]
fn parse_roots<'py>(
    bytes: Bound<'py, PyBytes>,
    mut context: ParseContext<'py>,
) -> PyResult<Roots<'py>> {
    let grammar: GrammarTable = read_grammar(std::mem::take(&mut context.grammar))?;
    let parser: Parser<'py, '_> = Parser {
        py: bytes.py(),
        bytes: bytes.as_bytes(),
        types: NodeTypes::read(context)?,
        grammar,
    };
    parser.parse_roots()
}

#[pymodule(gil_used = true)]
fn _ted_native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(parse_roots, module)?)?;
    module.add_function(wrap_pyfunction!(encode::encode_roots, module)?)?;
    module.add_function(wrap_pyfunction!(shadow::bake_shadow_plane, module)?)
}
